// Ragged attention written in a CustomLayer against the ScaledDotProductAttention layer: the same cuDNN attention, so
// the same time is the expectation.
//
// Each case builds two one-layer networks on the same ragged inputs:
//   layer   ScaledDotProductAttention(q, k, v)
//   custom  CustomLayer::raggedExpression: RaggedExpression::scaledDotProductAttention(q, k, v)
// and places them for inference at the case's batch. One inferLogical per network checks the output against the other
// (identical bytes are expected when both pick the same cuDNN plan; the max abs difference is reported either way).
// The timing then reruns only the physical layer's forward (CustomLayer::computeFeatureOut: its stamped plan, partition
// extent hook included), with no batch staging or output copy: N calls back to back, then a device synchronize, the
// wall time over N. N is doubled until a sample takes --target-ms; the two variants' samples alternate; the median is
// reported, with TFLOP/s on the active (q, kv) pairs (4 * Hq * D per pair; causal top-left counts only the kept pairs).
//
// Modes: self (q, k, v on one row partition; GQA when --kv-heads < --heads) and cross (q on its own partition, k and v
// on another, with --kv-maxlen per row). Fills: full (every row at its maximum) and mixed (1 to the maximum, a hash of
// the row).
//
// Options: --batch a,b (default 8,64), --maxlen a,b (default 128,512), --kv-maxlen n (cross; default the q maxlen),
// --heads n (default 16), --kv-heads a,b (default 16,4), --head-dim a,b (default 64,128), --modes self,cross (default
// both), --fill full,mixed (default both), --dtypes bf16,fp16 (default bf16), --causal, --samples n (default 11),
// --warmup n (default 3), --target-ms x (default 20), --max-bytes n (cases whose q values are larger are skipped,
// default 1 GiB), --csv path.

#include "DeepLearning/Api/Data/Batch.h"
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Layers/Learning/ScaledDotProductAttention.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/RaggedExpression.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;

struct Options {
    std::vector<uint64_t> batch{8, 64};
    std::vector<uint64_t> maxlen{128, 512};
    uint64_t kvMaxlen = 0;
    uint64_t heads = 16;
    std::vector<uint64_t> kvHeads{16, 4};
    std::vector<uint64_t> headDim{64, 128};
    std::vector<std::string> modes{"self", "cross"};
    std::vector<std::string> fills{"full", "mixed"};
    std::vector<std::string> dtypes{"bf16"};
    bool causal = false;
    int samples = 11;
    int warmup = 3;
    double targetMs = 20.0;
    uint64_t maxBytes = 1ULL << 30;
    std::string csv;
};

std::vector<std::string> split(const std::string& raw) {
    std::vector<std::string> out;
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

void requireIn(const std::vector<std::string>& values, std::initializer_list<const char*> allowed, const char* option) {
    for (const std::string& value : values) {
        if (std::none_of(allowed.begin(), allowed.end(), [&](const char* a) { return value == a; })) {
            throw std::invalid_argument(std::string(option) + ": unknown value " + value);
        }
    }
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " takes a value");
            return argv[++i];
        };
        auto numbers = [&]() {
            std::vector<uint64_t> out;
            for (const std::string& s : split(value())) out.push_back(std::stoull(s));
            return out;
        };
        if (arg == "--batch") {
            o.batch = numbers();
        } else if (arg == "--maxlen") {
            o.maxlen = numbers();
        } else if (arg == "--kv-maxlen") {
            o.kvMaxlen = std::stoull(value());
        } else if (arg == "--heads") {
            o.heads = std::stoull(value());
        } else if (arg == "--kv-heads") {
            o.kvHeads = numbers();
        } else if (arg == "--head-dim") {
            o.headDim = numbers();
        } else if (arg == "--modes") {
            o.modes = split(value());
            requireIn(o.modes, {"self", "cross"}, "--modes");
        } else if (arg == "--fill") {
            o.fills = split(value());
            requireIn(o.fills, {"full", "mixed"}, "--fill");
        } else if (arg == "--dtypes") {
            o.dtypes = split(value());
            requireIn(o.dtypes, {"bf16", "fp16"}, "--dtypes");
        } else if (arg == "--causal") {
            o.causal = true;
        } else if (arg == "--samples") {
            o.samples = std::stoi(value());
        } else if (arg == "--warmup") {
            o.warmup = std::stoi(value());
        } else if (arg == "--target-ms") {
            o.targetMs = std::stod(value());
        } else if (arg == "--max-bytes") {
            o.maxBytes = std::stoull(value());
        } else if (arg == "--csv") {
            o.csv = value();
        } else {
            throw std::invalid_argument(
                "usage: thor_ragged_attention_custom_layer_benchmark [--batch a,b] [--maxlen a,b] [--kv-maxlen n] [--heads n] "
                "[--kv-heads a,b] [--head-dim a,b] [--modes self,cross] [--fill full,mixed] [--dtypes bf16,fp16] [--causal] "
                "[--samples n] [--warmup n] [--target-ms x] [--max-bytes n] [--csv path]");
        }
    }
    if (o.samples < 1 || o.warmup < 0 || o.targetMs <= 0.0) throw std::invalid_argument("bad --samples, --warmup or --target-ms");
    return o;
}

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

Impl::TensorPlacement cpuPlacement() { return Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU); }

// [rows, heads, dim] values in [-0.5, 0.5); rows at or past `active` are zero (never read).
Impl::Tensor hostValues(DataType dtype, uint64_t rows, uint64_t heads, uint64_t dim, uint64_t active, uint64_t seed) {
    Impl::Tensor values(cpuPlacement(), Impl::TensorDescriptor(dtype, {rows, heads, dim}));
    const uint64_t perRow = heads * dim;
    for (uint64_t i = 0; i < rows * perRow; ++i) {
        const float x = i / perRow < active ? static_cast<float>(mix(i * 31 + seed) >> 40) / 16777216.0f - 0.5f : 0.0f;
        if (dtype == DataType::BF16) {
            values.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(x);
        } else {
            values.getMemPtr<half>()[i] = __float2half(x);
        }
    }
    return values;
}

float toFloat(DataType dtype, const void* base, uint64_t i) {
    if (dtype == DataType::BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[i]);
    return __half2float(static_cast<const half*>(base)[i]);
}

Impl::RowPartitionRuntime partitionFor(uint32_t batch, const Api::RaggedTensor& logical, const std::vector<uint64_t>& offsets) {
    Impl::Tensor tensor(cpuPlacement(), Impl::TensorDescriptor(DataType::UINT32, {offsets.size()}));
    for (size_t i = 0; i < offsets.size(); ++i) tensor.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(offsets[i]);
    Impl::RowPartitionRuntime partition(tensor, logical.getDescriptorForPlacement(batch).getRowPartition());
    partition.setHostOffsets(offsets);
    return partition;
}

struct Geometry {
    std::string mode, fill;
    DataType dtype = DataType::BF16;
    uint32_t batch = 0;
    uint64_t qMax = 0, kvMax = 0, heads = 0, kvHeads = 0, dim = 0;
    std::vector<uint64_t> qOffsets, kvOffsets;
    bool cross() const { return mode == "cross"; }
};

struct Variant {
    std::unique_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Impl::CustomLayer> physical;
    std::vector<float> output;
    std::vector<uint8_t> outputBytes;
    std::vector<double> times;
};

// Builds `which` ("layer" or "custom"), places it at the case's batch, and runs one inference.
void build(Variant& variant, const std::string& which, const Geometry& g, bool causal) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(g.dim));
    variant.network = std::make_unique<Api::Network>("ragged_attention_" + which);
    Api::Network& network = *variant.network;
    const Api::RaggedTensor q = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("q")
                                    .valuesDataType(g.dtype)
                                    .offsetsDataType(DataType::UINT32)
                                    .trailingDimensions({g.heads, g.dim})
                                    .maxValuesPerRow(g.qMax)
                                    .build();
    Api::RaggedNetworkInput::Builder kBuilder;
    kBuilder.network(network).name("k").valuesDataType(g.dtype).trailingDimensions({g.kvHeads, g.dim});
    if (g.cross()) {
        kBuilder.offsetsDataType(DataType::UINT32).maxValuesPerRow(g.kvMax);
    } else {
        kBuilder.partition(q);
    }
    const Api::RaggedTensor k = kBuilder.build();
    const Api::RaggedTensor v = Api::RaggedNetworkInput::Builder()
                                    .network(network)
                                    .name("v")
                                    .valuesDataType(g.dtype)
                                    .trailingDimensions({g.kvHeads, g.dim})
                                    .partition(k)
                                    .build();

    uint64_t apiLayerId = 0;
    Api::RaggedTensor out;
    if (which == "layer") {
        Api::ScaledDotProductAttention::Builder builder;
        builder.network(network)
            .queryInput(q)
            .keyInput(k)
            .valueInput(v)
            .attentionScale(scale)
            .computeDataType(DataType::FP32)
            .outputDataType(g.dtype);
        if (causal) builder.maskKind(Impl::AttentionMaskKind::CausalTopLeft);
        const Api::ScaledDotProductAttention sdpa = builder.build();
        if (!sdpa.getRaggedFeatureOutput().has_value()) throw std::runtime_error("the SDPA layer gave no ragged output");
        out = sdpa.getRaggedFeatureOutput().value();
        apiLayerId = sdpa.getId();
    } else {
        Impl::AttentionOptions options;
        options.attention_scale = static_cast<float>(scale);
        options.compute_dtype = DataType::FP32;
        options.output_dtype = g.dtype;
        if (causal) options.mask_kind = Impl::AttentionMaskKind::CausalTopLeft;
        const Api::CustomLayer custom =
            Api::CustomLayer::Builder()
                .network(network)
                .raggedExpression([options](const Api::RaggedBuildInputs& in) {
                    return Api::RaggedBuildOutputs{
                        {"out",
                         Impl::RaggedExpression::scaledDotProductAttention(in.ragged("q"), in.ragged("k"), in.ragged("v"), options)}};
                })
                .raggedExpressionInputs({{"q", q}, {"k", k}, {"v", v}})
                .build();
        out = custom.getRaggedOutput("out");
        apiLayerId = custom.getId();
    }
    (void)Api::RaggedNetworkOutput::Builder().network(network).name("out").inputTensor(out).build();

    variant.placed = network.place(g.batch, true);
    if (variant.placed == nullptr) throw std::runtime_error("placing the " + which + " network failed");
    variant.physical = std::dynamic_pointer_cast<Impl::CustomLayer>(
        variant.placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(apiLayerId));
    if (variant.physical == nullptr) throw std::runtime_error("the " + which + " network's attention is not a physical CustomLayer");

    const Impl::RowPartitionRuntime qPartition = partitionFor(g.batch, q, g.qOffsets);
    const Impl::RowPartitionRuntime kvPartition = g.cross() ? partitionFor(g.batch, k, g.kvOffsets) : qPartition;
    const uint64_t kvRows = static_cast<uint64_t>(g.batch) * g.kvMax;
    Batch batch;
    batch.insert("q", Impl::RaggedTensor(hostValues(g.dtype, g.batch * g.qMax, g.heads, g.dim, g.qOffsets.back(), 1), qPartition));
    batch.insert("k", Impl::RaggedTensor(hostValues(g.dtype, kvRows, g.kvHeads, g.dim, g.kvOffsets.back(), 2), kvPartition));
    batch.insert("v", Impl::RaggedTensor(hostValues(g.dtype, kvRows, g.kvHeads, g.dim, g.kvOffsets.back(), 3), kvPartition));
    batch.setValidExampleCount(g.batch);
    auto outputs = variant.placed->inferLogical(std::move(batch));
    const auto& ragged = std::get<Impl::RaggedTensor>(outputs.at("out"));
    Impl::Tensor values = ragged.getValues();
    if (values.getPlacement().getMemDevice() != Impl::TensorPlacement::MemDevices::CPU) {
        Impl::Tensor host(cpuPlacement(), values.getDescriptor());
        Stream stream(0);
        host.copyFromAsync(values, stream);
        stream.synchronize();
        values = host;
    }
    const uint64_t activeElements = g.qOffsets.back() * g.heads * g.dim;
    const uint64_t elementBytes = Impl::TensorDescriptor::getElementSizeInBytes(g.dtype);
    const uint8_t* bytes = static_cast<const uint8_t*>(values.getMemPtr());
    variant.outputBytes.assign(bytes, bytes + activeElements * elementBytes);
    variant.output.resize(activeElements);
    for (uint64_t i = 0; i < activeElements; ++i) variant.output[i] = toFloat(g.dtype, values.getMemPtr(), i);
}

// One sample: `calls` forwards back to back, then a device synchronize; microseconds per call.
double sample(Impl::CustomLayer& layer, int calls) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) layer.computeFeatureOut(0);
    Stream::deviceSynchronize(0);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::vector<uint64_t> offsetsOf(uint32_t batch, uint64_t maxlen, const std::string& fill, uint64_t seed) {
    std::vector<uint64_t> offsets{0};
    for (uint32_t b = 0; b < batch; ++b) {
        const uint64_t length = fill == "full" ? maxlen : 1 + mix(b * 7919ULL + seed) % maxlen;
        offsets.push_back(offsets.back() + length);
    }
    return offsets;
}

// FLOPs on the active pairs: QK^T and PV, 2 * D each per pair and query head.
double activeFlops(const Geometry& g, bool causal) {
    double pairs = 0.0;
    for (uint32_t b = 0; b < g.batch; ++b) {
        const uint64_t lq = g.qOffsets[b + 1] - g.qOffsets[b];
        const uint64_t lkv = g.kvOffsets[b + 1] - g.kvOffsets[b];
        if (!causal) {
            pairs += static_cast<double>(lq) * static_cast<double>(lkv);
        } else {
            for (uint64_t i = 0; i < lq; ++i) pairs += static_cast<double>(std::min(i + 1, lkv));
        }
    }
    return pairs * 4.0 * static_cast<double>(g.heads) * static_cast<double>(g.dim);
}

void runCase(const Options& o, Geometry g, std::ostream* csv) {
    g.qOffsets = offsetsOf(g.batch, g.qMax, g.fill, 13);
    g.kvOffsets = g.cross() ? offsetsOf(g.batch, g.kvMax, g.fill, 104729) : g.qOffsets;

    Variant layer, custom;
    build(layer, "layer", g, o.causal);
    build(custom, "custom", g, o.causal);
    const bool identical = layer.outputBytes == custom.outputBytes;
    double maxDiff = 0.0;
    for (size_t i = 0; i < layer.output.size(); ++i) {
        maxDiff = std::max(maxDiff, static_cast<double>(std::fabs(layer.output[i] - custom.output[i])));
    }
    if (!std::isfinite(maxDiff)) maxDiff = INFINITY;

    for (int i = 0; i < o.warmup; ++i) {
        (void)sample(*layer.physical, 1);
        (void)sample(*custom.physical, 1);
    }
    int calls = 1;
    while (calls < (1 << 14)) {
        const double ms = sample(*layer.physical, calls) * calls / 1000.0;
        if (ms >= o.targetMs) break;
        calls *= 2;
    }
    for (int s = 0; s < o.samples; ++s) {
        layer.times.push_back(sample(*layer.physical, calls));
        custom.times.push_back(sample(*custom.physical, calls));
    }
    const double layerUs = median(layer.times), customUs = median(custom.times);
    const double flops = activeFlops(g, o.causal);
    const char* dtypeName = g.dtype == DataType::BF16 ? "bf16" : "fp16";

    std::printf("%-5s %-4s %-5s B %-4u Sq %-5llu Skv %-5llu H %llu/%llu D %-4llu tokens %-7llu | layer %9.2f us %6.1f TF/s | custom "
                "%9.2f us %6.1f TF/s | custom/layer %.3f | out %s (max diff %.3g)\n",
                dtypeName, g.mode.c_str(), g.fill.c_str(), g.batch, static_cast<unsigned long long>(g.qMax),
                static_cast<unsigned long long>(g.kvMax), static_cast<unsigned long long>(g.heads),
                static_cast<unsigned long long>(g.kvHeads), static_cast<unsigned long long>(g.dim),
                static_cast<unsigned long long>(g.qOffsets.back()), layerUs, flops / (layerUs * 1e6), customUs,
                flops / (customUs * 1e6), customUs / layerUs, identical ? "identical" : "differs", maxDiff);
    std::fflush(stdout);
    if (csv != nullptr) {
        *csv << dtypeName << ',' << g.mode << ',' << g.fill << ',' << (o.causal ? 1 : 0) << ',' << g.batch << ',' << g.qMax << ','
             << g.kvMax << ',' << g.heads << ',' << g.kvHeads << ',' << g.dim << ',' << g.qOffsets.back() << ',' << g.kvOffsets.back()
             << ',' << calls << ',' << layerUs << ',' << customUs << ',' << customUs / layerUs << ',' << flops / (layerUs * 1e6) << ','
             << flops / (customUs * 1e6) << ',' << (identical ? 1 : 0) << ',' << maxDiff << '\n';
        csv->flush();
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw std::runtime_error("a CUDA device is required");
        std::ofstream csvFile;
        if (!o.csv.empty()) {
            csvFile.open(o.csv);
            csvFile << "dtype,mode,fill,causal,batch,q_maxlen,kv_maxlen,heads,kv_heads,head_dim,q_tokens,kv_tokens,calls,layer_us,"
                       "custom_us,custom_over_layer,layer_tflops,custom_tflops,identical,max_abs_diff\n";
        }
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const std::string& mode : o.modes) {
                for (const uint64_t dim : o.headDim) {
                    for (const uint64_t kvHeads : o.kvHeads) {
                        for (const uint64_t maxlen : o.maxlen) {
                            for (const uint64_t batch : o.batch) {
                                for (const std::string& fill : o.fills) {
                                    Geometry g;
                                    g.mode = mode;
                                    g.fill = fill;
                                    g.dtype = dtype == "bf16" ? DataType::BF16 : DataType::FP16;
                                    g.batch = static_cast<uint32_t>(batch);
                                    g.qMax = maxlen;
                                    g.kvMax = mode == "cross" && o.kvMaxlen != 0 ? o.kvMaxlen : maxlen;
                                    g.heads = o.heads;
                                    g.kvHeads = kvHeads;
                                    g.dim = dim;
                                    if (batch == 0 || maxlen == 0 || kvHeads == 0 || dim == 0 || o.heads % kvHeads != 0) {
                                        throw std::invalid_argument("sizes must be positive and --heads a multiple of --kv-heads");
                                    }
                                    if (batch * maxlen * o.heads * dim * 2 > o.maxBytes) continue;
                                    runCase(o, g, csv);
                                }
                            }
                        }
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ragged attention custom layer benchmark failed: " << e.what() << '\n';
        return 1;
    }
}
