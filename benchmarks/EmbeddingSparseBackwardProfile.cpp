#include "DeepLearning/Implementation/Layers/Optimizers/Adam.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/CudaDriver/CudaGraph.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingSparseGradient.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cctype>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

struct RunningStats {
    uint64_t n = 0;
    double sum = 0.0;
    double min = std::numeric_limits<double>::infinity();
    double max = 0.0;

    void add(double v) {
        ++n;
        sum += v;
        min = std::min(min, v);
        max = std::max(max, v);
    }

    double mean() const { return n == 0 ? 0.0 : sum / static_cast<double>(n); }
};

struct StageStats {
    RunningStats sparseGradientTotal;
    RunningStats sparseSgdUpdate;
    RunningStats totalBackwardAndUpdate;
    RunningStats graphSparseGradientTotal;
    RunningStats graphStepTotal;
    RunningStats activeRows;
    RunningStats singletonRows;
    RunningStats duplicateRows;
    RunningStats lowRunRows;
    RunningStats highRunRows;
    RunningStats ultraHighRunRows;
    RunningStats lowRunTokens;
    RunningStats highRunTokens;
    RunningStats ultraHighRunTokens;
    RunningStats maxRunCount;
};

std::string dtypeName(DataType dtype);
std::vector<std::string> parseStringList(const std::string& raw);
std::vector<uint64_t> parseU64List(const std::string& raw);
std::vector<DataType> parseDTypeList(const std::string& raw);

std::string envString(const char* name, std::string defaultValue) {
    const char* raw = std::getenv(name);
    return raw == nullptr ? std::move(defaultValue) : std::string(raw);
}

bool envBool(const char* name, bool defaultValue) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) {
        return defaultValue;
    }
    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return !(value.empty() || value == "0" || value == "false" || value == "no" || value == "off");
}

int envInt(const char* name, int defaultValue) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return defaultValue;
    }
    return std::stoi(raw);
}

double envDouble(const char* name, double defaultValue) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return defaultValue;
    }
    return std::stod(raw);
}

uint64_t envU64(const char* name, uint64_t defaultValue) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return defaultValue;
    }
    return static_cast<uint64_t>(std::stoull(raw));
}

struct Options {
    int gpu = envInt("THOR_EMBEDDING_BACKWARD_PROFILE_GPU", 0);
    int warmupIters = envInt("THOR_EMBEDDING_BACKWARD_PROFILE_WARMUP_ITERS", 6);
    int measureIters = envInt("THOR_EMBEDDING_BACKWARD_PROFILE_MEASURE_ITERS", 24);
    uint64_t minPoolBytes = envU64("THOR_EMBEDDING_BACKWARD_PROFILE_MIN_POOL_BYTES", 512ULL * 1024ULL * 1024ULL);
    int minPoolSlots = envInt("THOR_EMBEDDING_BACKWARD_PROFILE_MIN_POOL_SLOTS", 8);
    int maxPoolSlots = envInt("THOR_EMBEDDING_BACKWARD_PROFILE_MAX_POOL_SLOTS", 512);
    int explicitPoolSlots = envInt("THOR_EMBEDDING_BACKWARD_PROFILE_POOL_SLOTS", 0);
    bool profileGraph = envBool("THOR_EMBEDDING_BACKWARD_PROFILE_GRAPH", true);
    bool profileUpdate = envBool("THOR_EMBEDDING_BACKWARD_PROFILE_UPDATE", true);
    bool useFusedUpdate = envBool("THOR_EMBEDDING_BACKWARD_PROFILE_FUSED_UPDATE", true);
    bool initializeWeights = envBool("THOR_EMBEDDING_BACKWARD_PROFILE_INITIALIZE_WEIGHTS", false);
    uint32_t batchSize = static_cast<uint32_t>(envInt("THOR_EMBEDDING_BACKWARD_PROFILE_BATCH_SIZE", 1));
    std::string caseFilter = envString("THOR_EMBEDDING_BACKWARD_PROFILE_CASE_FILTER", "");
    std::vector<uint64_t> vocabs = parseU64List(envString("THOR_EMBEDDING_BACKWARD_PROFILE_VOCABS", "32768,131072,1048576"));
    std::vector<uint64_t> dims = parseU64List(envString("THOR_EMBEDDING_BACKWARD_PROFILE_DIMS", "16,32,64,128,256"));
    std::vector<uint64_t> tokens = parseU64List(envString("THOR_EMBEDDING_BACKWARD_PROFILE_TOKENS", "4096,16384,65536"));
    std::vector<DataType> upstreamDTypes = parseDTypeList(envString("THOR_EMBEDDING_BACKWARD_PROFILE_UPSTREAM_DTYPES", "fp16,bf16,fp32"));
    std::vector<std::string> duplicateModes = parseStringList(envString("THOR_EMBEDDING_BACKWARD_PROFILE_DUPLICATE_MODES", "unique,moderate,high"));
    std::vector<std::string> optimizers = parseStringList(envString("THOR_EMBEDDING_BACKWARD_PROFILE_OPTIMIZERS", "sgd"));
    double zipfAlpha = envDouble("THOR_EMBEDDING_BACKWARD_PROFILE_ZIPF_ALPHA", 1.1);
    uint64_t zipfRows = envU64("THOR_EMBEDDING_BACKWARD_PROFILE_ZIPF_ROWS", 0);
    std::vector<uint64_t> lowRunMaxs = parseU64List(envString("THOR_EMBEDDING_BACKWARD_PROFILE_LOW_RUN_MAXS", "16"));
    std::vector<uint64_t> ultraHighRunMins = parseU64List(envString("THOR_EMBEDDING_BACKWARD_PROFILE_ULTRA_HIGH_RUN_MINS", "512"));
    std::vector<uint64_t> ultraHighTokensPerPartials = parseU64List(envString("THOR_EMBEDDING_BACKWARD_PROFILE_ULTRA_HIGH_TOKENS_PER_PARTIALS", "1024"));
    // "dense": the dense producer over every token. A number f in (0, 1]: the ragged producer (the Embedding layer's on a
    // RaggedTensor) with a device active count of floor(f * tokens); the tokens past it are inactive capacity.
    std::vector<std::string> activeFractions =
        parseStringList(envString("THOR_EMBEDDING_BACKWARD_PROFILE_ACTIVE_FRACTIONS", "dense,1,0.5,0.25"));
    // Checks each case's rows (and, on the materialized path, values) against a host reference once before timing.
    bool verify = envBool("THOR_EMBEDDING_BACKWARD_PROFILE_VERIFY", true);
    // Before each timed graph and step: overwrite a buffer of twice the L2's size and wait, so the timed work starts
    // with a cold L2 on an idle stream (the pool's rotation alone left the slot just used by the one-shot launch in L2).
    bool flushL2 = envBool("THOR_EMBEDDING_BACKWARD_PROFILE_FLUSH_L2", true);
};
struct CaseConfig {
    uint64_t vocabularySize = 0;
    uint64_t embeddingDim = 0;
    uint64_t numTokens = 0;
    DataType upstreamDType = DataType::FP32;
    std::string duplicateMode;
    std::string optimizer;
    double zipfAlpha = 1.1;
    uint64_t zipfRows = 0;
    uint32_t lowRunMax = 16U;
    uint32_t ultraHighRunMin = 512U;
    uint32_t ultraHighTokensPerPartial = 1024U;
    std::string activeMode = "dense";  // "dense", or the active fraction as given
    uint64_t activeTokens = 0;         // the tokens a batch holds: numTokens when dense

    [[nodiscard]] bool ragged() const { return activeMode != "dense"; }

    std::string name() const {
        std::ostringstream ss;
        ss << "V" << vocabularySize << "_D" << embeddingDim << "_N" << numTokens << "_" << dtypeName(upstreamDType) << "_" << duplicateMode
           << "_" << optimizer << "_A" << activeMode;
        return ss.str();
    }
};

struct PoolSlot {
    Tensor indices;
    Tensor upstream;
    Tensor weights;
    Tensor activeCount;  // [1] UINT32, ragged cases only
    std::shared_ptr<Optimizer> optimizer;  // one for the pool (see buildPool)
    SparseRowGradient gradient;
    std::shared_ptr<PreparedEmbeddingSparseGradient> prepared;
    bool fusedSparseRowUpdate = false;
    CapturedEmbeddingSparseGradient captured;
    std::optional<CudaGraphExecutable> graph;
};

std::string dtypeName(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "fp16";
        case DataType::BF16:
            return "bf16";
        case DataType::FP32:
            return "fp32";
        case DataType::UINT16:
            return "uint16";
        case DataType::UINT32:
            return "uint32";
        case DataType::UINT64:
            return "uint64";
        default:
            return TensorDescriptor::getElementTypeName(dtype);
    }
}

std::vector<std::string> parseStringList(const std::string& raw) {
    std::vector<std::string> out;
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item.erase(std::remove_if(item.begin(), item.end(), [](unsigned char c) { return std::isspace(c); }), item.end());
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

std::vector<uint64_t> parseU64List(const std::string& raw) {
    std::vector<uint64_t> out;
    for (const std::string& item : parseStringList(raw)) {
        out.push_back(static_cast<uint64_t>(std::stoull(item)));
    }
    return out;
}

std::vector<DataType> parseDTypeList(const std::string& raw) {
    std::vector<DataType> out;
    for (std::string item : parseStringList(raw)) {
        std::transform(item.begin(), item.end(), item.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (item == "fp16") {
            out.push_back(DataType::FP16);
        } else if (item == "bf16") {
            out.push_back(DataType::BF16);
        } else if (item == "fp32") {
            out.push_back(DataType::FP32);
        } else {
            throw std::invalid_argument("Unsupported upstream dtype: " + item);
        }
    }
    return out;
}

uint64_t elementBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::UINT16:
            return 2;
        case DataType::FP32:
        case DataType::UINT32:
            return 4;
        case DataType::UINT64:
            return 8;
        default:
            throw std::invalid_argument("Unsupported dtype byte-width request.");
    }
}

uint64_t checkedMul(uint64_t a, uint64_t b, const char* label) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::overflow_error(std::string(label) + " overflow");
    }
    return a * b;
}

uint64_t estimateTouchedBytesPerSlot(const CaseConfig& cfg) {
    const uint64_t capacity = std::min(cfg.numTokens, cfg.vocabularySize);
    const DataType rowDType = SparseRowGradient::chooseRowDataType(cfg.vocabularySize);
    const uint64_t upstreamBytes = checkedMul(checkedMul(cfg.numTokens, cfg.embeddingDim, "upstream elements"), elementBytes(cfg.upstreamDType), "upstream bytes");
    const uint64_t gradientValueBytes = checkedMul(checkedMul(capacity, cfg.embeddingDim, "gradient elements"), sizeof(float), "gradient bytes");
    const uint64_t rowTraffic = checkedMul(cfg.numTokens, elementBytes(rowDType) * 2 + sizeof(uint32_t) * 2, "row staging bytes");
    const uint64_t weightsReadWrite = checkedMul(checkedMul(capacity, cfg.embeddingDim, "weight elements"), elementBytes(cfg.upstreamDType) * 2, "weight bytes");
    return upstreamBytes + gradientValueBytes + rowTraffic + weightsReadWrite;
}

int choosePoolSlots(const Options& opts, const CaseConfig& cfg, uint64_t l2Bytes) {
    if (opts.explicitPoolSlots > 0) {
        return std::max(1, opts.explicitPoolSlots);
    }
    const uint64_t perSlotBytes = std::max<uint64_t>(estimateTouchedBytesPerSlot(cfg), 1);
    const uint64_t targetPoolBytes = std::max(opts.minPoolBytes, 4 * l2Bytes);
    uint64_t slots = (targetPoolBytes + perSlotBytes - 1) / perSlotBytes;
    slots = std::max<uint64_t>(slots, static_cast<uint64_t>(opts.minPoolSlots));
    slots = std::min<uint64_t>(slots, static_cast<uint64_t>(opts.maxPoolSlots));
    return static_cast<int>(std::max<uint64_t>(slots, 1));
}

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

void fillCpuIndices(Tensor& tensor, const CaseConfig& cfg, int slot) {
    uint32_t* ptr = tensor.getMemPtr<uint32_t>();
    const uint64_t validRows = std::max<uint64_t>(cfg.vocabularySize - 1, 1);
    uint64_t uniqueRows = std::min(cfg.numTokens, validRows);
    if (cfg.duplicateMode == "low") {
        uniqueRows = std::max<uint64_t>(1, std::min(validRows, (cfg.numTokens * 3 + 3) / 4));
    } else if (cfg.duplicateMode == "moderate") {
        uniqueRows = std::max<uint64_t>(1, std::min(validRows, std::max<uint64_t>(1, cfg.numTokens / 4)));
    } else if (cfg.duplicateMode == "high") {
        uniqueRows = std::max<uint64_t>(1, std::min(validRows, std::max<uint64_t>(1, cfg.numTokens / 32)));
    } else if (cfg.duplicateMode == "zipf") {
        if (!(cfg.zipfAlpha > 0.0)) {
            throw std::invalid_argument("THOR_EMBEDDING_BACKWARD_PROFILE_ZIPF_ALPHA must be positive.");
        }
        uniqueRows = cfg.zipfRows == 0 ? std::min(cfg.numTokens, validRows) : std::min(cfg.zipfRows, validRows);
        uniqueRows = std::max<uint64_t>(uniqueRows, 1);
    } else if (cfg.duplicateMode != "unique") {
        throw std::invalid_argument("Unsupported duplicate mode: " + cfg.duplicateMode);
    }

    const uint64_t stride = std::max<uint64_t>(uniqueRows, 1);
    const uint64_t base = 1 + ((static_cast<uint64_t>(slot) * stride * 1315423911ULL) % validRows);

    if (cfg.duplicateMode == "zipf") {
        std::vector<double> weights(static_cast<size_t>(uniqueRows));
        for (uint64_t rank = 0; rank < uniqueRows; ++rank) {
            weights[static_cast<size_t>(rank)] = 1.0 / std::pow(static_cast<double>(rank + 1), cfg.zipfAlpha);
        }
        std::discrete_distribution<uint64_t> distribution(weights.begin(), weights.end());
        const uint64_t seed = mix64(static_cast<uint64_t>(slot)) ^ mix64(cfg.vocabularySize) ^ mix64(cfg.embeddingDim << 1U) ^
                              mix64(cfg.numTokens << 2U) ^ mix64(static_cast<uint64_t>(cfg.upstreamDType) << 3U);
        std::mt19937_64 rng(seed);
        for (uint64_t t = 0; t < cfg.numTokens; ++t) {
            const uint64_t rank = distribution(rng);
            const uint64_t row = 1 + ((base + rank - 1) % validRows);
            ptr[t] = static_cast<uint32_t>(row);
        }
        return;
    }

    for (uint64_t t = 0; t < cfg.numTokens; ++t) {
        const uint64_t within = t % uniqueRows;
        const uint64_t row = 1 + ((base + within - 1) % validRows);
        ptr[t] = static_cast<uint32_t>(row);
    }
}

// Inactive capacity (ragged cases) holds an out-of-range index and NaN gradients: nothing may read them.
void poisonInactiveTokens(Tensor& indices, Tensor& upstream, const CaseConfig& cfg) {
    uint32_t* index = indices.getMemPtr<uint32_t>();
    for (uint64_t t = cfg.activeTokens; t < cfg.numTokens; ++t) index[t] = std::numeric_limits<uint32_t>::max();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (uint64_t i = cfg.activeTokens * cfg.embeddingDim; i < cfg.numTokens * cfg.embeddingDim; ++i) {
        switch (cfg.upstreamDType) {
            case DataType::FP32: upstream.getMemPtr<float>()[i] = nan; break;
            case DataType::FP16: static_cast<__half*>(upstream.getMemPtr())[i] = __float2half(nan); break;
            case DataType::BF16: static_cast<__nv_bfloat16*>(upstream.getMemPtr())[i] = __float2bfloat16(nan); break;
            default: throw std::invalid_argument("Unsupported upstream dtype.");
        }
    }
}

void fillCpuUpstream(Tensor& tensor, const CaseConfig& cfg, int slot) {
    const uint64_t n = checkedMul(cfg.numTokens, cfg.embeddingDim, "upstream element count");
    switch (cfg.upstreamDType) {
        case DataType::FP32: {
            float* ptr = tensor.getMemPtr<float>();
            for (uint64_t i = 0; i < n; ++i) {
                ptr[i] = static_cast<float>(((i * 17ULL + static_cast<uint64_t>(slot) * 8191ULL) % 1024ULL) - 512.0) * (1.0f / 1024.0f);
            }
            break;
        }
        case DataType::FP16: {
            auto* ptr = static_cast<__half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < n; ++i) {
                float v = static_cast<float>(((i * 17ULL + static_cast<uint64_t>(slot) * 8191ULL) % 1024ULL) - 512.0) * (1.0f / 1024.0f);
                ptr[i] = __float2half(v);
            }
            break;
        }
        case DataType::BF16: {
            auto* ptr = static_cast<__nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < n; ++i) {
                float v = static_cast<float>(((i * 17ULL + static_cast<uint64_t>(slot) * 8191ULL) % 1024ULL) - 512.0) * (1.0f / 1024.0f);
                ptr[i] = __float2bfloat16(v);
            }
            break;
        }
        default:
            throw std::invalid_argument("Unsupported upstream dtype.");
    }
}

void fillCpuWeights(Tensor& tensor, const CaseConfig& cfg, int slot) {
    const uint64_t n = checkedMul(cfg.vocabularySize, cfg.embeddingDim, "weight element count");
    switch (cfg.upstreamDType) {
        case DataType::FP32: {
            float* ptr = tensor.getMemPtr<float>();
            for (uint64_t i = 0; i < n; ++i) {
                ptr[i] = static_cast<float>(((i * 3ULL + static_cast<uint64_t>(slot) * 19ULL) % 256ULL) - 128.0) * (1.0f / 256.0f);
            }
            break;
        }
        case DataType::FP16: {
            auto* ptr = static_cast<__half*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < n; ++i) {
                float v = static_cast<float>(((i * 3ULL + static_cast<uint64_t>(slot) * 19ULL) % 256ULL) - 128.0) * (1.0f / 256.0f);
                ptr[i] = __float2half(v);
            }
            break;
        }
        case DataType::BF16: {
            auto* ptr = static_cast<__nv_bfloat16*>(tensor.getMemPtr());
            for (uint64_t i = 0; i < n; ++i) {
                float v = static_cast<float>(((i * 3ULL + static_cast<uint64_t>(slot) * 19ULL) % 256ULL) - 128.0) * (1.0f / 256.0f);
                ptr[i] = __float2bfloat16(v);
            }
            break;
        }
        default:
            throw std::invalid_argument("Unsupported weight dtype.");
    }
}

template <typename FillFn>
Tensor makeGpuTensorFromCpu(TensorPlacement cpuPlacement, TensorPlacement gpuPlacement, TensorDescriptor desc, Stream stream, FillFn fillFn) {
    Tensor cpu(cpuPlacement, desc);
    fillFn(cpu);
    Tensor gpu(gpuPlacement, desc);
    gpu.copyFromAsync(cpu, stream);
    stream.synchronize();
    return gpu;
}

float timeCallableMs(Stream stream, const std::function<void()>& fn) {
    Event start(stream.getGpuNum(), /*enableTiming=*/true);
    Event end(stream.getGpuNum(), /*enableTiming=*/true);
    start.record(stream);
    fn();
    end.record(stream);
    return end.synchronizeAndReportElapsedTimeInMilliseconds(start);
}

std::pair<float, EmbeddingSparseGradientProfileResult> profileSparseGradient(PoolSlot& slot, Stream stream, uint32_t batchSize) {
    EmbeddingSparseGradientProfileResult result;
    if (slot.fusedSparseRowUpdate) {
        result = profilePreparedEmbeddingSparseGradientWithSparseRowUpdate(*slot.prepared,
                                                                          slot.indices,
                                                                          slot.upstream,
                                                                          slot.gradient,
                                                                          slot.optimizer->sparseRowUpdateRuntimeScalars(batchSize),
                                                                          stream);
    } else {
        result = profilePreparedEmbeddingSparseGradient(*slot.prepared, slot.indices, slot.upstream, slot.gradient, stream);
    }
    return {result.totalMs, result};
}

// The fused graph reads its runtime scalars from a node the layer sets before each launch (as Embedding.cpp does).
void setGraphRuntimeScalars(PoolSlot& slot, uint32_t batchSize) {
    if (!slot.fusedSparseRowUpdate) return;
    updateCapturedEmbeddingSparseGradientSparseRowUpdateRuntimeScalars(
        *slot.prepared, slot.captured, slot.graph.value(), slot.optimizer->sparseRowUpdateRuntimeScalars(batchSize));
}

// The graph alone: its runtime scalars are set before the timed interval.
float profileGraphSparseGradient(PoolSlot& slot, Stream stream, uint32_t batchSize) {
    if (!slot.graph.has_value()) {
        return 0.0f;
    }
    setGraphRuntimeScalars(slot, batchSize);
    return timeCallableMs(stream, [&] { slot.graph->launch(stream); });
}

// One training step's sparse backward and weight update as the Embedding layer issues it: on the fused path the host
// sets the graph's runtime scalars, then launches the graph (whose reducers apply the update); on the materialized
// path the graph, then the optimizer's sparse-row update. Timed from an event recorded before the host's work, so on
// an idle stream the host's share is in the time too.
void launchGraphStep(PoolSlot& slot, Stream stream, uint32_t batchSize) {
    if (slot.fusedSparseRowUpdate) {
        setGraphRuntimeScalars(slot, batchSize);
        slot.graph->launch(stream);
    } else {
        slot.graph->launch(stream);
        slot.optimizer->updateSparseRows(batchSize);
    }
}

float profileGraphStep(PoolSlot& slot, Stream stream, uint32_t batchSize) {
    if (!slot.graph.has_value()) {
        return 0.0f;
    }
    return timeCallableMs(stream, [&] { launchGraphStep(slot, stream, batchSize); });
}

float profileSparseUpdate(PoolSlot& slot, Stream stream, uint32_t batchSize) {
    if (slot.optimizer == nullptr) {
        return 0.0f;
    }
    return timeCallableMs(stream, [&] { slot.optimizer->updateSparseRows(batchSize); });
}

std::vector<PoolSlot> buildPool(const Options& opts, const CaseConfig& cfg, int poolSlots, Stream stream) {
    TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
    TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, opts.gpu);
    std::vector<PoolSlot> pool;
    pool.reserve(static_cast<size_t>(poolSlots));

    Tensor sharedWeights(gpuPlacement, TensorDescriptor(cfg.upstreamDType, {cfg.vocabularySize, cfg.embeddingDim}));
    if (opts.initializeWeights) {
        Tensor cpuWeights(cpuPlacement, TensorDescriptor(cfg.upstreamDType, {cfg.vocabularySize, cfg.embeddingDim}));
        fillCpuWeights(cpuWeights, cfg, 0);
        sharedWeights.copyFromAsync(cpuWeights, stream);
        stream.synchronize();
    } else {
        sharedWeights.memsetAsync(stream, 0);
        stream.synchronize();
    }

    const uint64_t capacity = std::min(cfg.numTokens, cfg.vocabularySize);

    // One optimizer, its state and its sparse-row gradient for the whole pool, as one Embedding layer has one: the slots
    // rotate the indices and the upstream gradient. (An optimizer a slot would hold an Adam state of vocabulary x dim
    // x 8 bytes a slot.)
    std::shared_ptr<Optimizer> optimizer;
    if (cfg.optimizer == "sgd") {
        optimizer = std::make_shared<Sgd>(1, 0.01f, 0.0f, 0.0f, false);
    } else if (cfg.optimizer == "momentum") {
        optimizer = std::make_shared<Sgd>(1, 0.01f, 0.0f, 0.9f, false);
    } else if (cfg.optimizer == "nesterov") {
        optimizer = std::make_shared<Sgd>(1, 0.01f, 0.0f, 0.9f, true);
    } else if (cfg.optimizer == "adam") {
        // m and v in FP32, as every "adam" row measured so far (Adam's default is now by the weights: BF16 here).
        optimizer = std::make_shared<Adam>(1, 0.001f, 0.9f, 0.999f, 1e-8f, /*amsgrad=*/false, DataType::FP32);
    } else if (cfg.optimizer == "adam_bf16") {
        // m and v stored in BF16 (stochastic rounding): half the state's traffic.
        optimizer = std::make_shared<Adam>(1, 0.001f, 0.9f, 0.999f, 1e-8f, /*amsgrad=*/false, DataType::BF16);
    } else {
        throw std::invalid_argument("Unsupported optimizer mode: " + cfg.optimizer + " (sgd, momentum, nesterov, adam, adam_bf16)");
    }
    const SparseRowGradient gradient = optimizer->compileSparseRows(sharedWeights, capacity, stream);
    stream.synchronize();

    std::optional<Tensor> activeCount;
    if (cfg.ragged()) {
        if (cfg.activeTokens > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("The ragged cases count active tokens in UINT32.");
        activeCount = makeGpuTensorFromCpu(cpuPlacement, gpuPlacement, TensorDescriptor(DataType::UINT32, {1}), stream,
                                           [&](Tensor& cpu) { cpu.getMemPtr<uint32_t>()[0] = static_cast<uint32_t>(cfg.activeTokens); });
    }
    for (int i = 0; i < poolSlots; ++i) {
        PoolSlot slot;
        Tensor cpuIndices(cpuPlacement, TensorDescriptor(DataType::UINT32, {cfg.numTokens}));
        Tensor cpuUpstream(cpuPlacement, TensorDescriptor(cfg.upstreamDType, {cfg.numTokens, cfg.embeddingDim}));
        fillCpuIndices(cpuIndices, cfg, i);
        fillCpuUpstream(cpuUpstream, cfg, i);
        if (cfg.ragged()) poisonInactiveTokens(cpuIndices, cpuUpstream, cfg);
        slot.indices = Tensor(gpuPlacement, cpuIndices.getDescriptor());
        slot.upstream = Tensor(gpuPlacement, cpuUpstream.getDescriptor());
        slot.indices.copyFromAsync(cpuIndices, stream);
        slot.upstream.copyFromAsync(cpuUpstream, stream);
        stream.synchronize();
        std::optional<RaggedRuntimeExtent> extent;
        if (activeCount.has_value()) {
            slot.activeCount = activeCount.value();
            extent = raggedRuntimeExtentFromActiveValueCount(slot.activeCount, cfg.numTokens, 1);
        }

        slot.weights = sharedWeights;

        slot.optimizer = optimizer;
        slot.gradient = gradient;

        const bool optimizerSupportsSparseRowUpdateFusion = slot.optimizer->supportsSparseRowUpdateFusion();
        const bool reducerSupportsSparseRowUpdateFusion = supportsEmbeddingSparseGradientFusedSparseRowUpdate(cfg.embeddingDim);
        if (opts.useFusedUpdate && (!optimizerSupportsSparseRowUpdateFusion || !reducerSupportsSparseRowUpdateFusion)) {
            std::ostringstream message;
            message << "THOR_EMBEDDING_BACKWARD_PROFILE_FUSED_UPDATE=1 requested fused sparse-row update profiling for "
                    << cfg.name() << ", but fusion is not supported by ";
            if (!optimizerSupportsSparseRowUpdateFusion && !reducerSupportsSparseRowUpdateFusion) {
                message << "the optimizer and embedding sparse-gradient reducer";
            } else if (!optimizerSupportsSparseRowUpdateFusion) {
                message << "the optimizer";
            } else {
                message << "the embedding sparse-gradient reducer";
            }
            message << ". This benchmark refuses to silently fall back to the materialized path when fused update profiling is requested.";
            throw std::runtime_error(message.str());
        }

        slot.fusedSparseRowUpdate = opts.useFusedUpdate && optimizerSupportsSparseRowUpdateFusion && reducerSupportsSparseRowUpdateFusion;
        if (slot.fusedSparseRowUpdate) {
            SparseRowOptimizerExpression updateExpression = slot.optimizer->toSparseRowUpdateExpression(slot.weights, slot.gradient);
            slot.prepared = extent.has_value()
                                ? prepareEmbeddingSparseGradientWithSparseRowUpdateRagged(slot.indices,
                                                                                          slot.upstream,
                                                                                          slot.gradient,
                                                                                          updateExpression.outputs,
                                                                                          updateExpression.inputs,
                                                                                          updateExpression.indexedOutputs,
                                                                                          std::nullopt,
                                                                                          extent.value())
                                : prepareEmbeddingSparseGradientWithSparseRowUpdate(slot.indices,
                                                                                   slot.upstream,
                                                                                   slot.gradient,
                                                                                   updateExpression.outputs,
                                                                                   updateExpression.inputs,
                                                                                   updateExpression.indexedOutputs,
                                                                                   std::nullopt);
            if (!preparedEmbeddingSparseGradientHasSparseRowUpdate(*slot.prepared)) {
                throw std::runtime_error("Benchmark prepared a producer for fused sparse-row update, but the prepared plan does not contain sparse-row update fusion.");
            }
        } else {
            slot.prepared = extent.has_value() ? prepareEmbeddingSparseGradientRagged(slot.indices, slot.upstream, slot.gradient,
                                                                                      std::nullopt, extent.value())
                                               : prepareEmbeddingSparseGradient(slot.indices, slot.upstream, slot.gradient, std::nullopt);
        }

        if (opts.profileGraph) {
            slot.captured = CapturedEmbeddingSparseGradient(opts.gpu);
            CudaGraphCaptureBuilder builder(stream);
            if (slot.fusedSparseRowUpdate) {
                // As Embedding.cpp captures it: the runtime scalars' node is set before each launch.
                capturePreparedEmbeddingSparseGradientWithSparseRowUpdateRuntimeScalarStorage(
                    builder, *slot.prepared, slot.indices, slot.upstream, slot.gradient, slot.captured);
            } else {
                capturePreparedEmbeddingSparseGradient(builder, *slot.prepared, slot.indices, slot.upstream, slot.gradient, slot.captured);
            }
            slot.graph.emplace(endCaptureAndInstantiatePreparedEmbeddingSparseGradientGraph(builder, slot.captured, stream));
            slot.captured.uploadTargetNodes(stream);
        }
        pool.push_back(std::move(slot));
    }
    stream.synchronize();
    return pool;
}

uint64_t readUnsigned(const Tensor& cpu, uint64_t i) {
    switch (cpu.getDataType()) {
        case DataType::UINT16: return cpu.getMemPtr<uint16_t>()[i];
        case DataType::UINT32: return cpu.getMemPtr<uint32_t>()[i];
        case DataType::UINT64: return cpu.getMemPtr<uint64_t>()[i];
        default: throw std::invalid_argument("Unsupported row dtype.");
    }
}

float readFloat(const Tensor& cpu, uint64_t i) {
    switch (cpu.getDataType()) {
        case DataType::FP32: return cpu.getMemPtr<float>()[i];
        case DataType::FP16: return __half2float(static_cast<const __half*>(cpu.getMemPtr())[i]);
        case DataType::BF16: return __bfloat162float(static_cast<const __nv_bfloat16*>(cpu.getMemPtr())[i]);
        default: throw std::invalid_argument("Unsupported value dtype.");
    }
}

Tensor toCpu(const Tensor& gpu, Stream stream) {
    Tensor cpu(TensorPlacement(TensorPlacement::MemDevices::CPU), gpu.getDescriptor());
    cpu.copyFromAsync(gpu, stream);
    stream.synchronize();
    return cpu;
}

// One launch of the slot's producer (not the graph), then its unique rows (ascending, the sentinel excluded) against
// the host's, and on the materialized path each row's summed gradient (FP32 against a double reference, within 1e-4
// of the sum of the magnitudes). "rows+values", "rows" (fused: the values are the optimizer's), or exits on a mismatch.
std::string verifyCase(PoolSlot& slot, const CaseConfig& cfg, uint32_t batchSize, Stream stream) {
    if (slot.fusedSparseRowUpdate) {
        launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*slot.prepared, slot.indices, slot.upstream, slot.gradient,
                                                                 slot.optimizer->sparseRowUpdateRuntimeScalars(batchSize), stream);
    } else {
        launchPreparedEmbeddingSparseGradient(*slot.prepared, slot.indices, slot.upstream, slot.gradient, stream);
    }
    stream.synchronize();
    const Tensor indices = toCpu(slot.indices, stream);
    const Tensor upstream = toCpu(slot.upstream, stream);
    const Tensor numRows = toCpu(slot.gradient.numRows, stream);
    const Tensor rows = toCpu(slot.gradient.rows, stream);

    std::vector<uint64_t> expectedRows;
    for (uint64_t t = 0; t < cfg.activeTokens; ++t) {
        const uint64_t row = indices.getMemPtr<uint32_t>()[t];
        if (row < cfg.vocabularySize) expectedRows.push_back(row);
    }
    std::sort(expectedRows.begin(), expectedRows.end());
    expectedRows.erase(std::unique(expectedRows.begin(), expectedRows.end()), expectedRows.end());

    auto fail = [&](const std::string& what) {
        throw std::runtime_error("verification FAILED for " + cfg.name() + ": " + what);
    };
    const uint64_t gotRows = readUnsigned(numRows, 0);
    if (gotRows != expectedRows.size())
        fail("num_rows " + std::to_string(gotRows) + ", expected " + std::to_string(expectedRows.size()));
    for (uint64_t r = 0; r < gotRows; ++r) {
        if (readUnsigned(rows, r) != expectedRows[r])
            fail("row " + std::to_string(r) + " is " + std::to_string(readUnsigned(rows, r)) + ", expected " +
                 std::to_string(expectedRows[r]));
    }
    if (slot.fusedSparseRowUpdate) return "rows";

    const Tensor values = toCpu(slot.gradient.values, stream);
    const uint64_t dim = cfg.embeddingDim;
    std::vector<double> sums(expectedRows.size() * dim, 0.0), magnitudes(expectedRows.size() * dim, 0.0);
    for (uint64_t t = 0; t < cfg.activeTokens; ++t) {
        const uint64_t row = indices.getMemPtr<uint32_t>()[t];
        if (row >= cfg.vocabularySize) continue;
        const uint64_t r = static_cast<uint64_t>(std::lower_bound(expectedRows.begin(), expectedRows.end(), row) - expectedRows.begin());
        for (uint64_t d = 0; d < dim; ++d) {
            const double x = readFloat(upstream, t * dim + d);
            sums[r * dim + d] += x;
            magnitudes[r * dim + d] += std::fabs(x);
        }
    }
    for (uint64_t i = 0; i < sums.size(); ++i) {
        const double got = readFloat(values, i);
        if (!(std::fabs(got - sums[i]) <= 1e-4 * magnitudes[i] + 1e-6))
            fail("value " + std::to_string(i) + " is " + std::to_string(got) + ", expected " + std::to_string(sums[i]));
    }
    return "rows+values";
}

void printCsvHeader() {
    std::cout << "case,vocab,dim,tokens,upstream_dtype,row_dtype,dup_mode,optimizer,update_path,low_run_max,ultra_high_run_min,ultra_high_tokens_per_partial,pool_slots,pool_bytes,l2_bytes,"
                 "sparse_gradient_ms,sparse_update_ms,total_backward_update_ms,graph_sparse_gradient_ms,"
                 "active_rows,singleton_rows,duplicate_rows,low_run_rows,high_run_rows,ultra_high_run_rows,"
                 "low_run_tokens,high_run_tokens,ultra_high_run_tokens,max_run_count,"
                 "sort_key_bits,sort_scratch_bytes,runs_scratch_bytes,active_mode,active_tokens,check,graph_step_ms\n";
}

void printCsvRow(const CaseConfig& cfg,
                 const EmbeddingSparseGradientProfileResult& meta,
                 const StageStats& stats,
                 const std::string& updatePath,
                 const std::string& check,
                 int poolSlots,
                 uint64_t poolBytes,
                 uint64_t l2Bytes) {
    std::cout << cfg.name() << ',' << cfg.vocabularySize << ',' << cfg.embeddingDim << ',' << cfg.numTokens << ',' << dtypeName(cfg.upstreamDType) << ','
              << dtypeName(meta.rowDataType) << ',' << cfg.duplicateMode << ',' << cfg.optimizer << ',' << updatePath << ','
              << cfg.lowRunMax << ',' << cfg.ultraHighRunMin << ',' << cfg.ultraHighTokensPerPartial << ',' << poolSlots << ',' << poolBytes << ',' << l2Bytes << ','
              << stats.sparseGradientTotal.mean() << ','
              << stats.sparseSgdUpdate.mean() << ',' << stats.totalBackwardAndUpdate.mean() << ',' << stats.graphSparseGradientTotal.mean() << ','
              << stats.activeRows.mean() << ',' << stats.singletonRows.mean() << ',' << stats.duplicateRows.mean() << ','
              << stats.lowRunRows.mean() << ',' << stats.highRunRows.mean() << ',' << stats.ultraHighRunRows.mean() << ','
              << stats.lowRunTokens.mean() << ',' << stats.highRunTokens.mean() << ',' << stats.ultraHighRunTokens.mean() << ','
              << stats.maxRunCount.mean() << ',' << meta.sortKeyBits << ',' << meta.sortScratchBytes << ',' << meta.runsScratchBytes << ','
              << cfg.activeMode << ',' << cfg.activeTokens << ',' << check << ',' << stats.graphStepTotal.mean() << '\n';
}

bool keepCase(const Options& opts, const CaseConfig& cfg) {
    if (opts.caseFilter.empty()) {
        return true;
    }
    return cfg.name().find(opts.caseFilter) != std::string::npos;
}

void profileCase(const Options& opts, const CaseConfig& cfg, const cudaDeviceProp& prop) {
    Stream stream(opts.gpu);
    const uint64_t l2Bytes = static_cast<uint64_t>(prop.l2CacheSize);
    const int poolSlots = choosePoolSlots(opts, cfg, l2Bytes);
    const uint64_t poolBytes = checkedMul(static_cast<uint64_t>(poolSlots), estimateTouchedBytesPerSlot(cfg), "pool bytes");

    std::cerr << "profiling " << cfg.name() << " pool_slots=" << poolSlots << " estimated_pool_bytes=" << poolBytes << " l2_bytes=" << l2Bytes << '\n';
    const uint64_t targetPoolBytes = std::max(opts.minPoolBytes, 4 * l2Bytes);
    if (poolBytes < targetPoolBytes) {
        std::cerr << "  warning: estimated rotating pool bytes are below the requested anti-L2 target; "
                  << "increase THOR_EMBEDDING_BACKWARD_PROFILE_MAX_POOL_SLOTS or THOR_EMBEDDING_BACKWARD_PROFILE_POOL_SLOTS "
                  << "if this case is being used for final bandwidth claims. target_pool_bytes=" << targetPoolBytes << '\n';
    }
    setEmbeddingSparseGradientRunBucketConfigOverrideForTesting(EmbeddingSparseGradientRunBucketConfig{
        cfg.lowRunMax, cfg.ultraHighRunMin, cfg.ultraHighTokensPerPartial});
    std::vector<PoolSlot> pool = buildPool(opts, cfg, poolSlots, stream);
    const std::string check = opts.verify ? verifyCase(pool.front(), cfg, opts.batchSize, stream) : "off";

    std::optional<Tensor> l2Flush;
    if (opts.flushL2) {
        l2Flush.emplace(TensorPlacement(TensorPlacement::MemDevices::GPU, opts.gpu), TensorDescriptor(DataType::UINT8, {2 * l2Bytes}));
    }
    auto flushL2 = [&] {
        if (!l2Flush.has_value()) return;
        l2Flush->memsetAsync(stream, 0);
        stream.synchronize();
    };

    for (int i = 0; i < opts.warmupIters; ++i) {
        PoolSlot& slot = pool[static_cast<size_t>(i % poolSlots)];
        if (slot.fusedSparseRowUpdate) {
            launchPreparedEmbeddingSparseGradientWithSparseRowUpdate(*slot.prepared,
                                                                     slot.indices,
                                                                     slot.upstream,
                                                                     slot.gradient,
                                                                     slot.optimizer->sparseRowUpdateRuntimeScalars(opts.batchSize),
                                                                     stream);
        } else {
            launchPreparedEmbeddingSparseGradient(*slot.prepared, slot.indices, slot.upstream, slot.gradient, stream);
            if (opts.profileUpdate) {
                slot.optimizer->updateSparseRows(opts.batchSize);
            }
        }
        if (opts.profileGraph && slot.graph.has_value()) {
            launchGraphStep(slot, stream, opts.batchSize);
        }
    }
    stream.synchronize();

    StageStats stats;
    EmbeddingSparseGradientProfileResult meta;
    for (int i = 0; i < opts.measureIters; ++i) {
        PoolSlot& slot = pool[static_cast<size_t>(i % poolSlots)];
        const auto [totalMs, profile] = profileSparseGradient(slot, stream, opts.batchSize);
        meta = profile;
        stats.sparseGradientTotal.add(totalMs);
        stats.activeRows.add(static_cast<double>(profile.activeRows));
        stats.singletonRows.add(static_cast<double>(profile.singletonRows));
        stats.duplicateRows.add(static_cast<double>(profile.duplicateRows));
        stats.lowRunRows.add(static_cast<double>(profile.lowRunRows));
        stats.highRunRows.add(static_cast<double>(profile.highRunRows));
        stats.ultraHighRunRows.add(static_cast<double>(profile.ultraHighRunRows));
        stats.lowRunTokens.add(static_cast<double>(profile.lowRunTokens));
        stats.highRunTokens.add(static_cast<double>(profile.highRunTokens));
        stats.ultraHighRunTokens.add(static_cast<double>(profile.ultraHighRunTokens));
        stats.maxRunCount.add(static_cast<double>(profile.maxRunCount));

        float updateMs = 0.0f;
        if (slot.fusedSparseRowUpdate) {
            // The production fused path performs the optimizer update inside the timed reducer stage.
            stats.sparseSgdUpdate.add(0.0);
        } else if (opts.profileUpdate) {
            updateMs = profileSparseUpdate(slot, stream, opts.batchSize);
            stats.sparseSgdUpdate.add(updateMs);
        }
        stats.totalBackwardAndUpdate.add(totalMs + updateMs);

        if (opts.profileGraph && slot.graph.has_value()) {
            flushL2();
            stats.graphSparseGradientTotal.add(profileGraphSparseGradient(slot, stream, opts.batchSize));
            flushL2();
            stats.graphStepTotal.add(profileGraphStep(slot, stream, opts.batchSize));
        }
    }

    const bool fusedUpdatePath = !pool.empty() && pool.front().fusedSparseRowUpdate;
    printCsvRow(cfg, meta, stats, fusedUpdatePath ? "fused" : "materialized", check, poolSlots, poolBytes, l2Bytes);
}

uint64_t activeTokensFor(const std::string& mode, uint64_t tokens) {
    if (mode == "dense") return tokens;
    size_t used = 0;
    const double fraction = std::stod(mode, &used);
    if (used != mode.size() || !(fraction > 0.0) || fraction > 1.0)
        throw std::invalid_argument("THOR_EMBEDDING_BACKWARD_PROFILE_ACTIVE_FRACTIONS takes dense or numbers in (0, 1]: " + mode);
    return std::min<uint64_t>(tokens, static_cast<uint64_t>(std::floor(fraction * static_cast<double>(tokens))));
}

std::vector<CaseConfig> makeCases(const Options& opts) {
    std::vector<CaseConfig> cases;
    for (uint64_t vocab : opts.vocabs) {
        if (vocab == 0 || vocab > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::invalid_argument("The profiling suite currently generates uint32 token indices and requires 1 <= vocab <= UINT32_MAX.");
        }
        for (uint64_t dim : opts.dims) {
            for (uint64_t tokens : opts.tokens) {
                for (DataType dtype : opts.upstreamDTypes) {
                    for (const std::string& dup : opts.duplicateModes) {
                        for (const std::string& opt : opts.optimizers) {
                            for (uint64_t lowRunMaxRaw : opts.lowRunMaxs) {
                                for (uint64_t ultraHighRunMinRaw : opts.ultraHighRunMins) {
                                    for (uint64_t ultraHighTokensPerPartialRaw : opts.ultraHighTokensPerPartials) {
                                        if (lowRunMaxRaw > std::numeric_limits<uint32_t>::max() ||
                                            ultraHighRunMinRaw > std::numeric_limits<uint32_t>::max() ||
                                            ultraHighTokensPerPartialRaw > std::numeric_limits<uint32_t>::max()) {
                                            throw std::invalid_argument("Embedding sparse backward profile bucket thresholds must fit uint32.");
                                        }
                                        CaseConfig cfg{vocab,
                                                       dim,
                                                       tokens,
                                                       dtype,
                                                       dup,
                                                       opt,
                                                       opts.zipfAlpha,
                                                       opts.zipfRows,
                                                       static_cast<uint32_t>(lowRunMaxRaw),
                                                       static_cast<uint32_t>(ultraHighRunMinRaw),
                                                       static_cast<uint32_t>(ultraHighTokensPerPartialRaw)};
                                        if (cfg.lowRunMax + 1U >= cfg.ultraHighRunMin) {
                                            throw std::invalid_argument("Embedding sparse backward profile requires low_run_max + 1 < ultra_high_run_min.");
                                        }
                                        if (cfg.ultraHighTokensPerPartial == 0U) {
                                            throw std::invalid_argument("Embedding sparse backward profile requires ultra_high_tokens_per_partial > 0.");
                                        }
                                        for (const std::string& active : opts.activeFractions) {
                                            CaseConfig activeCfg = cfg;
                                            activeCfg.activeMode = active;
                                            activeCfg.activeTokens = activeTokensFor(active, tokens);
                                            if (keepCase(opts, activeCfg)) {
                                                cases.push_back(std::move(activeCfg));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return cases;
}

void printUsage() {
    std::cerr << "Thor embedding sparse backward profiling suite\n"
              << "\nEnvironment controls:\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_GPU=0\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_WARMUP_ITERS=6\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_MEASURE_ITERS=24\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_MIN_POOL_BYTES=536870912\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_MIN_POOL_SLOTS=8\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_MAX_POOL_SLOTS=512\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_POOL_SLOTS=0\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_GRAPH=1\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_UPDATE=1\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_FUSED_UPDATE=1\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_INITIALIZE_WEIGHTS=0\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_CASE_FILTER=\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_VOCABS=32768,131072,1048576\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_DIMS=16,32,64,128,256\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_TOKENS=4096,16384,65536\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_UPSTREAM_DTYPES=fp16,bf16,fp32\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_DUPLICATE_MODES=unique,moderate,high,zipf\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_ZIPF_ALPHA=1.1\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_ZIPF_ROWS=0  # 0 means min(tokens, vocab - 1)\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_LOW_RUN_MAXS=16\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_ULTRA_HIGH_RUN_MINS=512\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_ULTRA_HIGH_TOKENS_PER_PARTIALS=1024\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_OPTIMIZERS=sgd  # sgd, momentum, nesterov, adam, adam_bf16\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_ACTIVE_FRACTIONS=dense,1,0.5,0.25  # dense, or the ragged active fraction\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_VERIFY=1\n"
              << "  THOR_EMBEDDING_BACKWARD_PROFILE_FLUSH_L2=1  # a cold L2 before each timed graph and step\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        for (int i = 1; i < argc; ++i) {
            std::string_view arg(argv[i]);
            if (arg == "--help" || arg == "-h") {
                printUsage();
                return 0;
            }
        }

        Options opts;
        ScopedGpu scopedGpu(opts.gpu);
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.gpu));

        std::cerr << "GPU " << opts.gpu << ": " << prop.name << " l2_bytes=" << prop.l2CacheSize << '\n';
        std::vector<CaseConfig> cases = makeCases(opts);
        if (cases.empty()) {
            std::cerr << "No cases selected. Check THOR_EMBEDDING_BACKWARD_PROFILE_CASE_FILTER.\n";
            return 2;
        }

        printCsvHeader();
        for (const CaseConfig& cfg : cases) {
            profileCase(opts, cfg, prop);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "embedding sparse backward profile failed: " << e.what() << '\n';
        return 1;
    }
}
