// Dense <-> ragged adapters (raggedFromDense and raggedToDense: the PaddedDenseToRagged and RaggedToPaddedDense layers,
// forward and backward) against a device copy. Each call is the whole adapter as the layers make it: the offsets'
// validation and the copy.
//
// Every one of `batch` rows of the dense [batch, maxlen, hidden] tensor holds L_b values (--fill full: L_b = maxlen;
// half: maxlen / 2; mixed: from 0 to maxlen, a hash of b). Reported per variant: the median us per call and TB/s of
// the bytes it has to move. fromDense: read and write the active values (2 x active bytes). toDense: write the whole
// dense tensor and read the active values (dense bytes + active bytes). The copy is a device copy of the active
// bytes, its TB/s on its read and its write.
//
// A sample is `sets` calls back to back between two events, each set on its own tensors (so a set's data are not left
// in L2 by the call before when the sets together are larger than L2); the reported time is the sample over the sets,
// the median of the samples. Both directions are checked once per case, byte for byte, against the host (the padding
// as Tensor::fill stores it).
//
// Options: --batch a,b (default 8,64,512), --maxlen a,b (default 256,2048), --hidden a,b (default 64,1024,4096), --fill
// full,half,mixed (default full,mixed), --dtypes bf16,fp16,fp32,fp8e4m3 (default bf16,fp32,fp8e4m3), --offsets64,
// --variants fromdense,todense,copy, --samples n, --warmup n, --pool-bytes n (default 1 GiB), --max-sets n, --max-bytes
// n (cases whose dense tensor is larger are skipped, default 1 GiB), --no-verify, --csv path.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Ragged/RaggedDenseAdapters.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

struct Options {
    std::vector<uint64_t> batch{8, 64, 512};
    std::vector<uint64_t> maxlen{256, 2048};
    std::vector<uint64_t> hidden{64, 1024, 4096};
    std::vector<std::string> fills{"full", "mixed"};
    std::vector<std::string> dtypes{"bf16", "fp32", "fp8e4m3"};
    bool offsets64 = false;
    std::vector<std::string> variants{"fromdense", "todense", "copy"};
    int samples = 20;
    int warmup = 3;
    uint64_t poolBytes = 1ULL << 30;
    int maxSets = 64;
    uint64_t maxBytes = 1ULL << 30;
    bool verify = true;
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
        } else if (arg == "--hidden") {
            o.hidden = numbers();
        } else if (arg == "--fill") {
            o.fills = split(value());
            for (const std::string& f : o.fills) {
                if (f != "full" && f != "half" && f != "mixed") throw std::invalid_argument("--fill takes full, half, mixed");
            }
        } else if (arg == "--dtypes") {
            o.dtypes = split(value());
            for (const std::string& d : o.dtypes) {
                if (d != "bf16" && d != "fp16" && d != "fp32" && d != "fp8e4m3") throw std::invalid_argument("--dtypes takes bf16, fp16, fp32, fp8e4m3");
            }
        } else if (arg == "--offsets64") {
            o.offsets64 = true;
        } else if (arg == "--variants") {
            o.variants = split(value());
            for (const std::string& v : o.variants) {
                if (v != "fromdense" && v != "todense" && v != "copy") throw std::invalid_argument("--variants takes fromdense, todense, copy");
            }
        } else if (arg == "--samples") {
            o.samples = std::stoi(value());
        } else if (arg == "--warmup") {
            o.warmup = std::stoi(value());
        } else if (arg == "--pool-bytes") {
            o.poolBytes = std::stoull(value());
        } else if (arg == "--max-sets") {
            o.maxSets = std::stoi(value());
        } else if (arg == "--max-bytes") {
            o.maxBytes = std::stoull(value());
        } else if (arg == "--no-verify") {
            o.verify = false;
        } else if (arg == "--csv") {
            o.csv = value();
        } else {
            throw std::invalid_argument(
                "usage: thor_ragged_dense_adapter_benchmark [--batch a,b] [--maxlen a,b] [--hidden a,b] [--fill full,half,mixed] "
                "[--dtypes bf16,fp16,fp32,fp8e4m3] [--offsets64] [--variants fromdense,todense,copy] [--samples n] [--warmup n] "
                "[--pool-bytes n] [--max-sets n] [--max-bytes n] [--no-verify] [--csv path]");
        }
    }
    if (o.samples < 1 || o.warmup < 0 || o.maxSets < 1) throw std::invalid_argument("bad --samples, --warmup or --max-sets");
    return o;
}

DataType dtypeOf(const std::string& name) {
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    if (name == "fp32") return DataType::FP32;
    return DataType::FP8_E4M3;
}

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

TensorPlacement gpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }
TensorPlacement cpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::CPU); }

Tensor upload(const TensorDescriptor& descriptor, const void* bytes, Stream& stream) {
    Tensor host(cpuPlacement(), descriptor);
    std::memcpy(host.getMemPtr(), bytes, host.getArraySizeInBytes());
    Tensor device(gpuPlacement(), descriptor);
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<uint8_t> download(const Tensor& device, Stream& stream) {
    Tensor host(cpuPlacement(), device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    const uint8_t* p = static_cast<const uint8_t*>(host.getMemPtr());
    return std::vector<uint8_t>(p, p + host.getArraySizeInBytes());
}

struct Set {
    Tensor dense, packed, values, denseOut, errors;
};

struct Result {
    std::string variant;
    double median = 0, p10 = 0, p90 = 0, tbps = 0;
    std::string check = "-";
};

void runCase(const Options& o, const std::string& dtypeName, uint64_t batch, uint64_t maxlen, uint64_t hidden, const std::string& fill,
             Stream& stream, std::ostream* csv) {
    const DataType dtype = dtypeOf(dtypeName);
    const uint64_t valueBytes = hidden * TensorDescriptor::getElementSizeInBytes(dtype);
    std::vector<uint64_t> lengths(batch);
    for (uint64_t b = 0; b < batch; ++b) {
        lengths[b] = fill == "full" ? maxlen : fill == "half" ? maxlen / 2 : mix(b * 7919 + 13) % (maxlen + 1);
    }
    std::vector<uint64_t> hostOffsets{0};
    for (const uint64_t n : lengths) hostOffsets.push_back(hostOffsets.back() + n);
    const uint64_t active = hostOffsets.back();
    const uint64_t capacity = std::max<uint64_t>(1, batch * maxlen);
    const uint64_t denseBytes = batch * maxlen * valueBytes;
    const uint64_t activeBytes = active * valueBytes;
    const uint64_t setBytes = 2 * denseBytes + 2 * capacity * valueBytes;
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / setBytes + 1, 1, static_cast<uint64_t>(o.maxSets)));
    cudaStream_t s = stream.getStream();
    constexpr double kPadding = -1.0;

    const DataType offsetType = o.offsets64 ? DataType::UINT64 : DataType::UINT32;
    std::vector<uint8_t> offsetBytes;
    for (const uint64_t off : hostOffsets) {
        if (o.offsets64) {
            offsetBytes.insert(offsetBytes.end(), reinterpret_cast<const uint8_t*>(&off), reinterpret_cast<const uint8_t*>(&off) + 8);
        } else {
            const uint32_t off32 = static_cast<uint32_t>(off);
            offsetBytes.insert(offsetBytes.end(), reinterpret_cast<const uint8_t*>(&off32), reinterpret_cast<const uint8_t*>(&off32) + 4);
        }
    }
    Tensor offsets = upload(TensorDescriptor(offsetType, {batch + 1}), offsetBytes.data(), stream);
    RowPartitionRuntime(offsets, RowPartitionDescriptor(batch, capacity, offsetType)).setHostOffsets(hostOffsets);

    const TensorDescriptor denseDescriptor(dtype, {batch, maxlen, hidden});
    const TensorDescriptor packedDescriptor(dtype, {capacity, hidden});
    std::vector<uint8_t> dense(denseBytes), packed(capacity * valueBytes);
    for (uint64_t i = 0; i < dense.size(); ++i) dense[i] = static_cast<uint8_t>(mix(i));
    for (uint64_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<uint8_t>(mix(i ^ 0xABCDEFULL));
    std::vector<Set> pool(sets);
    pool[0].dense = upload(denseDescriptor, dense.data(), stream);
    pool[0].packed = upload(packedDescriptor, packed.data(), stream);
    for (int i = 0; i < sets; ++i) {
        if (i > 0) {
            pool[i].dense = pool[0].dense.clone();
            pool[i].dense.copyFromAsync(pool[0].dense, stream);
            pool[i].packed = pool[0].packed.clone();
            pool[i].packed.copyFromAsync(pool[0].packed, stream);
        }
        pool[i].values = Tensor(gpuPlacement(), packedDescriptor);
        pool[i].denseOut = Tensor(gpuPlacement(), denseDescriptor);
        pool[i].errors = Tensor(gpuPlacement(), TensorDescriptor(DataType::UINT32, {1}));
    }
    stream.synchronize();

    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));
    auto measure = [&](Result& r, const auto& launch) {
        std::vector<double> times;
        for (int sample = 0; sample < o.warmup + o.samples; ++sample) {
            CUDA_CHECK(cudaEventRecord(startEvent, s));
            for (Set& set : pool) launch(set);
            CUDA_CHECK(cudaEventRecord(stopEvent, s));
            CUDA_CHECK(cudaEventSynchronize(stopEvent));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, startEvent, stopEvent));
            if (sample >= o.warmup) times.push_back(static_cast<double>(ms) * 1000.0 / sets);
        }
        std::sort(times.begin(), times.end());
        r.median = times[times.size() / 2];
        r.p10 = times[times.size() / 10];
        r.p90 = times[times.size() * 9 / 10];
    };
    const auto fromDense = [&](Set& set) { static_cast<void>(raggedFromDense(set.dense, offsets, set.values, set.errors, stream)); };
    const auto toDense = [&](Set& set) {
        RaggedTensor ragged(set.packed, offsets);
        raggedToDense(ragged, set.denseOut, kPadding, set.errors, stream);
    };

    const auto wanted = [&](const char* v) { return std::find(o.variants.begin(), o.variants.end(), v) != o.variants.end(); };
    std::vector<Result> results;
    if (wanted("fromdense")) {
        Result r;
        r.variant = "fromdense";
        if (o.verify) {
            CUDA_CHECK(cudaMemsetAsync(pool[0].values.getMemPtr(), 0xA5, pool[0].values.getArraySizeInBytes(), s));
            fromDense(pool[0]);
            const std::vector<uint8_t> got = download(pool[0].values, stream);
            bool ok = true;
            for (uint64_t b = 0; b < batch && ok; ++b) {
                ok = std::memcmp(got.data() + hostOffsets[b] * valueBytes, dense.data() + b * maxlen * valueBytes, lengths[b] * valueBytes) == 0;
            }
            for (uint64_t i = activeBytes; i < got.size() && ok; ++i) ok = got[i] == 0xA5;
            r.check = ok ? "ok" : "FAIL";
        }
        measure(r, fromDense);
        r.tbps = 2.0 * static_cast<double>(activeBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("todense")) {
        Result r;
        r.variant = "todense";
        if (o.verify) {
            Tensor one(gpuPlacement(), TensorDescriptor(dtype, {1}));
            one.fill(kPadding, stream);
            const std::vector<uint8_t> padding = download(one, stream);
            const uint64_t elementBytes = TensorDescriptor::getElementSizeInBytes(dtype);
            std::vector<uint8_t> paddedRow(maxlen * valueBytes);
            for (uint64_t i = 0; i < maxlen * hidden; ++i) std::memcpy(paddedRow.data() + i * elementBytes, padding.data(), elementBytes);
            CUDA_CHECK(cudaMemsetAsync(pool[0].denseOut.getMemPtr(), 0xA5, pool[0].denseOut.getArraySizeInBytes(), s));
            toDense(pool[0]);
            const std::vector<uint8_t> got = download(pool[0].denseOut, stream);
            bool ok = true;
            for (uint64_t b = 0; b < batch && ok; ++b) {
                const uint8_t* row = got.data() + b * maxlen * valueBytes;
                ok = std::memcmp(row, packed.data() + hostOffsets[b] * valueBytes, lengths[b] * valueBytes) == 0 &&
                     std::memcmp(row + lengths[b] * valueBytes, paddedRow.data(), (maxlen - lengths[b]) * valueBytes) == 0;
            }
            r.check = ok ? "ok" : "FAIL";
        }
        measure(r, toDense);
        r.tbps = static_cast<double>(denseBytes + activeBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("copy") && activeBytes > 0) {
        Result r;
        r.variant = "copy";
        measure(r, [&](Set& set) {
            CUDA_CHECK(cudaMemcpyAsync(set.values.getMemPtr(), set.dense.getMemPtr(), activeBytes, cudaMemcpyDeviceToDevice, s));
        });
        r.tbps = 2.0 * static_cast<double>(activeBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));

    std::printf("%-7s batch %-4llu maxlen %-5llu hidden %-5llu fill %-5s sets %-2d:", dtypeName.c_str(), static_cast<unsigned long long>(batch),
                static_cast<unsigned long long>(maxlen), static_cast<unsigned long long>(hidden), fill.c_str(), sets);
    for (const Result& r : results) std::printf("  %s %.2f us %.3f TB/s [%s]", r.variant.c_str(), r.median, r.tbps, r.check.c_str());
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : results) {
            *csv << r.variant << ',' << dtypeName << ',' << batch << ',' << maxlen << ',' << hidden << ',' << fill << ',' << sets << ','
                 << r.median << ',' << r.p10 << ',' << r.p90 << ',' << r.tbps << ',' << r.check << '\n';
        }
        csv->flush();
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        ScopedGpu scopedGpu(0);
        Stream stream(0);
        std::ofstream csvFile;
        if (!o.csv.empty()) {
            csvFile.open(o.csv);
            csvFile << "variant,dtype,batch,maxlen,hidden,fill,sets,median_us,p10_us,p90_us,tbps,check\n";
        }
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t hidden : o.hidden) {
                for (const uint64_t maxlen : o.maxlen) {
                    for (const uint64_t batch : o.batch) {
                        if (batch == 0 || maxlen == 0 || hidden == 0) throw std::invalid_argument("sizes must be positive");
                        if (batch * maxlen * hidden * TensorDescriptor::getElementSizeInBytes(dtypeOf(dtype)) > o.maxBytes) continue;
                        for (const std::string& fill : o.fills) runCase(o, dtype, batch, maxlen, hidden, fill, stream, csv);
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ragged dense adapter benchmark failed: " << e.what() << '\n';
        return 1;
    }
}
