// The GPU finite check (launchFiniteCheck, the FiniteCheck layer's kernel) against the kernel it replaced (legacy:
// every element converted to double, one element per thread, atomics per non-finite element) and a device copy.
//
// --nonfinite sets the share of non-finite elements: none, sparse (1 in 10000, NaN / +inf / -inf in turn) or all (NaN).
// check / legacy: what the layer does on the device, back to back: zero the result, run the check. A sample is `sets`
// calls between two events, each set on its own tensor (so a set's data are not left in L2 by the call before when the
// sets together are larger than L2), the reported time the sample over the sets.
// report / legacy_report: the layer's whole call, timed on the host one call at a time: zero the result, check, copy
// the result back, synchronize, and (report) finishFiniteCheck, which samples when something non-finite was found.
// TB/s counts the tensor's bytes (a read); the copy's counts its read and its write. Times are medians. Both checks'
// counts are compared with the host once per case, and the new check's samples.
//
// Options: --elements a,b (default 4096,1048576,16777216,134217728), --dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2 (default
// all five), --nonfinite none,sparse,all (default all three), --variants check,report,legacy,legacy_report,copy, --samples n, --warmup n,
// --pool-bytes n (default 1 GiB), --max-sets n, --no-verify, --csv path.

#include "DeepLearning/Implementation/Layers/Utility/FiniteCheckKernel.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace ThorImplementation;

namespace {

// ---- The replaced kernel (1721), for comparison ----

namespace legacy {

template <typename T>
__device__ __forceinline__ double toDouble(T value) {
    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, __nv_fp8_e4m3> ||
                  std::is_same_v<T, __nv_fp8_e5m2>) {
        return static_cast<double>(static_cast<float>(value));
    } else {
        return static_cast<double>(value);
    }
}

template <typename T>
__global__ void finiteCheckKernel(const T* data, uint64_t numElements, uint32_t maxReportedIndices, FiniteCheckResult* result) {
    if (blockIdx.x == 0 && threadIdx.x == 0) result->checkedElements = numElements;
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t index = first; index < numElements; index += stride) {
        const double value = toDouble(data[index]);
        FiniteCheckSampleKind kind = FiniteCheckSampleKind::NONE;
        if (isnan(value)) {
            kind = FiniteCheckSampleKind::NAN_VALUE;
            atomicAdd(reinterpret_cast<unsigned long long*>(&result->nanCount), 1ULL);
        } else if (isinf(value)) {
            if (value < 0.0) {
                kind = FiniteCheckSampleKind::NEGATIVE_INFINITY;
                atomicAdd(reinterpret_cast<unsigned long long*>(&result->negativeInfinityCount), 1ULL);
            } else {
                kind = FiniteCheckSampleKind::POSITIVE_INFINITY;
                atomicAdd(reinterpret_cast<unsigned long long*>(&result->positiveInfinityCount), 1ULL);
            }
        }
        if (kind == FiniteCheckSampleKind::NONE) continue;
        const unsigned long long sample = atomicAdd(reinterpret_cast<unsigned long long*>(&result->totalNonFinite), 1ULL);
        if (sample < maxReportedIndices) {
            result->flatIndices[sample] = index;
            result->kinds[sample] = static_cast<uint32_t>(kind);
        }
    }
}

template <typename T>
void launchTyped(const void* data, uint64_t n, FiniteCheckResult* result, cudaStream_t stream) {
    const uint32_t blocks = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>((n + 255) / 256, 65535)));
    finiteCheckKernel<T><<<blocks, 256, 0, stream>>>(static_cast<const T*>(data), n, FINITE_CHECK_MAX_REPORTED_INDICES, result);
}

void launch(const void* data, DataType dataType, uint64_t n, FiniteCheckResult* result, cudaStream_t stream) {
    switch (dataType) {
        case DataType::FP16:
            return launchTyped<half>(data, n, result, stream);
        case DataType::BF16:
            return launchTyped<__nv_bfloat16>(data, n, result, stream);
        case DataType::FP32:
            return launchTyped<float>(data, n, result, stream);
        case DataType::FP8_E4M3:
            return launchTyped<__nv_fp8_e4m3>(data, n, result, stream);
        default:
            return launchTyped<__nv_fp8_e5m2>(data, n, result, stream);
    }
}

}  // namespace legacy

struct Options {
    std::vector<uint64_t> elements{4096, 1ULL << 20, 1ULL << 24, 1ULL << 27};
    std::vector<std::string> dtypes{"bf16", "fp16", "fp32", "fp8e4m3", "fp8e5m2"};
    std::vector<std::string> nonfinite{"none", "sparse", "all"};
    std::vector<std::string> variants{"check", "report", "legacy", "legacy_report", "copy"};
    int samples = 20;
    int warmup = 3;
    uint64_t poolBytes = 1ULL << 30;
    int maxSets = 64;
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

void requireAll(const std::vector<std::string>& got, const std::vector<std::string>& allowed, const std::string& option) {
    for (const std::string& g : got) {
        if (std::find(allowed.begin(), allowed.end(), g) == allowed.end()) throw std::invalid_argument(option + " does not take " + g);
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
        if (arg == "--elements") {
            o.elements.clear();
            for (const std::string& s : split(value())) o.elements.push_back(std::stoull(s));
        } else if (arg == "--dtypes") {
            o.dtypes = split(value());
            requireAll(o.dtypes, {"bf16", "fp16", "fp32", "fp8e4m3", "fp8e5m2"}, arg);
        } else if (arg == "--nonfinite") {
            o.nonfinite = split(value());
            requireAll(o.nonfinite, {"none", "sparse", "all"}, arg);
        } else if (arg == "--variants") {
            o.variants = split(value());
            requireAll(o.variants, {"check", "report", "legacy", "legacy_report", "copy"}, arg);
        } else if (arg == "--samples") {
            o.samples = std::stoi(value());
        } else if (arg == "--warmup") {
            o.warmup = std::stoi(value());
        } else if (arg == "--pool-bytes") {
            o.poolBytes = std::stoull(value());
        } else if (arg == "--max-sets") {
            o.maxSets = std::stoi(value());
        } else if (arg == "--no-verify") {
            o.verify = false;
        } else if (arg == "--csv") {
            o.csv = value();
        } else {
            throw std::invalid_argument(
                "usage: thor_finite_check_benchmark [--elements a,b] [--dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2] [--nonfinite none,sparse,all] "
                "[--variants check,report,legacy,legacy_report,copy] [--samples n] [--warmup n] [--pool-bytes n] [--max-sets n] [--no-verify] [--csv path]");
        }
    }
    if (o.samples < 1 || o.warmup < 0 || o.maxSets < 2) throw std::invalid_argument("bad --samples, --warmup or --max-sets (at least 2)");
    return o;
}

DataType dtypeOf(const std::string& name) {
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    if (name == "fp32") return DataType::FP32;
    if (name == "fp8e4m3") return DataType::FP8_E4M3;
    return DataType::FP8_E5M2;
}

TensorPlacement gpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }
TensorPlacement cpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::CPU); }

// Non-finite bit patterns: NaN, +inf, -inf (E4M3 has no infinity: NaN for all three).
uint64_t nonFiniteBits(DataType dataType, int kind) {
    switch (dataType) {
        case DataType::FP16:
            return kind == 0 ? 0x7E00 : kind == 1 ? 0x7C00 : 0xFC00;
        case DataType::BF16:
            return kind == 0 ? 0x7FC0 : kind == 1 ? 0x7F80 : 0xFF80;
        case DataType::FP32:
            return kind == 0 ? 0x7FC00000 : kind == 1 ? 0x7F800000 : 0xFF800000;
        case DataType::FP8_E5M2:
            return kind == 0 ? 0x7E : kind == 1 ? 0x7C : 0xFC;
        default:
            return 0x7F;
    }
}

struct Result {
    std::string variant;
    double median = 0, p10 = 0, p90 = 0, tbps = 0;
    std::string check = "-";
};

void runCase(const Options& o, const std::string& dtypeName, uint64_t elements, const std::string& nonfinite, Stream& stream, std::ostream* csv) {
    const DataType dtype = dtypeOf(dtypeName);
    const uint64_t elementBytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
    const uint64_t bytes = elements * elementBytes;

    std::vector<uint8_t> data(bytes);
    FiniteCheckResult want{};
    want.checkedElements = elements;
    const uint64_t one = Tensor::storageBitsOf(dtype, 0.5);
    for (uint64_t i = 0; i < elements; ++i) {
        uint64_t bits = one;
        int kind = -1;
        if (nonfinite == "all") {
            kind = 0;
        } else if (nonfinite == "sparse" && i % 10000 == 9999) {
            kind = static_cast<int>((i / 10000) % 3);
        }
        if (kind >= 0) {
            bits = nonFiniteBits(dtype, kind);
            const bool nan = kind == 0 || dtype == DataType::FP8_E4M3;
            want.nanCount += nan ? 1 : 0;
            want.positiveInfinityCount += !nan && kind == 1 ? 1 : 0;
            want.negativeInfinityCount += !nan && kind == 2 ? 1 : 0;
            if (want.totalNonFinite < FINITE_CHECK_MAX_REPORTED_INDICES) {
                want.flatIndices[want.totalNonFinite] = i;
                want.kinds[want.totalNonFinite] = nan ? 1 : kind == 1 ? 2 : 3;
            }
            ++want.totalNonFinite;
        }
        std::memcpy(data.data() + i * elementBytes, &bits, elementBytes);
    }

    const TensorDescriptor descriptor(dtype, {elements});
    Tensor host(cpuPlacement(), descriptor);
    std::memcpy(host.getMemPtr(), data.data(), bytes);
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / bytes + 1, 2, static_cast<uint64_t>(o.maxSets)));
    std::vector<Tensor> pool(sets);
    for (Tensor& t : pool) {
        t = Tensor(gpuPlacement(), descriptor);
        t.copyFromAsync(host, stream);
    }
    FiniteCheckResult* results = nullptr;
    CUDA_CHECK(cudaMalloc(&results, sizeof(FiniteCheckResult) * sets));
    void* workspace = nullptr;  // one for all sets: the calls run one after another on the stream
    CUDA_CHECK(cudaMalloc(&workspace, finiteCheckWorkspaceBytes()));
    stream.synchronize();
    cudaStream_t s = stream.getStream();

    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));
    auto measure = [&](Result& r, const auto& launch) {
        std::vector<double> times;
        for (int sample = 0; sample < o.warmup + o.samples; ++sample) {
            CUDA_CHECK(cudaEventRecord(startEvent, s));
            for (int i = 0; i < sets; ++i) launch(i);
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
    auto check = [&](Result& r, const auto& launch, bool samples) {
        if (!o.verify) return;
        launch(0);
        FiniteCheckResult got{};
        CUDA_CHECK(cudaMemcpyAsync(&got, results, sizeof(got), cudaMemcpyDeviceToHost, s));
        stream.synchronize();
        bool ok = got.checkedElements == want.checkedElements && got.totalNonFinite == want.totalNonFinite && got.nanCount == want.nanCount &&
                  got.positiveInfinityCount == want.positiveInfinityCount && got.negativeInfinityCount == want.negativeInfinityCount;
        if (samples) {
            finishFiniteCheck(got, pool[0].getMemPtr(), dtype, workspace, FINITE_CHECK_MAX_REPORTED_INDICES, stream);
            const uint64_t reported = std::min<uint64_t>(want.totalNonFinite, FINITE_CHECK_MAX_REPORTED_INDICES);
            for (uint64_t i = 0; i < reported; ++i) ok = ok && got.flatIndices[i] == want.flatIndices[i] && got.kinds[i] == want.kinds[i];
        }
        r.check = ok ? "ok" : "FAIL";
    };
    const auto newCheck = [&](int i) {
        CUDA_CHECK(cudaMemsetAsync(results + i, 0, sizeof(FiniteCheckResult), s));
        launchFiniteCheck(pool[i].getMemPtr(), dtype, elements, FINITE_CHECK_MAX_REPORTED_INDICES, results + i, stream);
    };
    const auto oldCheck = [&](int i) {
        CUDA_CHECK(cudaMemsetAsync(results + i, 0, sizeof(FiniteCheckResult), s));
        legacy::launch(pool[i].getMemPtr(), dtype, elements, results + i, s);
    };

    // The layer's whole call, timed on the host.
    auto measureHost = [&](Result& r, const auto& call) {
        std::vector<double> times;
        for (int sample = 0; sample < o.warmup + o.samples; ++sample) {
            for (int i = 0; i < sets; ++i) {
                const auto start = std::chrono::steady_clock::now();
                call(i);
                const auto stop = std::chrono::steady_clock::now();
                if (sample >= o.warmup) times.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
            }
        }
        std::sort(times.begin(), times.end());
        r.median = times[times.size() / 2];
        r.p10 = times[times.size() / 10];
        r.p90 = times[times.size() * 9 / 10];
    };
    const auto newReport = [&](int i) {
        newCheck(i);
        FiniteCheckResult got{};
        CUDA_CHECK(cudaMemcpyAsync(&got, results + i, sizeof(got), cudaMemcpyDeviceToHost, s));
        stream.synchronize();
        finishFiniteCheck(got, pool[i].getMemPtr(), dtype, workspace, FINITE_CHECK_MAX_REPORTED_INDICES, stream);
    };
    const auto oldReport = [&](int i) {
        oldCheck(i);
        FiniteCheckResult got{};
        CUDA_CHECK(cudaMemcpyAsync(&got, results + i, sizeof(got), cudaMemcpyDeviceToHost, s));
        stream.synchronize();
    };

    const auto wanted = [&](const char* v) { return std::find(o.variants.begin(), o.variants.end(), v) != o.variants.end(); };
    std::vector<Result> rows;
    if (wanted("check")) {
        Result r;
        r.variant = "check";
        check(r, newCheck, true);
        measure(r, newCheck);
        r.tbps = static_cast<double>(bytes) / (r.median * 1e6);
        rows.push_back(r);
    }
    if (wanted("report")) {
        Result r;
        r.variant = "report";
        measureHost(r, newReport);
        r.tbps = static_cast<double>(bytes) / (r.median * 1e6);
        rows.push_back(r);
    }
    if (wanted("legacy")) {
        Result r;
        r.variant = "legacy";
        check(r, oldCheck, false);
        measure(r, oldCheck);
        r.tbps = static_cast<double>(bytes) / (r.median * 1e6);
        rows.push_back(r);
    }
    if (wanted("legacy_report")) {
        Result r;
        r.variant = "legacy_report";
        measureHost(r, oldReport);
        r.tbps = static_cast<double>(bytes) / (r.median * 1e6);
        rows.push_back(r);
    }
    if (wanted("copy")) {
        Result r;
        r.variant = "copy";
        measure(r, [&](int i) {
            CUDA_CHECK(cudaMemcpyAsync(pool[(i + 1) % sets].getMemPtr(), pool[i].getMemPtr(), bytes, cudaMemcpyDeviceToDevice, s));
        });
        r.tbps = 2.0 * static_cast<double>(bytes) / (r.median * 1e6);
        rows.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));
    CUDA_CHECK(cudaFree(results));
    CUDA_CHECK(cudaFree(workspace));

    std::printf("%-7s elements %-10llu nonfinite %-6s sets %-2d:", dtypeName.c_str(), static_cast<unsigned long long>(elements), nonfinite.c_str(), sets);
    for (const Result& r : rows) std::printf("  %s %.2f us %.3f TB/s [%s]", r.variant.c_str(), r.median, r.tbps, r.check.c_str());
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : rows) {
            *csv << r.variant << ',' << dtypeName << ',' << elements << ',' << nonfinite << ',' << sets << ',' << r.median << ',' << r.p10 << ','
                 << r.p90 << ',' << r.tbps << ',' << r.check << '\n';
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
            csvFile << "variant,dtype,elements,nonfinite,sets,median_us,p10_us,p90_us,tbps,check\n";
        }
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t elements : o.elements) {
                if (elements == 0) throw std::invalid_argument("--elements must be positive");
                for (const std::string& nonfinite : o.nonfinite) runCase(o, dtype, elements, nonfinite, stream, csv);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "finite check benchmark failed: " << e.what() << '\n';
        return 1;
    }
}
