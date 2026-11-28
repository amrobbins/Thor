// Fanout backward sum (launchSum: what TensorFanout::sumErrorInputsByDType runs when two or more consumers of a tensor
// send a gradient back; one input after dynamic pruning is a copy) against a device copy.
//
// Reported per variant: the median us per launch and TB/s of the bytes the operation has to move: read N inputs and
// write one output, (N + 1) x rows x hidden x element size. The copy's TB/s counts its read and its write of one
// tensor. rows x hidden is only the element count: the sum is elementwise.
//
// A sample is `sets` launches back to back between two events, each on its own inputs and output (so a set's inputs
// are not left in L2 by the launch before when the sets together are larger than L2); the reported time is the sample
// over the sets, the median of the samples. The sum is checked once per case, bit for bit, against the host sum in
// input order in FP32 rounded once to the element type (ThorLowPrecision::castToStorage: FP8 saturates to the largest
// finite value, FP16 overflows to inf). That is what the 1654 kernel computed and what launchSum keeps.
// The input values are scaled so that some sums of three or four inputs overflow FP16 and saturate FP8.
//
// Options: --rows a,b (default 2048,8192,32768), --hidden a,b (default 1024,4096,16384), --inputs a,b (default
// 1,2,3,4), --dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2, --variants thor,copy, --samples n, --warmup n, --pool-bytes n
// (the sets together are at least this, default 1 GiB), --max-sets n, --max-elements n (cases with more rows x hidden
// are skipped, default 2^29), --no-verify, --csv path.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Arithmetic/Sum.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

struct Options {
    std::vector<uint64_t> rows{2048, 8192, 32768};
    std::vector<uint64_t> hidden{1024, 4096, 16384};
    std::vector<uint64_t> inputs{1, 2, 3, 4};
    std::vector<std::string> dtypes{"bf16", "fp16", "fp32", "fp8e4m3", "fp8e5m2"};
    std::vector<std::string> variants{"thor", "copy"};
    int samples = 20;
    int warmup = 3;
    uint64_t poolBytes = 1ULL << 30;
    int maxSets = 64;
    uint64_t maxElements = 1ULL << 29;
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
        if (arg == "--rows") {
            o.rows = numbers();
        } else if (arg == "--hidden") {
            o.hidden = numbers();
        } else if (arg == "--inputs") {
            o.inputs = numbers();
            for (const uint64_t n : o.inputs) {
                if (n < 1 || n > 64) throw std::invalid_argument("--inputs takes 1 to 64");
            }
        } else if (arg == "--dtypes") {
            o.dtypes = split(value());
            for (const std::string& d : o.dtypes) {
                if (d != "bf16" && d != "fp16" && d != "fp32" && d != "fp8e4m3" && d != "fp8e5m2") {
                    throw std::invalid_argument("--dtypes takes bf16, fp16, fp32, fp8e4m3, fp8e5m2");
                }
            }
        } else if (arg == "--variants") {
            o.variants = split(value());
            for (const std::string& v : o.variants) {
                if (v != "thor" && v != "copy") throw std::invalid_argument("--variants takes thor, copy");
            }
        } else if (arg == "--samples") {
            o.samples = std::stoi(value());
        } else if (arg == "--warmup") {
            o.warmup = std::stoi(value());
        } else if (arg == "--pool-bytes") {
            o.poolBytes = std::stoull(value());
        } else if (arg == "--max-sets") {
            o.maxSets = std::stoi(value());
        } else if (arg == "--max-elements") {
            o.maxElements = std::stoull(value());
        } else if (arg == "--no-verify") {
            o.verify = false;
        } else if (arg == "--csv") {
            o.csv = value();
        } else {
            throw std::invalid_argument(
                "usage: thor_fanout_sum_benchmark [--rows a,b] [--hidden a,b] [--inputs a,b] "
                "[--dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2] [--variants thor,copy] [--samples n] [--warmup n] "
                "[--pool-bytes n] [--max-sets n] [--max-elements n] [--no-verify] [--csv path]");
        }
    }
    if (o.samples < 1 || o.warmup < 0 || o.maxSets < 1) throw std::invalid_argument("bad --samples, --warmup or --max-sets");
    return o;
}

// Element types: the Thor dtype, a name, the scale of the input values (gradient-like for BF16 / FP32; large enough
// for FP16 and FP8 that some sums of three or four inputs overflow or saturate), and the conversion from float.
template <typename T>
struct Element;
template <>
struct Element<float> {
    static constexpr DataType dtype = DataType::FP32;
    static constexpr const char* name = "fp32";
    static constexpr float scale = 1.0f;
    static float toFloat(float v) { return v; }
};
template <>
struct Element<__half> {
    static constexpr DataType dtype = DataType::FP16;
    static constexpr const char* name = "fp16";
    static constexpr float scale = 16384.0f;
    static float toFloat(__half v) { return __half2float(v); }
};
template <>
struct Element<__nv_bfloat16> {
    static constexpr DataType dtype = DataType::BF16;
    static constexpr const char* name = "bf16";
    static constexpr float scale = 1.0f;
    static float toFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
};
template <>
struct Element<__nv_fp8_e4m3> {
    static constexpr DataType dtype = DataType::FP8_E4M3;
    static constexpr const char* name = "fp8e4m3";
    static constexpr float scale = 128.0f;
    static float toFloat(__nv_fp8_e4m3 v) { return static_cast<float>(v); }
};
template <>
struct Element<__nv_fp8_e5m2> {
    static constexpr DataType dtype = DataType::FP8_E5M2;
    static constexpr const char* name = "fp8e5m2";
    static constexpr float scale = 16384.0f;
    static float toFloat(__nv_fp8_e5m2 v) { return static_cast<float>(v); }
};

// Deterministic pseudo-random values: a hash of (input, index), two uniforms summed, in [-1.73, 1.73].
uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
float noise(uint64_t seed, uint64_t i) {
    const uint64_t h = splitmix(seed * 0x2545F4914F6CDD1DULL + i);
    const float a = static_cast<float>(h >> 40) * 0x1p-24f;
    const float b = static_cast<float>((h >> 16) & 0xFFFFFF) * 0x1p-24f;
    return (a + b - 1.0f) * 1.7320508f;
}

// Input k's element i, as stored. Regenerated for the check, so no host copy of the inputs is kept.
template <typename T>
T inputValue(uint64_t k, uint64_t i) {
    return ThorLowPrecision::castToStorage<T>(Element<T>::scale * noise(101 + k, i));
}

TensorPlacement gpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

struct Set {
    std::vector<Tensor> inputs;
    Tensor output;
    std::vector<const void*> addresses;  // the inputs' device addresses, as launchSum takes them
};

struct Result {
    std::string variant;
    double median = 0, p10 = 0, p90 = 0, tbps = 0;
    uint64_t mismatches = 0;
    std::string check = "-";
};

template <typename T>
void checkResult(const Set& set, uint64_t inputCount, uint64_t n, Stream& stream, Result& r) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), set.output.getDescriptor());
    host.copyFromAsync(set.output, stream);
    stream.synchronize();
    const T* got = reinterpret_cast<const T*>(host.getMemPtr());
    uint64_t mismatches = 0;
    int64_t first = -1;
#pragma omp parallel for schedule(static) reduction(+ : mismatches)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        float accum = Element<T>::toFloat(inputValue<T>(0, i));
        for (uint64_t k = 1; k < inputCount; ++k) accum += Element<T>::toFloat(inputValue<T>(k, i));
        const T want = ThorLowPrecision::castToStorage<T>(accum);
        if (std::memcmp(&want, &got[i], sizeof(T)) != 0) {
            ++mismatches;
#pragma omp critical
            if (first < 0 || i < first) first = i;
        }
    }
    if (first >= 0) {
        float accum = Element<T>::toFloat(inputValue<T>(0, first));
        for (uint64_t k = 1; k < inputCount; ++k) accum += Element<T>::toFloat(inputValue<T>(k, first));
        std::fprintf(stderr, "%s inputs %llu: first mismatch at element %lld: got %g, want %g\n", Element<T>::name,
                     static_cast<unsigned long long>(inputCount), static_cast<long long>(first),
                     Element<T>::toFloat(got[first]), Element<T>::toFloat(ThorLowPrecision::castToStorage<T>(accum)));
    }
    r.mismatches = mismatches;
    r.check = mismatches == 0 ? "ok" : "FAIL";
}

template <typename T>
void runCase(const Options& o, uint64_t rows, uint64_t hidden, uint64_t inputCount, Stream& stream, std::ostream* csv) {
    const DataType dtype = Element<T>::dtype;
    const uint64_t n = rows * hidden;
    const uint64_t tensorBytes = n * sizeof(T);
    const uint64_t setBytes = (inputCount + 1) * tensorBytes;
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / setBytes + 1, 1, static_cast<uint64_t>(o.maxSets)));
    const double movedBytes = static_cast<double>(setBytes);
    cudaStream_t s = stream.getStream();
    const std::vector<uint64_t> dims{rows, hidden};
    const TensorDescriptor descriptor(dtype, dims);

    // Set 0's inputs from the host, one at a time through one host buffer; the other sets are device copies.
    std::vector<Set> pool(sets);
    {
        Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), descriptor);
        T* values = reinterpret_cast<T*>(host.getMemPtr());
        for (uint64_t k = 0; k < inputCount; ++k) {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) values[i] = inputValue<T>(k, i);
            Tensor device(gpuPlacement(), descriptor);
            device.copyFromAsync(host, stream);
            stream.synchronize();
            pool[0].inputs.push_back(device);
        }
    }
    for (int i = 1; i < sets; ++i) {
        for (uint64_t k = 0; k < inputCount; ++k) {
            Tensor copy = pool[0].inputs[k].clone();
            copy.copyFromAsync(pool[0].inputs[k], stream);
            pool[i].inputs.push_back(copy);
        }
    }
    for (Set& set : pool) {
        set.output = Tensor(gpuPlacement(), descriptor);
        for (uint64_t k = 0; k < inputCount; ++k) set.addresses.push_back(set.inputs[k].getMemPtr());
    }
    stream.synchronize();

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Poison the output, run once on set 0 and check, then time.
    auto measure = [&](Result& r, bool computes, const auto& launch) {
        if (o.verify && computes) {
            CUDA_CHECK(cudaMemsetAsync(pool[0].output.getMemPtr(), 0xFF, tensorBytes, s));
            launch(pool[0]);
            CUDA_CHECK(cudaStreamSynchronize(s));
            checkResult<T>(pool[0], inputCount, n, stream, r);
        }
        std::vector<double> times;
        for (int sample = 0; sample < o.warmup + o.samples; ++sample) {
            CUDA_CHECK(cudaEventRecord(start, s));
            for (Set& set : pool) launch(set);
            CUDA_CHECK(cudaEventRecord(stop, s));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (sample >= o.warmup) times.push_back(static_cast<double>(ms) * 1000.0 / sets);
        }
        std::sort(times.begin(), times.end());
        r.median = times[times.size() / 2];
        r.p10 = times[times.size() / 10];
        r.p90 = times[times.size() * 9 / 10];
    };

    const auto wanted = [&](const char* v) { return std::find(o.variants.begin(), o.variants.end(), v) != o.variants.end(); };
    std::vector<Result> results;
    if (wanted("thor")) {
        Result r;
        r.variant = "thor";
        measure(r, true, [&](Set& set) {
            launchSum(dtype, set.output.getMemPtr(), set.addresses.data(), static_cast<uint32_t>(inputCount), n, stream);
        });
        r.tbps = movedBytes / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("copy")) {
        Result r;
        r.variant = "copy";
        measure(r, false, [&](Set& set) {
            CUDA_CHECK(cudaMemcpyAsync(set.output.getMemPtr(), set.inputs[0].getMemPtr(), tensorBytes, cudaMemcpyDeviceToDevice, s));
        });
        r.tbps = 2.0 * static_cast<double>(tensorBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::printf("%-7s rows %-6llu hidden %-6llu inputs %llu sets %-2d:", Element<T>::name, static_cast<unsigned long long>(rows),
                static_cast<unsigned long long>(hidden), static_cast<unsigned long long>(inputCount), sets);
    for (const Result& r : results) {
        std::printf("  %s %.2f us %.3f TB/s [%s]", r.variant.c_str(), r.median, r.tbps, r.check.c_str());
    }
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : results) {
            *csv << r.variant << ',' << Element<T>::name << ',' << rows << ',' << hidden << ',' << inputCount << ',' << sets
                 << ',' << r.median << ',' << r.p10 << ',' << r.p90 << ',' << r.tbps << ',' << r.mismatches << ',' << r.check
                 << '\n';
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
            csvFile << "variant,dtype,rows,hidden,inputs,sets,median_us,p10_us,p90_us,tbps,mismatches,check\n";
        }
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t hidden : o.hidden) {
                for (const uint64_t rows : o.rows) {
                    if (rows == 0 || hidden == 0) throw std::invalid_argument("--rows and --hidden take positive values");
                    if (rows * hidden > o.maxElements) continue;
                    for (const uint64_t inputCount : o.inputs) {
                        if (dtype == "bf16") {
                            runCase<__nv_bfloat16>(o, rows, hidden, inputCount, stream, csv);
                        } else if (dtype == "fp16") {
                            runCase<__half>(o, rows, hidden, inputCount, stream, csv);
                        } else if (dtype == "fp32") {
                            runCase<float>(o, rows, hidden, inputCount, stream, csv);
                        } else if (dtype == "fp8e4m3") {
                            runCase<__nv_fp8_e4m3>(o, rows, hidden, inputCount, stream, csv);
                        } else {
                            runCase<__nv_fp8_e5m2>(o, rows, hidden, inputCount, stream, csv);
                        }
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fanout sum benchmark failed: " << e.what() << '\n';
        return 1;
    }
}
