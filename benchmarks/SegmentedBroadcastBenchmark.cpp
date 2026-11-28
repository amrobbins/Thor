// Segmented broadcast (launchSegmentedBroadcast: the SEGMENTED_BROADCAST stage, the backward of segmented sum and
// mean) against a device memset of the same output.
//
// Reported per variant: the median us per launch and TB/s of the bytes the operation has to move: write rows x hidden
// elements and read segments x hidden, x element size. The memset's TB/s counts its write of the output only: a
// broadcast is a write-bound operation, so that is its ceiling.
//
// Segments are of equal length (rows / segments, the remainder on the last one) with --layout even, or every fourth
// one empty and the rest of varied lengths with --layout mixed. A sample is `sets` launches back to back between two
// events, each on its own output (so a set's output is not left in L2 by the launch before when the sets together are
// larger than L2); the reported time is the sample over the sets, the median of the samples. The output is checked
// once per case, bit for bit, against the host broadcast (normalized: divided in FP32, FP8 through half, rounded once).
//
// Options: --rows a,b (default 2048,8192,32768), --hidden a,b (default 1,64,1024,4096), --segments a,b (default
// 1,8,64,512), --dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2 (default bf16,fp32,fp8e4m3), --normalize 0,1 (default 0,1),
// --layout even|mixed, --offsets64, --variants thor,memset, --samples n, --warmup n, --pool-bytes n (default 1 GiB),
// --max-sets n, --no-verify, --csv path.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/LowPrecisionFloat.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/SegmentedBroadcastKernel.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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
#include <type_traits>
#include <vector>

using namespace ThorImplementation;

namespace {

struct Options {
    std::vector<uint64_t> rows{2048, 8192, 32768};
    std::vector<uint64_t> hidden{1, 64, 1024, 4096};
    std::vector<uint64_t> segments{1, 8, 64, 512};
    std::vector<std::string> dtypes{"bf16", "fp32", "fp8e4m3"};
    std::vector<uint64_t> normalize{0, 1};
    std::string layout = "even";
    bool offsets64 = false;
    std::vector<std::string> variants{"thor", "memset"};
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
        } else if (arg == "--segments") {
            o.segments = numbers();
        } else if (arg == "--dtypes") {
            o.dtypes = split(value());
            for (const std::string& d : o.dtypes) {
                if (d != "bf16" && d != "fp16" && d != "fp32" && d != "fp8e4m3" && d != "fp8e5m2") {
                    throw std::invalid_argument("--dtypes takes bf16, fp16, fp32, fp8e4m3, fp8e5m2");
                }
            }
        } else if (arg == "--normalize") {
            o.normalize = numbers();
        } else if (arg == "--layout") {
            o.layout = value();
            if (o.layout != "even" && o.layout != "mixed") throw std::invalid_argument("--layout takes even or mixed");
        } else if (arg == "--offsets64") {
            o.offsets64 = true;
        } else if (arg == "--variants") {
            o.variants = split(value());
            for (const std::string& v : o.variants) {
                if (v != "thor" && v != "memset") throw std::invalid_argument("--variants takes thor, memset");
            }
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
                "usage: thor_segmented_broadcast_benchmark [--rows a,b] [--hidden a,b] [--segments a,b] "
                "[--dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2] [--normalize 0,1] [--layout even|mixed] [--offsets64] "
                "[--variants thor,memset] [--samples n] [--warmup n] [--pool-bytes n] [--max-sets n] [--no-verify] [--csv path]");
        }
    }
    if (o.samples < 1 || o.warmup < 0 || o.maxSets < 1) throw std::invalid_argument("bad --samples, --warmup or --max-sets");
    return o;
}

template <typename T>
struct Element;
template <>
struct Element<float> {
    static constexpr DataType dtype = DataType::FP32;
    static constexpr const char* name = "fp32";
    static float toFloat(float v) { return v; }
    static float normalized(float v, float length) { return v / length; }
};
template <>
struct Element<__half> {
    static constexpr DataType dtype = DataType::FP16;
    static constexpr const char* name = "fp16";
    static float toFloat(__half v) { return __half2float(v); }
    static __half normalized(__half v, float length) { return __float2half_rn(__half2float(v) / length); }
};
template <>
struct Element<__nv_bfloat16> {
    static constexpr DataType dtype = DataType::BF16;
    static constexpr const char* name = "bf16";
    static float toFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
    static __nv_bfloat16 normalized(__nv_bfloat16 v, float length) { return __float2bfloat16(__bfloat162float(v) / length); }
};
template <>
struct Element<__nv_fp8_e4m3> {
    static constexpr DataType dtype = DataType::FP8_E4M3;
    static constexpr const char* name = "fp8e4m3";
    static float toFloat(__nv_fp8_e4m3 v) { return __half2float(__half(v)); }
    static __nv_fp8_e4m3 normalized(__nv_fp8_e4m3 v, float length) {
        return ThorLowPrecision::toFp8E4M3Satfinite(__half2float(__half(v)) / length);
    }
};
template <>
struct Element<__nv_fp8_e5m2> {
    static constexpr DataType dtype = DataType::FP8_E5M2;
    static constexpr const char* name = "fp8e5m2";
    static float toFloat(__nv_fp8_e5m2 v) { return __half2float(__half(v)); }
    static __nv_fp8_e5m2 normalized(__nv_fp8_e5m2 v, float length) {
        return ThorLowPrecision::toFp8E5M2Satfinite(__half2float(__half(v)) / length);
    }
};

uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
float noise(uint64_t i) { return static_cast<float>(splitmix(i) >> 40) * 0x1p-21f - 4.0f; }  // [-4, 4)

std::vector<uint64_t> makeOffsets(const Options& o, uint64_t rows, uint64_t segments) {
    std::vector<uint64_t> offsets(segments + 1, 0);
    if (o.layout == "even") {
        for (uint64_t s = 0; s < segments; ++s) offsets[s + 1] = offsets[s] + rows / segments;
    } else {
        // Every fourth segment empty; the others weighted 1 to 8, scaled to the rows.
        std::vector<uint64_t> weight(segments);
        uint64_t total = 0;
        for (uint64_t s = 0; s < segments; ++s) total += weight[s] = (s % 4 == 3 && segments > 1) ? 0 : 1 + splitmix(s) % 8;
        for (uint64_t s = 0; s < segments; ++s) offsets[s + 1] = offsets[s] + rows * weight[s] / total;
    }
    offsets[segments] = rows;
    return offsets;
}

TensorPlacement gpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

struct Result {
    std::string variant;
    double median = 0, p10 = 0, p90 = 0, tbps = 0;
    uint64_t mismatches = 0;
    std::string check = "-";
};

template <typename T>
void checkResult(const std::vector<T>& values, const std::vector<uint64_t>& offsets, uint64_t hidden, bool normalize,
                 const Tensor& output, Stream& stream, Result& r) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), output.getDescriptor());
    host.copyFromAsync(output, stream);
    stream.synchronize();
    const T* got = reinterpret_cast<const T*>(host.getMemPtr());
    uint64_t mismatches = 0;
    int64_t first = -1;
    for (uint64_t s = 0; s + 1 < offsets.size(); ++s) {
        const float length = static_cast<float>(offsets[s + 1] - offsets[s]);
        for (uint64_t row = offsets[s]; row < offsets[s + 1]; ++row) {
            for (uint64_t j = 0; j < hidden; ++j) {
                const T in = values[s * hidden + j];
                const T want = normalize ? Element<T>::normalized(in, length) : in;
                if (std::memcmp(&want, &got[row * hidden + j], sizeof(T)) != 0) {
                    if (first < 0) first = static_cast<int64_t>(row * hidden + j);
                    ++mismatches;
                }
            }
        }
    }
    if (first >= 0) std::fprintf(stderr, "%s: first mismatch at element %lld\n", Element<T>::name, static_cast<long long>(first));
    r.mismatches = mismatches;
    r.check = mismatches == 0 ? "ok" : "FAIL";
}

template <typename T>
void runCase(const Options& o, uint64_t rows, uint64_t hidden, uint64_t segments, bool normalize, Stream& stream, std::ostream* csv) {
    const DataType dtype = Element<T>::dtype;
    const uint64_t outputBytes = rows * hidden * sizeof(T);
    const uint64_t inputBytes = segments * hidden * sizeof(T);
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / outputBytes + 1, 1, static_cast<uint64_t>(o.maxSets)));
    cudaStream_t s = stream.getStream();

    std::vector<T> values(segments * hidden);
    for (uint64_t i = 0; i < values.size(); ++i) {
        if constexpr (std::is_same_v<T, float>) {
            values[i] = noise(i);
        } else if constexpr (std::is_same_v<T, __half>) {
            values[i] = __float2half_rn(noise(i));
        } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            values[i] = __float2bfloat16(noise(i));
        } else if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
            values[i] = ThorLowPrecision::toFp8E4M3Satfinite(noise(i));
        } else {
            values[i] = ThorLowPrecision::toFp8E5M2Satfinite(noise(i));
        }
    }
    const std::vector<uint64_t> offsets = makeOffsets(o, rows, segments);

    Tensor valuesDevice(gpuPlacement(), TensorDescriptor(dtype, {segments, hidden}));
    Tensor offsetsDevice(gpuPlacement(), TensorDescriptor(o.offsets64 ? DataType::UINT64 : DataType::UINT32, {segments + 1}));
    {
        Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), valuesDevice.getDescriptor());
        std::memcpy(host.getMemPtr(), values.data(), inputBytes);
        valuesDevice.copyFromAsync(host, stream);
        Tensor hostOffsets(TensorPlacement(TensorPlacement::MemDevices::CPU), offsetsDevice.getDescriptor());
        if (o.offsets64) {
            std::memcpy(hostOffsets.getMemPtr(), offsets.data(), offsets.size() * sizeof(uint64_t));
        } else {
            uint32_t* p = static_cast<uint32_t*>(hostOffsets.getMemPtr());
            for (uint64_t i = 0; i < offsets.size(); ++i) p[i] = static_cast<uint32_t>(offsets[i]);
        }
        offsetsDevice.copyFromAsync(hostOffsets, stream);
        stream.synchronize();
    }
    std::vector<Tensor> outputs;
    for (int i = 0; i < sets; ++i) outputs.emplace_back(gpuPlacement(), TensorDescriptor(dtype, {rows, hidden}));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    auto measure = [&](Result& r, bool computes, const auto& launch) {
        if (o.verify && computes) {
            CUDA_CHECK(cudaMemsetAsync(outputs[0].getMemPtr(), 0xFF, outputBytes, s));
            launch(outputs[0]);
            CUDA_CHECK(cudaStreamSynchronize(s));
            checkResult<T>(values, offsets, hidden, normalize, outputs[0], stream, r);
        }
        std::vector<double> times;
        for (int sample = 0; sample < o.warmup + o.samples; ++sample) {
            CUDA_CHECK(cudaEventRecord(start, s));
            for (Tensor& out : outputs) launch(out);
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
        measure(r, true, [&](Tensor& out) { launchSegmentedBroadcast(valuesDevice, offsetsDevice, out, normalize, stream); });
        r.tbps = static_cast<double>(outputBytes + inputBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("memset")) {
        Result r;
        r.variant = "memset";
        measure(r, false, [&](Tensor& out) { CUDA_CHECK(cudaMemsetAsync(out.getMemPtr(), 0, outputBytes, s)); });
        r.tbps = static_cast<double>(outputBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::printf("%-7s rows %-6llu hidden %-5llu segments %-4llu %s sets %-2d:", Element<T>::name, static_cast<unsigned long long>(rows),
                static_cast<unsigned long long>(hidden), static_cast<unsigned long long>(segments), normalize ? "norm" : "copy", sets);
    for (const Result& r : results) std::printf("  %s %.2f us %.3f TB/s [%s]", r.variant.c_str(), r.median, r.tbps, r.check.c_str());
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : results) {
            *csv << r.variant << ',' << Element<T>::name << ',' << rows << ',' << hidden << ',' << segments << ',' << (normalize ? 1 : 0)
                 << ',' << o.layout << ',' << sets << ',' << r.median << ',' << r.p10 << ',' << r.p90 << ',' << r.tbps << ','
                 << r.mismatches << ',' << r.check << '\n';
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
            csvFile << "variant,dtype,rows,hidden,segments,normalize,layout,sets,median_us,p10_us,p90_us,tbps,mismatches,check\n";
        }
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t hidden : o.hidden) {
                for (const uint64_t rows : o.rows) {
                    for (const uint64_t segments : o.segments) {
                        if (rows == 0 || hidden == 0 || segments == 0) throw std::invalid_argument("sizes must be positive");
                        if (segments > rows) continue;
                        for (const uint64_t normalize : o.normalize) {
                            const bool n = normalize != 0;
                            if (dtype == "bf16") {
                                runCase<__nv_bfloat16>(o, rows, hidden, segments, n, stream, csv);
                            } else if (dtype == "fp16") {
                                runCase<__half>(o, rows, hidden, segments, n, stream, csv);
                            } else if (dtype == "fp32") {
                                runCase<float>(o, rows, hidden, segments, n, stream, csv);
                            } else if (dtype == "fp8e4m3") {
                                runCase<__nv_fp8_e4m3>(o, rows, hidden, segments, n, stream, csv);
                            } else {
                                runCase<__nv_fp8_e5m2>(o, rows, hidden, segments, n, stream, csv);
                            }
                        }
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "segmented broadcast benchmark failed: " << e.what() << '\n';
        return 1;
    }
}
