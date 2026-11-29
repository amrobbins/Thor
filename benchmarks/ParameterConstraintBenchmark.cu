// The scalar-bound parameter constraint (launchClampParameter, ParameterConstraint::apply), clamping to non-negative,
// against a device copy.
//
// Each element is negative with a probability set by --changed: none (0), sparse (1%), half (50%) or all (100%), with
// magnitudes in (0.01, 1]. The clamp reads the tensor and writes back only the 16-byte packets with a negative element,
// so its TB/s counts the tensor's bytes plus 16 bytes for every such packet. The copy reads and writes the whole tensor
// (2 x its bytes).
//
// A sample is `sets` calls back to back between two events, each set on its own tensor (so a set's data are not left
// in L2 by the call before when the sets together are larger than L2). Before every sample each set is restored from a
// pristine copy, outside the timed window, so every call sees the data unclamped. The reported time is the sample over
// the sets, the median of the samples. The clamp is checked once per case against the host rule.
//
// Options: --elements a,b (default 4096,1048576,16777216,134217728), --dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2 (default
// all five), --changed none,sparse,half,all (default all four), --variants clamp,copy, --samples n, --warmup n,
// --pool-bytes n (default 1 GiB), --max-sets n, --no-verify, --csv path.

#include "DeepLearning/Implementation/Parameter/ParameterConstraint.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"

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
#include <vector>

using namespace ThorImplementation;

namespace {

struct Options {
    std::vector<uint64_t> elements{4096, 1ULL << 20, 1ULL << 24, 1ULL << 27};
    std::vector<std::string> dtypes{"bf16", "fp16", "fp32", "fp8e4m3", "fp8e5m2"};
    std::vector<std::string> changed{"none", "sparse", "half", "all"};
    std::vector<std::string> variants{"clamp", "copy"};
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
        } else if (arg == "--changed") {
            o.changed = split(value());
            requireAll(o.changed, {"none", "sparse", "half", "all"}, arg);
        } else if (arg == "--variants") {
            o.variants = split(value());
            requireAll(o.variants, {"clamp", "copy"}, arg);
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
                "usage: thor_parameter_constraint_benchmark [--elements a,b] [--dtypes bf16,fp16,fp32,fp8e4m3,fp8e5m2] "
                "[--changed none,sparse,half,all] [--variants clamp,copy] [--samples n] [--warmup n] [--pool-bytes n] "
                "[--max-sets n] [--no-verify] [--csv path]");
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

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

TensorPlacement gpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }
TensorPlacement cpuPlacement() { return TensorPlacement(TensorPlacement::MemDevices::CPU); }

struct Result {
    std::string variant;
    double median = 0, p10 = 0, p90 = 0, tbps = 0;
    std::string check = "-";
};

void runCase(const Options& o, const std::string& dtypeName, uint64_t elements, const std::string& changed, Stream& stream, std::ostream* csv) {
    const DataType dtype = dtypeOf(dtypeName);
    const uint64_t elementBytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
    const uint64_t bytes = elements * elementBytes;
    const uint64_t negativePerMillion = changed == "none" ? 0 : changed == "sparse" ? 10000 : changed == "half" ? 500000 : 1000000;

    // A pattern of 2^16 elements, tiled.
    constexpr uint64_t kPattern = 1ULL << 16;
    std::vector<uint8_t> pattern(kPattern * elementBytes);
    for (uint64_t i = 0; i < kPattern; ++i) {
        const uint64_t h = mix(i * 0x51ED27ULL + elementBytes);
        const double magnitude = 0.01 + 0.99 * static_cast<double>(h >> 40) / static_cast<double>(1ULL << 24);
        const bool negative = (h % 1000000) < negativePerMillion;
        const uint64_t bits = Tensor::storageBitsOf(dtype, negative ? -magnitude : magnitude);
        std::memcpy(pattern.data() + i * elementBytes, &bits, elementBytes);
    }
    std::vector<uint8_t> data(bytes);
    for (uint64_t off = 0; off < bytes; off += pattern.size()) std::memcpy(data.data() + off, pattern.data(), std::min<uint64_t>(pattern.size(), bytes - off));
    const uint64_t zeroBits = Tensor::storageBitsOf(dtype, 0.0);
    std::vector<uint8_t> expected = data;
    uint64_t changedPackets = 0;
    for (uint64_t p = 0; p * 16 < bytes; ++p) {
        bool any = false;
        for (uint64_t b = p * 16; b < std::min<uint64_t>(bytes, p * 16 + 16); b += elementBytes) {
            uint64_t bits = 0;
            std::memcpy(&bits, data.data() + b, elementBytes);
            if ((bits >> (8 * elementBytes - 1)) & 1) {  // negative (no -0 or NaN in the data)
                std::memcpy(expected.data() + b, &zeroBits, elementBytes);
                any = true;
            }
        }
        changedPackets += any ? 1 : 0;
    }

    const TensorDescriptor descriptor(dtype, {elements});
    Tensor host(cpuPlacement(), descriptor);
    std::memcpy(host.getMemPtr(), data.data(), bytes);
    Tensor pristine(gpuPlacement(), descriptor);
    pristine.copyFromAsync(host, stream);
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / bytes + 1, 2, static_cast<uint64_t>(o.maxSets)));
    std::vector<Tensor> pool(sets);
    for (Tensor& t : pool) t = Tensor(gpuPlacement(), descriptor);
    stream.synchronize();
    cudaStream_t s = stream.getStream();
    const auto restore = [&]() {
        for (Tensor& t : pool) CUDA_CHECK(cudaMemcpyAsync(t.getMemPtr(), pristine.getMemPtr(), bytes, cudaMemcpyDeviceToDevice, s));
    };

    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));
    auto measure = [&](Result& r, bool restoreFirst, const auto& launch) {
        std::vector<double> times;
        for (int sample = 0; sample < o.warmup + o.samples; ++sample) {
            if (restoreFirst) restore();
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
    auto check = [&](Result& r, const auto& launch) {
        if (!o.verify) return;
        restore();
        launch(0);
        Tensor back(cpuPlacement(), descriptor);
        back.copyFromAsync(pool[0], stream);
        stream.synchronize();
        r.check = std::memcmp(back.getMemPtr(), expected.data(), bytes) == 0 ? "ok" : "FAIL";
    };
    const auto clamp = [&](int i) { launchClampParameter(pool[i].getMemPtr(), dtype, elements, true, 0.0, false, 0.0, 0, stream); };

    const auto wanted = [&](const char* v) { return std::find(o.variants.begin(), o.variants.end(), v) != o.variants.end(); };
    std::vector<Result> results;
    if (wanted("clamp")) {
        Result r;
        r.variant = "clamp";
        check(r, clamp);
        measure(r, true, clamp);
        r.tbps = static_cast<double>(bytes + 16 * changedPackets) / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("copy")) {
        Result r;
        r.variant = "copy";
        measure(r, false, [&](int i) {
            CUDA_CHECK(cudaMemcpyAsync(pool[(i + 1) % sets].getMemPtr(), pool[i].getMemPtr(), bytes, cudaMemcpyDeviceToDevice, s));
        });
        r.tbps = 2.0 * static_cast<double>(bytes) / (r.median * 1e6);
        results.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));

    const double packetFraction = static_cast<double>(changedPackets) / static_cast<double>((bytes + 15) / 16);
    std::printf("%-7s elements %-10llu changed %-6s (%5.1f%% of packets) sets %-2d:", dtypeName.c_str(), static_cast<unsigned long long>(elements),
                changed.c_str(), 100.0 * packetFraction, sets);
    for (const Result& r : results) std::printf("  %s %.2f us %.3f TB/s [%s]", r.variant.c_str(), r.median, r.tbps, r.check.c_str());
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : results) {
            *csv << r.variant << ',' << dtypeName << ',' << elements << ',' << changed << ',' << packetFraction << ',' << sets << ',' << r.median << ','
                 << r.p10 << ',' << r.p90 << ',' << r.tbps << ',' << r.check << '\n';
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
            csvFile << "variant,dtype,elements,changed,changed_packet_fraction,sets,median_us,p10_us,p90_us,tbps,check\n";
        }
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t elements : o.elements) {
                if (elements == 0) throw std::invalid_argument("--elements must be positive");
                for (const std::string& changed : o.changed) runCase(o, dtype, elements, changed, stream, csv);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "parameter constraint benchmark failed: " << e.what() << '\n';
        return 1;
    }
}
