// Ragged sequence-axis slice (launchRaggedSequenceSliceValues and launchRaggedSequenceSliceBackward: the
// RaggedSequenceSlice layer) against a device copy.
//
// Every one of `batch` rows is a sequence of `seqlen` values of `hidden` elements; the window is [start, start + length)
// of each row (--windows start:length, default the first half, 0:seqlen/2, and the last value, seqlen-1:1; a start of
// -1 means seqlen - 1). Reported per variant: the median us per launch and TB/s of the bytes it has to move. Forward:
// read and write the window (2 x window bytes). Backward: write the whole input gradient and read the window's output
// gradient (input bytes + window bytes). The copy is a device copy of the window's bytes, its TB/s on its read and its
// write.
//
// A sample is `sets` launches back to back between two events, each set on its own tensors (so a set's data are not
// left in L2 by the launch before when the sets together are larger than L2); the reported time is the sample over the
// sets, the median of the samples. Forward and backward are checked once per case, byte for byte, against the host.
//
// Options: --batch a,b (default 8,64,512), --seqlen a,b (default 256,2048), --hidden a,b (default 64,1024,4096),
// --windows s:l,... , --dtypes bf16,fp16,fp32,fp8e4m3 (default bf16,fp32,fp8e4m3), --offsets64, --variants
// forward,backward,copy, --samples n, --warmup n, --pool-bytes n (default 1 GiB), --max-sets n, --max-bytes n (cases
// whose input is larger are skipped, default 1 GiB), --no-verify, --csv path.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Ragged/RaggedSequenceSlice.h"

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
    std::vector<uint64_t> seqlen{256, 2048};
    std::vector<uint64_t> hidden{64, 1024, 4096};
    std::vector<std::pair<int64_t, uint64_t>> windows;  // empty: first half and last value
    std::vector<std::string> dtypes{"bf16", "fp32", "fp8e4m3"};
    bool offsets64 = false;
    std::vector<std::string> variants{"forward", "backward", "copy"};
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
        } else if (arg == "--seqlen") {
            o.seqlen = numbers();
        } else if (arg == "--hidden") {
            o.hidden = numbers();
        } else if (arg == "--windows") {
            for (const std::string& w : split(value())) {
                const size_t colon = w.find(':');
                if (colon == std::string::npos) throw std::invalid_argument("--windows takes start:length,...");
                o.windows.emplace_back(std::stoll(w.substr(0, colon)), std::stoull(w.substr(colon + 1)));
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
                if (v != "forward" && v != "backward" && v != "copy") throw std::invalid_argument("--variants takes forward, backward, copy");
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
                "usage: thor_ragged_sequence_slice_benchmark [--batch a,b] [--seqlen a,b] [--hidden a,b] [--windows s:l,...] "
                "[--dtypes bf16,fp16,fp32,fp8e4m3] [--offsets64] [--variants forward,backward,copy] [--samples n] [--warmup n] "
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
    Tensor input, output, upstream, gradient;
};

struct Result {
    std::string variant;
    double median = 0, p10 = 0, p90 = 0, tbps = 0;
    std::string check = "-";
};

void runCase(const Options& o, const std::string& dtypeName, uint64_t batch, uint64_t seqlen, uint64_t hidden, uint64_t start, uint64_t length,
             Stream& stream, std::ostream* csv) {
    const DataType dtype = dtypeOf(dtypeName);
    const uint64_t rowBytes = hidden * TensorDescriptor::getElementSizeInBytes(dtype);
    const uint64_t skipped = std::min(start, seqlen);
    const uint64_t window = std::min(seqlen - skipped, length);
    const uint64_t inputValues = batch * seqlen;
    const uint64_t outputValues = std::max<uint64_t>(1, batch * window);
    const uint64_t inputBytes = inputValues * rowBytes;
    const uint64_t windowBytes = batch * window * rowBytes;
    const uint64_t setBytes = 2 * inputBytes + 2 * outputValues * rowBytes;
    const int sets = static_cast<int>(std::clamp<uint64_t>(o.poolBytes / setBytes + 1, 1, static_cast<uint64_t>(o.maxSets)));
    cudaStream_t s = stream.getStream();

    const DataType offsetType = o.offsets64 ? DataType::UINT64 : DataType::UINT32;
    std::vector<uint8_t> inputOffsetBytes, outputOffsetBytes;
    for (uint64_t b = 0; b <= batch; ++b) {
        const uint64_t in = b * seqlen, out = b * window;
        if (o.offsets64) {
            inputOffsetBytes.insert(inputOffsetBytes.end(), reinterpret_cast<const uint8_t*>(&in), reinterpret_cast<const uint8_t*>(&in) + 8);
            outputOffsetBytes.insert(outputOffsetBytes.end(), reinterpret_cast<const uint8_t*>(&out), reinterpret_cast<const uint8_t*>(&out) + 8);
        } else {
            const uint32_t in32 = static_cast<uint32_t>(in), out32 = static_cast<uint32_t>(out);
            inputOffsetBytes.insert(inputOffsetBytes.end(), reinterpret_cast<const uint8_t*>(&in32), reinterpret_cast<const uint8_t*>(&in32) + 4);
            outputOffsetBytes.insert(outputOffsetBytes.end(), reinterpret_cast<const uint8_t*>(&out32), reinterpret_cast<const uint8_t*>(&out32) + 4);
        }
    }
    Tensor inputOffsets = upload(TensorDescriptor(offsetType, {batch + 1}), inputOffsetBytes.data(), stream);
    Tensor outputOffsets = upload(TensorDescriptor(offsetType, {batch + 1}), outputOffsetBytes.data(), stream);

    const TensorDescriptor inputDescriptor(dtype, {inputValues, hidden});
    const TensorDescriptor outputDescriptor(dtype, {outputValues, hidden});
    std::vector<uint8_t> input(inputBytes), upstream(outputValues * rowBytes);
    for (uint64_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint8_t>(mix(i));
    for (uint64_t i = 0; i < upstream.size(); ++i) upstream[i] = static_cast<uint8_t>(mix(i ^ 0xABCDEFULL));
    std::vector<Set> pool(sets);
    pool[0].input = upload(inputDescriptor, input.data(), stream);
    pool[0].upstream = upload(outputDescriptor, upstream.data(), stream);
    for (int i = 0; i < sets; ++i) {
        if (i > 0) {
            pool[i].input = pool[0].input.clone();
            pool[i].input.copyFromAsync(pool[0].input, stream);
            pool[i].upstream = pool[0].upstream.clone();
            pool[i].upstream.copyFromAsync(pool[0].upstream, stream);
        }
        pool[i].output = Tensor(gpuPlacement(), outputDescriptor);
        pool[i].gradient = Tensor(gpuPlacement(), inputDescriptor);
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
    const auto forward = [&](Set& set) {
        launchRaggedSequenceSliceValues(set.input, inputOffsets, outputOffsets, set.output, start, length, batch, stream);
    };
    const auto backward = [&](Set& set) {
        launchRaggedSequenceSliceBackward(inputOffsets, outputOffsets, set.upstream, set.gradient, start, length, batch, stream);
    };

    const auto wanted = [&](const char* v) { return std::find(o.variants.begin(), o.variants.end(), v) != o.variants.end(); };
    std::vector<Result> results;
    if (wanted("forward")) {
        Result r;
        r.variant = "forward";
        if (o.verify) {
            CUDA_CHECK(cudaMemsetAsync(pool[0].output.getMemPtr(), 0xA5, pool[0].output.getArraySizeInBytes(), s));
            forward(pool[0]);
            const std::vector<uint8_t> got = download(pool[0].output, stream);
            bool ok = true;
            for (uint64_t b = 0; b < batch && ok; ++b) {
                ok = std::memcmp(got.data() + b * window * rowBytes, input.data() + (b * seqlen + skipped) * rowBytes, window * rowBytes) == 0;
            }
            for (uint64_t i = windowBytes; i < got.size() && ok; ++i) ok = got[i] == 0xA5;
            r.check = ok ? "ok" : "FAIL";
        }
        measure(r, forward);
        r.tbps = 2.0 * static_cast<double>(windowBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("backward")) {
        Result r;
        r.variant = "backward";
        if (o.verify) {
            CUDA_CHECK(cudaMemsetAsync(pool[0].gradient.getMemPtr(), 0xA5, pool[0].gradient.getArraySizeInBytes(), s));
            backward(pool[0]);
            const std::vector<uint8_t> got = download(pool[0].gradient, stream);
            // Each row: zeros before the window, the window's output gradient, zeros after.
            const std::vector<uint8_t> zeros(seqlen * rowBytes, 0);
            bool ok = true;
            for (uint64_t b = 0; b < batch && ok; ++b) {
                const uint8_t* row = got.data() + b * seqlen * rowBytes;
                const uint64_t afterWindow = (skipped + window) * rowBytes;
                ok = std::memcmp(row, zeros.data(), skipped * rowBytes) == 0 &&
                     std::memcmp(row + skipped * rowBytes, upstream.data() + b * window * rowBytes, window * rowBytes) == 0 &&
                     std::memcmp(row + afterWindow, zeros.data(), seqlen * rowBytes - afterWindow) == 0;
            }
            r.check = ok ? "ok" : "FAIL";
        }
        measure(r, backward);
        r.tbps = static_cast<double>(inputBytes + windowBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    if (wanted("copy") && windowBytes > 0) {
        Result r;
        r.variant = "copy";
        measure(r, [&](Set& set) {
            CUDA_CHECK(cudaMemcpyAsync(set.output.getMemPtr(), set.input.getMemPtr(), windowBytes, cudaMemcpyDeviceToDevice, s));
        });
        r.tbps = 2.0 * static_cast<double>(windowBytes) / (r.median * 1e6);
        results.push_back(r);
    }
    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));

    std::printf("%-7s batch %-4llu seqlen %-5llu hidden %-5llu window %llu:%-5llu sets %-2d:", dtypeName.c_str(), static_cast<unsigned long long>(batch),
                static_cast<unsigned long long>(seqlen), static_cast<unsigned long long>(hidden), static_cast<unsigned long long>(start),
                static_cast<unsigned long long>(length), sets);
    for (const Result& r : results) std::printf("  %s %.2f us %.3f TB/s [%s]", r.variant.c_str(), r.median, r.tbps, r.check.c_str());
    std::printf("\n");
    std::fflush(stdout);
    if (csv != nullptr) {
        for (const Result& r : results) {
            *csv << r.variant << ',' << dtypeName << ',' << batch << ',' << seqlen << ',' << hidden << ',' << start << ',' << length << ','
                 << sets << ',' << r.median << ',' << r.p10 << ',' << r.p90 << ',' << r.tbps << ',' << r.check << '\n';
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
            csvFile << "variant,dtype,batch,seqlen,hidden,start,length,sets,median_us,p10_us,p90_us,tbps,check\n";
        }
        std::ostream* csv = o.csv.empty() ? nullptr : &csvFile;
        for (const std::string& dtype : o.dtypes) {
            for (const uint64_t hidden : o.hidden) {
                for (const uint64_t seqlen : o.seqlen) {
                    for (const uint64_t batch : o.batch) {
                        if (batch == 0 || seqlen == 0 || hidden == 0) throw std::invalid_argument("sizes must be positive");
                        if (batch * seqlen * hidden * TensorDescriptor::getElementSizeInBytes(dtypeOf(dtype)) > o.maxBytes) continue;
                        std::vector<std::pair<int64_t, uint64_t>> windows = o.windows;
                        if (windows.empty()) windows = {{0, std::max<uint64_t>(1, seqlen / 2)}, {-1, 1}};
                        for (const auto& [rawStart, length] : windows) {
                            const uint64_t start = rawStart < 0 ? seqlen - 1 : static_cast<uint64_t>(rawStart);
                            runCase(o, dtype, batch, seqlen, hidden, start, length, stream, csv);
                        }
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ragged sequence slice benchmark failed: " << e.what() << '\n';
        return 1;
    }
}
