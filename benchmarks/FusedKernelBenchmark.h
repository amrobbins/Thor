#pragma once

// A JIT kernel fused with its neighbours, timed: what the benchmarks of the kernels that opt in to fusing share (the last
// tables of thor_upsampling_benchmark and thor_pooling_benchmark). The caller gives the sequence of kernels, named as the
// stitcher has them, and the bytes that one kernel of it needs; the row has the sequence's kernels one after another
// ("apart"), as one ("fused"), and a pointwise kernel that moves those bytes ("roof").
//
// Cold memory: each sample runs every way once a set, over enough sets of tensors that they span at least 1 GiB, 64 at most.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/KernelStitcher.h"
#include "Utilities/Expression/StitchedKernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace FusedKernelBenchmark {

using ThorImplementation::DataType;
using ThorImplementation::FusableKernel;
using ThorImplementation::StitchedKernels;
using ThorImplementation::Tensor;
using ThorImplementation::TensorDescriptor;
using ThorImplementation::TensorPlacement;
using ThorImplementation::KernelStitcher::Grouping;
using ThorImplementation::KernelStitcher::KernelSource;
using ThorImplementation::KernelStitcher::PortAccess;

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

// A pointwise kernel that makes `made` of the tensors `read`, all of one type and size; `value` is its text.
inline FusableKernel pointwise(const std::string& label, const std::string& value, const std::vector<std::string>& read, const std::string& made, DataType dtype, uint64_t elements) {
    FusableKernel kernel;
    kernel.source.label = label;
    kernel.source.value = value;
    for (const std::string& name : read) kernel.source.inputs.push_back({name, name, dtype, PortAccess::Elementwise, elements});
    kernel.source.outputs = {{made, made, dtype, PortAccess::Elementwise, elements}};
    return kernel;
}

struct Row {
    double needed = 0.0, roofUs = 0.0, apartUs = 0.0, fusedUs = 0.0;  // needed: bytes
    uint32_t aloneRegisters = 0, registers = 0;                       // of the kernel `subject` by itself; of the fused one
};

// subject: which of the sequence's kernels the row is about. dtype: the type the roof's bytes are moved in.
inline Row run(const std::vector<FusableKernel>& sequence, size_t subject, uint64_t needed_bytes, DataType dtype, int samples, Stream& stream) {
    Row row;
    row.needed = static_cast<double>(needed_bytes);
    const uint64_t moved = needed_bytes / static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype)) / 2;
    const std::vector<FusableKernel> moving = {pointwise("move", "{to} = {from} * 1.25f;", {"from"}, "to", dtype, moved)};
    const StitchedKernels roof(moving, {}, Grouping::Fused, /*at_limit=*/false, stream), apart(sequence, {}, Grouping::Separate, false, stream), fused(sequence, {}, Grouping::Fused, false, stream);
    if (fused.kernels().size() != 1) throw std::runtime_error("the kernels do not fuse");
    row.aloneRegisters = apart.kernels().at(subject).compiled.registers_per_thread;
    row.registers = fused.kernels().front().compiled.registers_per_thread;

    const uint64_t sets = std::clamp<uint64_t>((1ULL << 30) / needed_bytes + 1, 2, 64);
    struct Way {
        const StitchedKernels* kernels;
        double* us;
        std::vector<StitchedKernels::Bound> bound;
        std::vector<double> samples;
    };
    std::vector<Way> ways;
    ways.push_back({&roof, &row.roofUs, {}, {}});
    ways.push_back({&apart, &row.apartUs, {}, {}});
    ways.push_back({&fused, &row.fusedUs, {}, {}});
    for (uint64_t set = 0; set < sets; ++set) {
        std::unordered_map<std::string, Tensor> tensors;
        for (const StitchedKernels* const kernels : {&roof, &apart}) {  // between them every tensor of every way
            for (const auto& [name, need] : kernels->tensors()) {
                Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(need.dtype, {need.elements}));
                tensor.fill(0.25f, stream);
                tensors.emplace(name, std::move(tensor));
            }
        }
        for (Way& way : ways) way.bound.push_back(way.kernels->bind(tensors, stream.getGpuNum()));
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "create event");
    check(cudaEventCreate(&stop), "create event");
    for (int sample = 0; sample < samples + 2; ++sample) {
        for (Way& way : ways) {
            check(cudaEventRecord(start, stream.getStream()), "record start");
            for (const StitchedKernels::Bound& launch : way.bound) launch.run(stream);
            check(cudaEventRecord(stop, stream.getStream()), "record stop");
            check(cudaEventSynchronize(stop), "sync stop");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            if (sample >= 2) way.samples.push_back(1000.0 * ms / static_cast<double>(sets));
        }
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);
    for (Way& way : ways) {
        std::sort(way.samples.begin(), way.samples.end());
        *way.us = way.samples[way.samples.size() / 2];
    }
    stream.synchronize();
    return row;
}

inline void printHeader(std::FILE* csv) {
    if (csv != nullptr) std::fprintf(csv, "case,dtype,batch,kernels,needed_bytes,roof_us,apart_us,fused_us,registers_alone,registers\n");
    std::printf("\nFused with their neighbours, TB/s of the bytes one kernel needs:\n%-5s %-52s %-34s %8s | %6s %6s %6s | %11s %7s | %5s %5s\n", "", "case", "kernels", "MB", "roof", "apart", "fused",
                "apart/fused", "of roof", "alone", "regs");
}

inline void print(const Row& r, const std::string& dtype, const std::string& name, uint64_t batch, const std::string& kernels, std::FILE* csv) {
    const auto tbs = [&](double us) { return r.needed / us / 1e6; };
    std::printf("%-5s %-52s %-34s %8.1f | %6.2f %6.2f %6.2f | %11.2f %7.2f | %5u %5u\n", dtype.c_str(), name.c_str(), kernels.c_str(), r.needed / 1e6, tbs(r.roofUs), tbs(r.apartUs), tbs(r.fusedUs),
                r.apartUs / r.fusedUs, r.roofUs / r.fusedUs, r.aloneRegisters, r.registers);
    std::fflush(stdout);
    if (csv == nullptr) return;
    std::fprintf(csv, "\"%s\",%s,%llu,%s,%.0f,%.3f,%.3f,%.3f,%u,%u\n", name.c_str(), dtype.c_str(), static_cast<unsigned long long>(batch), kernels.c_str(), r.needed, r.roofUs, r.apartUs, r.fusedUs,
                 r.aloneRegisters, r.registers);
    std::fflush(csv);
}

}  // namespace FusedKernelBenchmark
