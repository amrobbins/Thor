// thor_norm_sweep_benchmark: Thor's norm kernels over a wide sweep of shapes and types, to find their weak points.
// Measures only.
//
// Families (rows [rows, width], channels last for the batch norms):
//   ln     LayerNorm                      NormForwardKernel, planPackedLayerNormBackward (the LayerNorm stages' kernels)
//   rms    RMSNorm                        NormForwardKernel (centered false), planPackedNormBackward
//   adaln  AdaptiveLayerNorm              a scale and bias row a sample: NormForwardKernel, planPackedNormBackward(samples)
//   bn     BatchNorm                      planBatchNormKernels: training forward, inference forward, backward
//   in     InstanceNorm                   planInstanceNormKernels: forward (training and inference alike), backward
//   gn     GroupNorm                      planGroupNormKernels (32 groups and one): forward, backward
// Each at tensor sizes of about --sizes MB (default 4, 32 and 256: launch-bound, in the 96 MB L2, from DRAM). A 32
// MB backward is three tensors, all 96 MB: at the edge. A pass with anything beside them (many samples' own rows,
// InstanceNorm's coefficients) is past it, and the same kernel on the same shape reads up to 20% apart there. 16 MB
// is inside the cache for every pass; AdaptiveLayerNorm and InstanceNorm rows are made from 16 MB up. GroupNorm rows
// are made at every size: its public shapes (a U-Net's or a VAE's feature maps of one to a few samples) are small too.
//
// Per row: the passes' times (us, the median of --samples timings of --runs back-to-back calls) and each one's efficiency
// "eff": its bytes per second over a device-to-device copy's at the same tensor size (the copy reads a tensor and writes
// one). A pass's bytes are what it must move from memory: a row norm's forward x and y, its backward x, dY and dX; a batch
// norm's training forward x twice (statistics, then the apply) and y, its inference forward x and y, its backward x and
// dY twice (sums, then the apply) and dX. In the L2 a second read can come from the cache, so eff can pass 1 there.
// The last section lists the weakest rows of each size class, by pass.
//
// --variants: under each ln / rms row, its backward again with one of the plan's choices changed (us): the schedule
// (interleaved, claimed), the vectors a thread (vecs 1, 2, 4 where the row fits one pass of them) and, for the 16-bit
// one-vector kernel, the other launch bound. Under each adaln row of several samples: the other vectors a thread.
// Under each in row: its launches by themselves (the forward's statistics with their finish, and its apply; the
// backward's finish with the sample sums, and the backward without dx: the sums and that finish) and both passes
// planned with slices of 32 packets. Under each gn row: the forward's statistics with their finish and the backward
// without dx (its sums and finish) by themselves, both passes as instance normalization on the same tensors (the same
// passes over the rows with a channel's finish: what the groups cost), and, where a channel has more than four row
// blocks, both passes with the group finishes in one launch and in two. For setting the plan's rules from measurements; in the CSV they are passes
// named bwd:<variant> or var:<variant>, and the weakest list leaves them out.
//
// --precompiled: bn, in and gn beside the precompiled kernels they were until 2457 (the JIT kernels have the same text), and
// nothing else. The two take turns, sample by sample, and which goes first alternates, so what else moves between two runs
// moves both. Each row: the median of each, and the JIT kernels' over the precompiled ones'; the last section gives their
// distribution by size class and the rows furthest from 1. In the CSV they are passes named <pass> and
// var:<pass> precompiled.
//
//   thor_norm_sweep_benchmark [--families=ln,rms,adaln,bn,in,gn] [--dtypes=bf16,fp16,fp32] [--sizes=4,32,256]
//                             [--runs=20] [--samples=7] [--worst=12] [--variants] [--precompiled]
//                             [--csv=<file>]

#include "benchmarks/PrecompiledBatchNorm.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Impl = ThorImplementation;

namespace {

// The plans of this file, whose kernels stay compiled: a plan's own are there while it is, and most plans here share theirs.
void keepKernels(const Impl::PackedLayerNormBackwardPlan& plan) {
    static std::vector<std::shared_ptr<const Impl::PackedLayerNormBackwardKernels>> kept;
    kept.push_back(plan.kernels);
}
Impl::PackedLayerNormBackwardPlan layerNormPlan(Impl::DataType dtype, uint64_t rows, uint64_t hidden, int gpu, Impl::PackedLayerNormBackwardTuning tuning = {}) {
    Impl::PackedLayerNormBackwardPlan plan = Impl::planPackedLayerNormBackward(dtype, rows, hidden, gpu, tuning);
    keepKernels(plan);
    return plan;
}
Impl::PackedLayerNormBackwardPlan normPlan(Impl::DataType dtype, uint64_t samples, uint64_t rows, uint64_t hidden, int gpu, Impl::PackedLayerNormBackwardTuning tuning = {}) {
    Impl::PackedLayerNormBackwardPlan plan = Impl::planPackedNormBackward(dtype, samples, rows, hidden, gpu, tuning);
    keepKernels(plan);
    return plan;
}

Impl::BatchNormKernelPlan kept(Impl::BatchNormKernelPlan plan) {
    static std::vector<std::shared_ptr<const Impl::BatchNormKernels>> kernels;
    kernels.push_back(plan.kernels);
    return plan;
}

struct Options {
    std::set<std::string> families = {"ln", "rms", "adaln", "bn", "in", "gn"};
    std::vector<Impl::DataType> dtypes = {Impl::DataType::BF16, Impl::DataType::FP16, Impl::DataType::FP32};
    std::vector<uint64_t> sizesMb = {4, 32, 256};
    int runs = 20;
    int samples = 7;
    size_t worst = 12;
    bool variants = false;
    bool precompiled = false;
    std::string csv;
};

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ','))
        if (!item.empty())
            out.push_back(item);
    return out;
}

Impl::DataType dtypeOf(const std::string& name) {
    if (name == "bf16")
        return Impl::DataType::BF16;
    if (name == "fp16")
        return Impl::DataType::FP16;
    if (name == "fp32")
        return Impl::DataType::FP32;
    throw std::invalid_argument("--dtypes takes bf16, fp16 and fp32");
}

const char* dtypeName(Impl::DataType dtype) {
    return dtype == Impl::DataType::BF16 ? "bf16" : dtype == Impl::DataType::FP16 ? "fp16" : "fp32";
}

uint64_t elementBytes(Impl::DataType dtype) { return dtype == Impl::DataType::FP32 ? 4 : 2; }

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto valueOf = [&](const char* key) -> std::optional<std::string> {
            const std::string k = key;
            if (arg.rfind(k, 0) == 0)
                return arg.substr(k.size());
            return std::nullopt;
        };
        if (auto v = valueOf("--families=")) {
            o.families.clear();
            for (const std::string& f : splitList(v.value())) {
                if (f != "ln" && f != "rms" && f != "adaln" && f != "bn" && f != "in" && f != "gn")
                    throw std::invalid_argument("--families takes ln, rms, adaln, bn, in and gn");
                o.families.insert(f);
            }
        } else if (auto v = valueOf("--dtypes=")) {
            o.dtypes.clear();
            for (const std::string& d : splitList(v.value()))
                o.dtypes.push_back(dtypeOf(d));
        } else if (auto v = valueOf("--sizes=")) {
            o.sizesMb.clear();
            for (const std::string& s : splitList(v.value()))
                o.sizesMb.push_back(std::stoull(s));
        } else if (auto v = valueOf("--runs=")) {
            o.runs = std::stoi(v.value());
        } else if (auto v = valueOf("--samples=")) {
            o.samples = std::stoi(v.value());
        } else if (auto v = valueOf("--worst=")) {
            o.worst = std::stoull(v.value());
        } else if (arg == "--variants") {
            o.variants = true;
        } else if (arg == "--precompiled") {
            o.precompiled = true;
        } else if (auto v = valueOf("--csv=")) {
            o.csv = v.value();
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
    if (o.runs <= 0 || o.samples <= 0 || o.dtypes.empty() || o.sizesMb.empty() || o.families.empty())
        throw std::invalid_argument("--runs and --samples must be positive; --families, --dtypes and --sizes not empty");
    if (o.precompiled) {
        o.variants = false;
        for (const char* family : {"ln", "rms", "adaln"})
            o.families.erase(family);  // their precompiled kernels were removed once their numbers were in
        if (o.families.empty())
            throw std::invalid_argument("--precompiled is of bn, in and gn");
    }
    return o;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// A call's time on a stream, us: runs back-to-back calls between two events, median of samples.
template <typename Call>
double timeOnStream(Stream& stream, int runs, int samples, Call call) {
    call();
    stream.synchronize();
    std::vector<double> perRun;
    for (int s = 0; s < samples; ++s) {
        Event start = stream.putEvent(true);
        for (int r = 0; r < runs; ++r)
            call();
        Event stop = stream.putEvent(true, true);
        perRun.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / runs);
    }
    return median(perRun);
}

// Two calls' times, us, sample by sample in turn; the first of a pair alternates.
template <typename CallA, typename CallB>
std::pair<double, double> timeInTurn(Stream& stream, int runs, int samples, CallA a, CallB b) {
    a();
    b();
    stream.synchronize();
    std::vector<double> ofA, ofB;
    const auto sample = [&](const auto& call, std::vector<double>& into) {
        Event start = stream.putEvent(true);
        for (int r = 0; r < runs; ++r)
            call();
        Event stop = stream.putEvent(true, true);
        into.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / runs);
    };
    for (int s = 0; s < samples; ++s) {
        if (s % 2 == 0)
            sample(a, ofA);
        sample(b, ofB);
        if (s % 2 != 0)
            sample(a, ofA);
    }
    return {median(ofA), median(ofB)};
}

Impl::TensorPlacement gpu() { return Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0); }

Impl::Tensor empty(Impl::DataType dtype, const std::vector<uint64_t>& dims) { return Impl::Tensor(gpu(), Impl::TensorDescriptor(dtype, dims)); }

Impl::Tensor randomTensor(Impl::DataType dtype, const std::vector<uint64_t>& dims, double low, double high, Stream& stream) {
    Impl::Tensor t = empty(dtype, dims);
    t.fillRandom(low, high, stream);
    return t;
}

Impl::Tensor workspaceOf(uint64_t bytes) { return empty(Impl::DataType::UINT8, {std::max<uint64_t>(bytes, 256)}); }

// The copy's rate for a tensor of `bytes`, TB/s (it reads the tensor and writes one), measured once a size.
double copyRate(const Options& o, Stream& stream, uint64_t bytes) {
    static std::map<uint64_t, double> rates;
    const auto it = rates.find(bytes);
    if (it != rates.end())
        return it->second;
    const Impl::Tensor a = empty(Impl::DataType::UINT8, {bytes});
    const Impl::Tensor b = empty(Impl::DataType::UINT8, {bytes});
    const double us = timeOnStream(stream, o.runs, o.samples, [&] {
        if (cudaMemcpyAsync(const_cast<Impl::Tensor&>(b).getMemPtr(), a.getMemPtr(), bytes, cudaMemcpyDeviceToDevice, stream.getStream()) !=
            cudaSuccess)
            throw std::runtime_error("cudaMemcpyAsync failed");
    });
    const double rate = 2.0 * static_cast<double>(bytes) / us / 1.0e6;
    rates[bytes] = rate;
    return rate;
}

struct Pass {
    std::string name;      // fwd_train, fwd_infer, fwd, bwd
    double us = std::nan("");
    double tensors = 0.0;  // tensors' worth of bytes it must move
    // ... and the bytes of the per-sample rows it must read or write beside them (AdaptiveLayerNorm's scale, bias and
    // their gradients; InstanceNorm's saved statistics). At many samples of few rows these are as many as the rows'
    // own (1024 x 3 x 4096 BF16: 50 MB beside 75), and a rate that leaves them out reads as a weak kernel.
    double extraBytes = 0.0;
    double eff = std::nan("");
    bool variant = false;  // --variants: a plan choice changed (not in the weakest list)
};

struct Row {
    std::string family;
    std::string dtype;
    std::string shape;
    std::string note;
    uint64_t sizeMb = 0;      // the size class
    uint64_t tensorBytes = 0;
    double copyTBs = 0.0;
    std::vector<Pass> passes;
    std::string error;
};

std::vector<Row> allRows;

void finish(const Options& o, Stream& stream, Row& row) {
    row.copyTBs = copyRate(o, stream, row.tensorBytes);
    for (Pass& pass : row.passes) {
        const double tbs = (pass.tensors * static_cast<double>(row.tensorBytes) + pass.extraBytes) / pass.us / 1.0e6;
        pass.eff = tbs / row.copyTBs;
    }
    std::printf("  %-5s %-4s %-26s %4.0f MB  copy %4.2f TB/s", row.family.c_str(), row.dtype.c_str(), row.shape.c_str(),
                static_cast<double>(row.tensorBytes) / 1.0e6, row.copyTBs);
    if (!row.error.empty()) {
        std::printf("  failed: %s\n", row.error.c_str());
    } else {
        for (const Pass& pass : row.passes)
            if (!pass.variant)
                std::printf("  %s %8.1f us %4.2f", pass.name.c_str(), pass.us, pass.eff);
        std::printf("  %s\n", row.note.c_str());
        for (size_t p = 0; o.precompiled && p + 1 < row.passes.size(); p += 2)
            std::printf("%s %s precompiled %.1f us, JIT / precompiled %.3f", p == 0 ? "       " : " |", row.passes[p].name.c_str(), row.passes[p + 1].us,
                        row.passes[p].us / row.passes[p + 1].us);
        if (o.precompiled)
            std::printf("\n");
        bool any = false;
        for (const Pass& pass : row.passes) {
            if (o.precompiled || !pass.variant)
                continue;
            std::printf("%s %s %.1f", any ? " |" : "        variants, us:", pass.name.c_str() + 4, pass.us);
            any = true;
        }
        if (any)
            std::printf("\n");
    }
    std::fflush(stdout);
    allRows.push_back(row);
}

// Rows of a width whose tensor is about sizeMb.
uint64_t rowsFor(uint64_t sizeMb, uint64_t width, Impl::DataType dtype) {
    const uint64_t bytes = sizeMb * 1000000ull;
    return std::max<uint64_t>(1, bytes / (width * elementBytes(dtype)));
}

const char* formName(Impl::LayerNormForwardKernelForm form) {
    switch (form) {
        case Impl::LayerNormForwardKernelForm::RowPackets:
            return "row packets";
        case Impl::LayerNormForwardKernelForm::BlockPackets:
            return "block packets";
        case Impl::LayerNormForwardKernelForm::WarpElements:
            return "warp elements";
        case Impl::LayerNormForwardKernelForm::WidePackets:
            return "wide packets";
        default:
            return "block elements";
    }
}

std::string backwardNote(const Impl::PackedLayerNormBackwardPlan& plan, uint64_t rowsPerSample) {
    const Impl::PackedLayerNormBackwardLaunchShape shape = Impl::packedLayerNormBackwardLaunchShape(plan, rowsPerSample);
    const Impl::PackedLayerNormBackwardFinalize finalize = Impl::packedLayerNormBackwardFinalize(plan, shape);
    char note[240];
    std::snprintf(note,
                  sizeof(note),
                  "bwd: vw %u (%u,%u) W %u x %u rows, strips %u, %u blocks%s x %u, %s, %s",
                  plan.vecWidth,
                  plan.vecs,
                  plan.chunks,
                  plan.threadsPerRow,
                  plan.groups,
                  plan.strips,
                  shape.blocks,
                  plan.samples > 1 ? " a sample" : "",
                  plan.samples,
                  shape.claimed ? "claimed" : shape.slices == shape.blocks ? "contiguous" : "interleaved",
                  finalize == Impl::PackedLayerNormBackwardFinalize::None   ? "no finalize"
                  : finalize == Impl::PackedLayerNormBackwardFinalize::Flat ? "flat finalize"
                                                                            : "class finalize");
    return note;
}

// A forward of a row norm: its time.
void timeForward(const Options& o,
                 Stream& stream,
                 Row& row,
                 Pass pass,
                 const Impl::NormForwardKernel& kernel,
                 const Impl::Tensor& x,
                 Impl::Tensor& y,
                 const Impl::Tensor& scale,
                 const std::optional<Impl::Tensor>& bias,
                 const std::optional<Impl::Tensor>& mean,
                 const std::optional<Impl::Tensor>& invStd,
                 uint64_t rows,
                 uint64_t rowsPerScale,
                 bool centered) {
    pass.us = timeOnStream(stream, o.runs, o.samples, [&] { kernel.launch(x, y, scale, bias, mean, invStd, rows, rowsPerScale, centered, 1.0e-5, stream); });
    row.passes.push_back(pass);
}

// LayerNorm (centered, a bias) or RMSNorm (not centered, no bias), one sample: the forwards and the backward.
void rowNorm(const Options& o, Stream& stream, bool layerNorm, Impl::DataType dtype, uint64_t sizeMb, uint64_t width) {
    Row row;
    row.family = layerNorm ? "ln" : "rms";
    row.dtype = dtypeName(dtype);
    row.sizeMb = sizeMb;
    const uint64_t rows = rowsFor(sizeMb, width, dtype);
    row.tensorBytes = rows * width * elementBytes(dtype);
    row.shape = std::to_string(rows) + " x " + std::to_string(width);
    try {
        const Impl::Tensor x = randomTensor(dtype, {rows, width}, -2.0, 2.0, stream);
        const Impl::Tensor dy = randomTensor(dtype, {rows, width}, -1.0, 1.0, stream);
        Impl::Tensor y = empty(dtype, {rows, width});
        const Impl::Tensor dx = empty(dtype, {rows, width});
        const Impl::Tensor scale = randomTensor(Impl::DataType::FP32, {width}, 0.5, 1.5, stream);
        const Impl::Tensor bias = randomTensor(Impl::DataType::FP32, {width}, -0.5, 0.5, stream);
        const Impl::Tensor dscale = empty(Impl::DataType::FP32, {width}), dbias = empty(Impl::DataType::FP32, {width});
        const Impl::Tensor mean = empty(Impl::DataType::FP32, {rows}), invStd = empty(Impl::DataType::FP32, {rows});
        const std::optional<Impl::Tensor> biasIn = layerNorm ? std::optional<Impl::Tensor>(bias) : std::nullopt;
        const Impl::NormForwardKernel kernel(x, y, scale, biasIn, width);
        row.note = std::string("fwd: ") + formName(kernel.form());
        for (const bool training : {true, false}) {
            const std::optional<Impl::Tensor> meanOut = training && layerNorm ? std::optional<Impl::Tensor>(mean) : std::nullopt;
            const std::optional<Impl::Tensor> invStdOut = training ? std::optional<Impl::Tensor>(invStd) : std::nullopt;
            Pass pass{training ? "fwd_train" : "fwd_infer"};
            pass.tensors = 2.0;
            timeForward(o, stream, row, pass, kernel, x, y, scale, biasIn, meanOut, invStdOut, rows, rows, layerNorm);
        }
        // The backward with a tuning (none: the plan's own).
        const auto planOf = [&](const Impl::PackedLayerNormBackwardTuning& tuning) {
            return layerNorm ? layerNormPlan(dtype, rows, width, 0, tuning)
                             : normPlan(dtype, 1, rows, width, 0, tuning);
        };
        const auto timeBackward = [&](const Impl::PackedLayerNormBackwardPlan& plan) {
            const Impl::Tensor workspace = workspaceOf(plan.workspaceBytes);
            Impl::initializePackedLayerNormBackwardWorkspace(workspace, stream.getStream());
            return timeOnStream(stream, o.runs, o.samples, [&] {
                if (layerNorm)
                    Impl::launchPackedLayerNormBackwardActivePrefix(plan, x, scale, dy, mean, invStd, dx, dscale, dbias, workspace, rows,
                                                                     stream.getStream());
                else
                    Impl::launchPackedNormBackward(plan, x, scale, dy, std::nullopt, invStd, dx, dscale, std::nullopt, workspace,
                                                   stream.getStream());
            });
        };
        const Impl::PackedLayerNormBackwardPlan plan = planOf({});
        Pass backward{"bwd"};
        backward.tensors = 3.0;
        backward.us = timeBackward(plan);
        row.note += "; " + backwardNote(plan, rows);
        row.passes.push_back(backward);
        if (o.variants) {
            std::vector<std::pair<std::string, Impl::PackedLayerNormBackwardTuning>> variants;
            Impl::PackedLayerNormBackwardTuning tuning;
            tuning.schedule = Impl::PackedLayerNormBackwardSchedule::Interleaved;
            variants.emplace_back("interleaved", tuning);
            tuning.schedule = Impl::PackedLayerNormBackwardSchedule::Claimed;
            variants.emplace_back("claimed", tuning);
            if (plan.vecWidth > 1 && plan.chunks == 1 && plan.strips == 1) {
                for (const uint32_t vecs : {1u, 2u, 4u}) {
                    if (vecs == plan.vecs)
                        continue;
                    tuning = {};
                    tuning.vecs = vecs;
                    tuning.chunks = 1;
                    variants.emplace_back("vecs " + std::to_string(vecs), tuning);  // no comma: a CSV field
                }
                if (elementBytes(dtype) == 2 && plan.vecs == 1) {
                    tuning = {};
                    tuning.launchBound = plan.launchBound == 768 ? 512 : 768;
                    variants.emplace_back("bound " + std::to_string(tuning.launchBound), tuning);
                }
            }
            for (const auto& [name, variantTuning] : variants) {
                try {
                    const Impl::PackedLayerNormBackwardPlan variantPlan = planOf(variantTuning);
                    if (variantPlan.strips != plan.strips)
                        continue;  // the vectors asked for do not hold the row in one pass
                    Pass pass{"bwd:" + name};
                    pass.tensors = 3.0;
                    pass.variant = true;
                    pass.us = timeBackward(variantPlan);
                    row.passes.push_back(pass);
                } catch (const std::invalid_argument&) {
                    // no such kernel for this type and width (striped rows do not claim; FP32 has no 768 bound; ...)
                }
            }
        }
    } catch (const std::exception& e) {
        row.error = e.what();
    }
    finish(o, stream, row);
}

// AdaptiveLayerNorm: samples x tokens rows of a width, a scale and bias row a sample.
void adaptiveRow(const Options& o, Stream& stream, Impl::DataType dtype, uint64_t sizeMb, uint64_t width, uint64_t samples) {
    Row row;
    row.family = "adaln";
    row.dtype = dtypeName(dtype);
    row.sizeMb = sizeMb;
    const uint64_t tokens = std::max<uint64_t>(1, rowsFor(sizeMb, width, dtype) / samples);
    const uint64_t rows = samples * tokens;
    row.tensorBytes = rows * width * elementBytes(dtype);
    row.shape = std::to_string(samples) + " x " + std::to_string(tokens) + " x " + std::to_string(width);
    try {
        const Impl::Tensor x = randomTensor(dtype, {rows, width}, -2.0, 2.0, stream);
        const Impl::Tensor dy = randomTensor(dtype, {rows, width}, -1.0, 1.0, stream);
        Impl::Tensor y = empty(dtype, {rows, width});
        const Impl::Tensor dx = empty(dtype, {rows, width});
        const Impl::Tensor scale = randomTensor(Impl::DataType::FP32, {samples, width}, 0.5, 1.5, stream);
        const Impl::Tensor bias = randomTensor(Impl::DataType::FP32, {samples, width}, -0.5, 0.5, stream);
        const Impl::Tensor dscale = empty(Impl::DataType::FP32, {samples, width}), dbias = empty(Impl::DataType::FP32, {samples, width});
        const Impl::Tensor mean = empty(Impl::DataType::FP32, {rows}), invStd = empty(Impl::DataType::FP32, {rows});
        const double perSampleBytes = static_cast<double>(samples * width * sizeof(float));  // one [samples, width] FP32 tensor
        const Impl::NormForwardKernel kernel(x, y, scale, bias, width);
        for (const bool training : {true, false}) {
            Pass pass{training ? "fwd_train" : "fwd_infer"};
            pass.tensors = 2.0;
            pass.extraBytes = 2.0 * perSampleBytes;  // scale, bias
            timeForward(o, stream, row, pass, kernel, x, y, scale, bias, training ? std::optional<Impl::Tensor>(mean) : std::nullopt,
                        training ? std::optional<Impl::Tensor>(invStd) : std::nullopt, rows, tokens, true);
        }
        const auto timeBackward = [&](const Impl::PackedLayerNormBackwardPlan& timed) {
            const Impl::Tensor workspace = workspaceOf(timed.workspaceBytes);
            return timeOnStream(stream, o.runs, o.samples, [&] {
                Impl::launchPackedNormBackward(timed, x, scale, dy, mean, invStd, dx, dscale, dbias, workspace, stream.getStream());
            });
        };
        const Impl::PackedLayerNormBackwardPlan plan = normPlan(dtype, samples, tokens, width, 0);
        Pass backward{"bwd"};
        backward.tensors = 3.0;
        backward.extraBytes = 3.0 * perSampleBytes;  // scale read, dscale and dbias written
        backward.us = timeBackward(plan);
        row.passes.push_back(backward);
        if (o.variants && samples > 1) {
            std::vector<std::pair<std::string, Impl::PackedLayerNormBackwardTuning>> variants;
            Impl::PackedLayerNormBackwardTuning tuning;
            if (plan.vecWidth > 1 && plan.chunks == 1 && plan.strips == 1) {
                for (const uint32_t vecs : {1u, 2u}) {
                    if (vecs == plan.vecs)
                        continue;
                    tuning = {};
                    tuning.vecs = vecs;
                    tuning.chunks = 1;
                    variants.emplace_back("vecs " + std::to_string(vecs), tuning);
                }
            }
            for (const auto& [name, variantTuning] : variants) {
                try {
                    const Impl::PackedLayerNormBackwardPlan variantPlan = normPlan(dtype, samples, tokens, width, 0, variantTuning);
                    if (variantPlan.strips != plan.strips)
                        continue;  // the vectors asked for do not hold the row in one pass
                    Pass pass{"bwd:" + name};
                    pass.tensors = 3.0;
                    pass.extraBytes = backward.extraBytes;
                    pass.variant = true;
                    pass.us = timeBackward(variantPlan);
                    row.passes.push_back(pass);
                } catch (const std::invalid_argument&) {
                    // no such kernel for this type and width
                }
            }
        }
        // LayerNorm's backward on the same rows (one scale for all): what the samples cost.
        const Impl::PackedLayerNormBackwardPlan lnPlan = layerNormPlan(dtype, rows, width, 0);
        const Impl::Tensor lnWorkspace = workspaceOf(lnPlan.workspaceBytes);
        const Impl::Tensor lnScale = randomTensor(Impl::DataType::FP32, {width}, 0.5, 1.5, stream);
        const Impl::Tensor lnDscale = empty(Impl::DataType::FP32, {width}), lnDbias = empty(Impl::DataType::FP32, {width});
        const double lnUs = timeOnStream(stream, o.runs, o.samples, [&] {
            Impl::launchPackedLayerNormBackwardActivePrefix(lnPlan, x, lnScale, dy, mean, invStd, dx, lnDscale, lnDbias, lnWorkspace, rows,
                                                             stream.getStream());
        });
        char note[64];
        std::snprintf(note, sizeof(note), "; LayerNorm bwd on the rows %.1f us", lnUs);
        row.note = backwardNote(plan, tokens) + note;
    } catch (const std::exception& e) {
        row.error = e.what();
    }
    finish(o, stream, row);
}

std::string bnNote(const Impl::BatchNormKernelPlan& plan) {
    char note[160];
    std::snprintf(note, sizeof(note), "vec %u, %u row blocks of %lu rows x %u slices of %u packets (%u packets a row), %u samples",
                  plan.vec, plan.rowBlocks, static_cast<unsigned long>(plan.rowsPerBlock), plan.slices, plan.slicePackets, plan.packets,
                  plan.samples);
    return note;
}

// BatchNorm on [rows, channels] (instance: samples of rows / samples rows each; group: the same with the channels in
// `groups` groups).
void batchRow(const Options& o, Stream& stream, Impl::DataType dtype, uint64_t sizeMb, uint64_t channels, uint64_t samples,
              uint64_t groups = 0) {
    const bool instance = samples > 0;
    const bool grouped = groups > 0;
    Row row;
    row.family = grouped ? "gn" : instance ? "in" : "bn";
    row.dtype = dtypeName(dtype);
    row.sizeMb = sizeMb;
    const uint64_t perSample = std::max<uint64_t>(1, rowsFor(sizeMb, channels, dtype) / std::max<uint64_t>(samples, 1));
    const uint64_t rows = perSample * std::max<uint64_t>(samples, 1);
    row.tensorBytes = rows * channels * elementBytes(dtype);
    row.shape = instance ? std::to_string(samples) + " x " + std::to_string(perSample) + " x " + std::to_string(channels)
                         : std::to_string(rows) + " x " + std::to_string(channels);
    if (grouped)
        row.shape += " g" + std::to_string(groups);
    try {
        const Impl::Tensor x = randomTensor(dtype, {rows, channels}, -2.0, 2.0, stream);
        const Impl::Tensor dy = randomTensor(dtype, {rows, channels}, -1.0, 1.0, stream);
        Impl::Tensor y = empty(dtype, {rows, channels});
        const Impl::Tensor dx = empty(dtype, {rows, channels});
        const Impl::Tensor scale = randomTensor(Impl::DataType::FP32, {channels}, 0.5, 1.5, stream);
        const Impl::Tensor bias = randomTensor(Impl::DataType::FP32, {channels}, -0.5, 0.5, stream);
        Impl::Tensor dscale = empty(Impl::DataType::FP32, {channels}), dbias = empty(Impl::DataType::FP32, {channels});
        const uint64_t stats = channels * std::max<uint64_t>(samples, 1);
        Impl::Tensor saveMean = empty(Impl::DataType::FP32, {stats}), saveInvStd = empty(Impl::DataType::FP32, {stats});
        // One pass, or with --precompiled it and the precompiled kernels in the same blocks, in turn.
        const auto measure = [&](Pass pass, const auto& launch, const auto& precompiled) {
            if (!o.precompiled) {
                pass.us = timeOnStream(stream, o.runs, o.samples, launch);
                row.passes.push_back(pass);
                return;
            }
            Pass before = pass;
            before.name = "var:" + pass.name + " precompiled";
            before.variant = true;
            std::tie(pass.us, before.us) = timeInTurn(stream, o.runs, o.samples, launch, precompiled);
            row.passes.push_back(pass);
            row.passes.push_back(before);
        };
        if (instance) {
            const Impl::BatchNormKernelPlan plan = kept(grouped ? Impl::planGroupNormKernels(dtype, samples, perSample, channels, groups, 0)
                                                                : Impl::planInstanceNormKernels(dtype, samples, perSample, channels, 0));
            const Impl::Tensor workspace = workspaceOf(plan.workspaceBytes);
            const double statsBytes = 2.0 * static_cast<double>(stats * sizeof(float));  // the saved mean and inverse deviation
            Pass forward{"fwd"};
            forward.tensors = 3.0;
            forward.extraBytes = statsBytes;  // written
            measure(forward, [&] { Impl::launchInstanceNormForward(plan, x, y, scale, bias, saveMean, saveInvStd, 1.0e-5, workspace, stream); },
                    [&] { PrecompiledBatchNorm::launchPrecompiledInstanceNormForward(plan, x, y, scale, bias, saveMean, saveInvStd, 1.0e-5, workspace, stream); });
            Pass backward{"bwd"};
            backward.tensors = 5.0;
            backward.extraBytes = statsBytes;  // read
            measure(backward, [&] { Impl::launchBatchNormBackward(plan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream); },
                    [&] { PrecompiledBatchNorm::launchPrecompiledBackward(plan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream); });
            row.note = bnNote(plan);
            const auto variant = [&](const std::string& name, double tensors, const std::function<void()>& launch) {
                Pass pass{"var:" + name};
                pass.tensors = tensors;
                pass.variant = true;
                pass.us = timeOnStream(stream, o.runs, o.samples, launch);
                row.passes.push_back(pass);
            };
            if (o.variants && grouped) {
                variant("fwd statistics", 1.0, [&] {
                    Impl::launchBatchNormSampleStatistics(plan, x, scale, bias, saveMean, saveInvStd, 1.0e-5, workspace, stream);
                });
                variant("bwd without dx", 2.0, [&] {
                    Impl::launchBatchNormBackward(plan, x, dy, std::nullopt, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream);
                });
                // Instance normalization on the same tensors: the same passes over the rows, a channel's finish.
                const Impl::BatchNormKernelPlan instancePlan = kept(Impl::planInstanceNormKernels(dtype, samples, perSample, channels, 0));
                variant("fwd as instance", 3.0, [&] {
                    Impl::launchInstanceNormForward(instancePlan, x, y, scale, bias, saveMean, saveInvStd, 1.0e-5, workspace, stream);
                });
                variant("bwd as instance", 5.0, [&] {
                    Impl::launchBatchNormBackward(instancePlan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream);
                });
                // The group finishes in one launch and in two (the plan's rule chooses by the rounds a block would take).
                if (plan.rowBlocks > 4) {
                    for (const uint32_t stages : {1u, 2u}) {
                        Impl::BatchNormKernelTuning tuning;
                        tuning.groupFinishStages = stages;
                        const Impl::BatchNormKernelPlan staged = kept(Impl::planGroupNormKernels(dtype, samples, perSample, channels, groups, 0, true, tuning));
                        variant("fwd stages " + std::to_string(stages), 3.0, [&] {
                            Impl::launchInstanceNormForward(staged, x, y, scale, bias, saveMean, saveInvStd, 1.0e-5, workspace, stream);
                        });
                        variant("bwd stages " + std::to_string(stages), 5.0, [&] {
                            Impl::launchBatchNormBackward(staged, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream);
                        });
                    }
                }
            }
            if (o.variants && !grouped) {
                // The passes' launches by themselves (each on what the launches before it left in the workspace).
                variant("fwd statistics", 1.0, [&] {
                    Impl::launchBatchNormSampleStatistics(plan, x, scale, bias, saveMean, saveInvStd, 1.0e-5, workspace, stream);
                });
                variant("fwd apply", 2.0, [&] { Impl::launchBatchNormApply(plan, x, y, workspace, stream); });
                variant("bwd without dx", 2.0, [&] {
                    Impl::launchBatchNormBackward(plan, x, dy, std::nullopt, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream);
                });
                variant("bwd finish", 0.0, [&] {
                    Impl::launchBatchNormBackwardFinish(plan, x, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream);
                });
                // Both passes with slices of 32 packets (the plan's until 2419 for many samples of few rows).
                Impl::BatchNormKernelTuning narrow;
                narrow.slicePackets = 32;
                const Impl::BatchNormKernelPlan narrowPlan = kept(Impl::planInstanceNormKernels(dtype, samples, perSample, channels, 0, true, narrow));
                if (narrowPlan.slicePackets != plan.slicePackets) {
                    const Impl::Tensor narrowWorkspace = workspaceOf(narrowPlan.workspaceBytes);
                    variant("fwd slices 32", 3.0, [&] {
                        Impl::launchInstanceNormForward(narrowPlan, x, y, scale, bias, saveMean, saveInvStd, 1.0e-5, narrowWorkspace, stream);
                    });
                    variant("bwd slices 32", 5.0, [&] {
                        Impl::launchBatchNormBackward(narrowPlan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, narrowWorkspace,
                                                      stream);
                    });
                }
            }
        } else {
            const Impl::BatchNormKernelPlan plan = kept(Impl::planBatchNormKernels(dtype, rows, channels, 0));
            const Impl::Tensor workspace = workspaceOf(plan.workspaceBytes);
            Impl::Tensor runningMean = randomTensor(Impl::DataType::FP32, {channels}, -0.1, 0.1, stream);
            Impl::Tensor runningVariance = randomTensor(Impl::DataType::FP32, {channels}, 0.5, 1.5, stream);
            Pass train{"fwd_train"};
            train.tensors = 3.0;
            measure(train, [&] { Impl::launchBatchNormForwardTraining(plan, x, y, scale, bias, runningMean, runningVariance, saveMean, saveInvStd, 0.1, 1.0e-5, workspace, stream); },
                    [&] { PrecompiledBatchNorm::launchPrecompiledForwardTraining(plan, x, y, scale, bias, runningMean, runningVariance, saveMean, saveInvStd, 0.1, 1.0e-5, workspace, stream); });
            Pass infer{"fwd_infer"};
            infer.tensors = 2.0;
            measure(infer, [&] { Impl::launchBatchNormForwardInference(plan, x, y, scale, bias, runningMean, runningVariance, 1.0e-5, workspace, stream); },
                    [&] { PrecompiledBatchNorm::launchPrecompiledForwardInference(plan, x, y, scale, bias, runningMean, runningVariance, 1.0e-5, workspace, stream); });
            Pass backward{"bwd"};
            backward.tensors = 5.0;
            measure(backward, [&] { Impl::launchBatchNormBackward(plan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream); },
                    [&] { PrecompiledBatchNorm::launchPrecompiledBackward(plan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream); });
            row.note = bnNote(plan);
        }
    } catch (const std::exception& e) {
        row.error = e.what();
    }
    finish(o, stream, row);
}

void listWeakest(const Options& o) {
    std::printf("\nThe weakest rows of each size class, by pass (eff: bytes a second over the copy's at that size)\n");
    std::set<std::string> passNames;
    for (const Row& row : allRows)
        for (const Pass& pass : row.passes)
            if (!pass.variant)
                passNames.insert(pass.name);
    for (const uint64_t size : o.sizesMb) {
        for (const std::string& name : passNames) {
            struct Entry {
                double eff;
                const Row* row;
                double us;
            };
            std::vector<Entry> entries;
            for (const Row& row : allRows)
                if (row.sizeMb == size && row.error.empty())
                    for (const Pass& pass : row.passes)
                        if (pass.name == name && !pass.variant && std::isfinite(pass.eff))
                            entries.push_back({pass.eff, &row, pass.us});
            if (entries.empty())
                continue;
            std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.eff < b.eff; });
            std::vector<double> effs;
            for (const Entry& e : entries)
                effs.push_back(e.eff);
            std::printf("  ~%lu MB, %s: %zu rows, median eff %.2f\n", static_cast<unsigned long>(size), name.c_str(), entries.size(),
                        median(effs));
            for (size_t i = 0; i < std::min(o.worst, entries.size()); ++i)
                std::printf("    %4.2f  %-5s %-4s %-26s %8.1f us  %s\n", entries[i].eff, entries[i].row->family.c_str(),
                            entries[i].row->dtype.c_str(), entries[i].row->shape.c_str(), entries[i].us, entries[i].row->note.c_str());
        }
    }
    for (const Row& row : allRows)
        if (!row.error.empty())
            std::printf("  failed: %s %s %s: %s\n", row.family.c_str(), row.dtype.c_str(), row.shape.c_str(), row.error.c_str());
}

// --precompiled: the JIT kernels' times over the precompiled ones'.
void listAgainstPrecompiled(const Options& o) {
    struct Entry {
        double ratio = 0.0;
        const Row* row = nullptr;
        const Pass* jit = nullptr;
        const Pass* before = nullptr;
    };
    std::printf("\nThe JIT kernels' time over the precompiled ones', by size class\n");
    for (const uint64_t size : o.sizesMb) {
        std::vector<Entry> entries;
        for (const Row& row : allRows)
            for (size_t p = 0; row.sizeMb == size && row.error.empty() && p + 1 < row.passes.size(); p += 2)
                entries.push_back({row.passes[p].us / row.passes[p + 1].us, &row, &row.passes[p], &row.passes[p + 1]});
        if (entries.empty())
            continue;
        std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.ratio < b.ratio; });
        const auto at = [&](double part) { return entries[static_cast<size_t>(part * static_cast<double>(entries.size() - 1))].ratio; };
        std::printf("  ~%lu MB: %zu passes, median %.3f, 5%% to 95%%: %.3f to %.3f, all: %.3f to %.3f\n", static_cast<unsigned long>(size), entries.size(),
                    at(0.5), at(0.05), at(0.95), entries.front().ratio, entries.back().ratio);
        const size_t shown = std::min(o.worst, entries.size());
        for (size_t i = 0; i < shown; ++i) {
            const Entry& e = entries[entries.size() - 1 - i];
            std::printf("    %.3f  %-5s %-4s %-26s %-9s %8.1f us, precompiled %8.1f  %s\n", e.ratio, e.row->family.c_str(), e.row->dtype.c_str(),
                        e.row->shape.c_str(), e.jit->name.c_str(), e.jit->us, e.before->us, e.row->note.c_str());
        }
    }
    for (const Row& row : allRows)
        if (!row.error.empty())
            std::printf("  failed: %s %s %s: %s\n", row.family.c_str(), row.dtype.c_str(), row.shape.c_str(), row.error.c_str());
}

void writeCsv(const Options& o) {
    if (o.csv.empty())
        return;
    FILE* f = std::fopen(o.csv.c_str(), "w");
    if (f == nullptr)
        throw std::runtime_error("cannot write " + o.csv);
    std::fprintf(f, "family,dtype,shape,size_mb,tensor_bytes,copy_tbs,pass,us,eff,note,error\n");
    for (const Row& row : allRows) {
        if (row.passes.empty())
            std::fprintf(f, "%s,%s,%s,%lu,%lu,%.3f,,,,\"%s\",\"%s\"\n", row.family.c_str(), row.dtype.c_str(), row.shape.c_str(),
                         static_cast<unsigned long>(row.sizeMb), static_cast<unsigned long>(row.tensorBytes), row.copyTBs, row.note.c_str(),
                         row.error.c_str());
        for (const Pass& pass : row.passes)
            std::fprintf(f, "%s,%s,%s,%lu,%lu,%.3f,%s,%.2f,%.3f,\"%s\",\n", row.family.c_str(), row.dtype.c_str(), row.shape.c_str(),
                         static_cast<unsigned long>(row.sizeMb), static_cast<unsigned long>(row.tensorBytes), row.copyTBs, pass.name.c_str(),
                         pass.us, pass.eff, row.note.c_str());
    }
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess)
            throw std::runtime_error("no CUDA device");
        std::printf("%s; runs %d, samples %d\n", prop.name, o.runs, o.samples);
        Stream stream(0);

        // Widths: small to wide, the vector forms' steps, the packet forms' limits, chunked (16384) and striped (20480,
        // 32768) backward rows, and widths that are not whole 16-byte packets (100, 1000, 3000).
        const std::vector<uint64_t> widths = {32,   64,   96,   100,  128,  192,  256,  384,  512,   640,   768,   1000,  1024, 1152,
                                              1280, 1536, 2048, 2560, 3000, 3072, 4096, 5120, 6144,  8192,  12288, 16384, 20480, 32768};
        for (const bool layerNorm : {true, false}) {
            if (!o.families.count(layerNorm ? "ln" : "rms"))
                continue;
            std::printf("\n%s: [rows, width]; passes fwd_train, fwd_infer (x, y) and bwd (x, dY, dX)\n", layerNorm ? "LayerNorm" : "RMSNorm");
            for (const Impl::DataType dtype : o.dtypes)
                for (const uint64_t size : o.sizesMb)
                    for (const uint64_t width : widths)
                        rowNorm(o, stream, layerNorm, dtype, size, width);
        }
        if (o.families.count("adaln")) {
            std::printf("\nAdaptiveLayerNorm: [samples x tokens, width], a scale and bias row a sample\n");
            for (const Impl::DataType dtype : o.dtypes) {
                if (dtype == Impl::DataType::FP16)
                    continue;  // as BF16
                for (const uint64_t size : o.sizesMb) {
                    if (size < 16)
                        continue;
                    for (const uint64_t width : {768ull, 1152ull, 2048ull, 4096ull})
                        for (const uint64_t samples : {1ull, 2ull, 4ull, 8ull, 16ull, 32ull, 64ull, 128ull, 256ull, 1024ull})
                            adaptiveRow(o, stream, dtype, size, width, samples);
                }
            }
        }
        const std::vector<uint64_t> channelCounts = {8,   16,  24,  32,  48,  64,  96,  128, 144,  160,  192,
                                                     256, 320, 384, 512, 576, 768, 960, 1024, 1280, 2048};
        if (o.families.count("bn")) {
            std::printf("\nBatchNorm: [rows, channels] channels last; passes fwd_train (x twice, y), fwd_infer (x, y), bwd (x and dY "
                        "twice, dX)\n");
            for (const Impl::DataType dtype : o.dtypes)
                for (const uint64_t size : o.sizesMb)
                    for (const uint64_t channels : channelCounts)
                        batchRow(o, stream, dtype, size, channels, 0);
        }
        if (o.families.count("in")) {
            std::printf("\nInstanceNorm: [samples x rows, channels]; passes fwd (x twice, y), bwd (x and dY twice, dX)\n");
            for (const Impl::DataType dtype : o.dtypes) {
                if (dtype == Impl::DataType::FP16)
                    continue;  // as BF16
                for (const uint64_t size : o.sizesMb) {
                    if (size < 16)
                        continue;
                    for (const uint64_t channels : {16ull, 32ull, 64ull, 128ull, 256ull, 512ull, 1024ull})
                        for (const uint64_t samples : {2ull, 8ull, 32ull, 128ull, 512ull})
                            batchRow(o, stream, dtype, size, channels, samples);
                }
            }
        }
        if (o.families.count("gn")) {
            // The public shapes: a latent-diffusion U-Net's and VAE's feature maps (32 groups of 128 to 1280 channels,
            // one to a few samples in inference, tens in training), ResNets with GroupNorm (32 groups), and one group
            // over all the channels (the MetaFormers, audio separators).
            std::printf("\nGroupNorm: [samples x rows, channels] in groups (g); passes fwd (x twice, y), bwd (x and dY twice, dX)\n");
            for (const Impl::DataType dtype : o.dtypes) {
                if (dtype == Impl::DataType::FP16)
                    continue;  // as BF16
                for (const uint64_t size : o.sizesMb)
                    for (const uint64_t groups : {32ull, 1ull})
                        for (const uint64_t channels : {64ull, 128ull, 256ull, 320ull, 512ull, 640ull, 1280ull})
                            for (const uint64_t samples : {1ull, 2ull, 8ull, 32ull, 128ull})
                                batchRow(o, stream, dtype, size, channels, samples, groups);
            }
        }
        if (o.precompiled)
            listAgainstPrecompiled(o);
        else
            listWeakest(o);
        writeCsv(o);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_norm_sweep_benchmark: %s\n", e.what());
        return 1;
    }
}
