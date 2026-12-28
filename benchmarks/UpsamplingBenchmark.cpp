// thor_upsampling_benchmark: what an upsampling costs as Expression::upsample plans it and as Thor's upsampling kernels
// (UpsamplingKernels.h) launched by themselves, nearest and linear (bilinear, trilinear), each against what its bytes
// cost to move.
//
// A nearest upsampling of a channels-last [N, spatial..., C] tensor repeats input position floor(o * in / out) at
// output position o of an axis: by a whole factor, each input position factor times. By whole factors the expression is
// a broadcast (Utilities/Expression/GeneralFormLowering.h), to any other size its own stage on the kernels:
//
//   forward    whole factors: one fused stage, whose launch reads x through the broadcast and writes y
//   backward   whole factors: dy summed over each input position's repeats, one stage of Thor's reducer
//   merged     upsample(x) + lateral, a feature pyramid's top-down step, a U-Net decoder's skip. Whole factors: one
//              fused stage. Else two, the upsampling's and the add's, which a network makes one kernel (the last table)
//
// The kernels are one launch a pass at any output size: the forward a thread an output slot, the backward a thread an
// input slot that sums the dy of the outputs repeating it.
//
// The linear kernels (half-pixel centres) are one launch a pass too: the forward a thread an output slot, reading the
// 1 to 8 input slots around its coordinate; the backward a thread an input slot, gathering the dy of the outputs
// between the position before and the position after. Their traffic is the nearest passes', so the roof is the same.
//
// Beside each, a pointwise stage (x * 1.25, a JIT-emitted fused stage) of the same traffic: the "roof", what a kernel
// that only had to move the pass's bytes would take.
//
//   forward   reads x, writes y              roof: x + y
//   backward  reads dy, writes dx            roof: x + y
//   merged    reads x and lateral, writes y  roof: x + 2 y
//
// And the merge as two plans (the forward, then an add of two tensors of y's size), which is what a forward that could
// not be fused with its reader would cost.
//
// Cold memory, as thor_pooling_benchmark: each sample runs every candidate once a set, with enough sets that y spans
// at least 1 GiB, 64 sets at most (the RTX 5090's L2 is 96 MiB), candidates alternating within a sample. Reported: the
// median time a launch, the roof's, and roof / time ("of roof": 1.0 is a pass that costs what its bytes cost).
//
// Before timing, on the first example of set 0, against the definition on the host: each y (each output is its input,
// the same bits), each dx (each input's sum of the dy of its outputs), the merged y, and the linear y and dx (within
// float arithmetic and the type's rounding).
//
// At the end, every backward by whole factors as the reducer's sum against the same on the upsampling kernel, by which way
// the reducer takes (Reduction/Joined/JoinedPass.h: one joined pass, or a pass an axis): the rows to decide by which of
// the two a whole factor's backward should be. `--batch 1,2,4,16` runs every case at each, for the small launches, where
// the two differ if they do anywhere.
//
// And then the kernels where a network fuses them (NetworkKernelFusion), at sizes that are no whole multiple and, linear, at
// whole factors: a forward and the add of a lateral after it; a backward and a ReLU's gradient after it (dx where w > 0);
// for the nearest backward, which reads each dy once, a product before it (dy = a b) too, and both. "apart": each kernel by
// itself, what is between them written and read back; "fused": one kernel; against the roof of the bytes one kernel needs.
// `--fused-only` runs this table alone, `--no-fused` all but it. With --csv, in <file>.fused.csv.
//
//   thor_upsampling_benchmark [--dtypes bf16,fp32] [--batch 16,...] [--samples 21] [--cases substring] [--csv file]
//       [--fused-only] [--no-fused]

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/TensorOperations/DeepLearning/UpsamplingKernels.h"
#include "Utilities/TensorOperations/Reduction/Joined/JoinedPass.h"
#include "benchmarks/FusedKernelBenchmark.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct Options {
    std::vector<std::string> dtypes{"bf16", "fp32"};
    std::vector<uint64_t> batches{16};
    int samples = 21;
    std::string cases;
    std::string csv;
    bool alone = true, fused = true;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--dtypes") {
            o.dtypes.clear();
            std::stringstream ss(next());
            for (std::string item; std::getline(ss, item, ',');) {
                if (!item.empty()) o.dtypes.push_back(item);
            }
        } else if (arg == "--batch") {
            o.batches.clear();
            std::stringstream ss(next());
            for (std::string item; std::getline(ss, item, ',');) {
                if (!item.empty()) o.batches.push_back(std::stoull(item));
            }
        } else if (arg == "--samples") {
            o.samples = std::stoi(next());
        } else if (arg == "--cases") {
            o.cases = next();
        } else if (arg == "--csv") {
            o.csv = next();
        } else if (arg == "--fused-only") {
            o.alone = false;
        } else if (arg == "--no-fused") {
            o.fused = false;
        } else {
            throw std::invalid_argument("unknown argument " + arg);
        }
    }
    if (o.batches.empty() || std::count(o.batches.begin(), o.batches.end(), 0U) != 0) throw std::invalid_argument("--batch takes at least 1");
    if (o.samples < 3) throw std::invalid_argument("--samples takes at least 3");
    if (o.dtypes.empty()) throw std::invalid_argument("--dtypes takes at least one of bf16, fp32, fp16");
    return o;
}

DataType dtypeOf(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    throw std::invalid_argument("dtype must be fp32, bf16 or fp16: " + name);
}

// A nearest upsampling of a public model, and the map it runs on there: [spatial..., C] an example, `rank` spatial
// axes, outermost first. `factor` where every axis is upsampled by a whole one, and then `out` is in * factor; else
// `factor` is zeros and `out` the size it is upsampled to.
struct Case {
    const char* name;
    uint32_t rank;
    uint64_t in[3];
    uint64_t channels;
    uint64_t factor[3];
    uint64_t out[3] = {0, 0, 0};

    bool whole() const { return factor[0] != 0; }
    uint64_t outputOf(uint32_t a) const { return whole() ? in[a] * factor[a] : out[a]; }
};

const std::vector<Case>& cases() {
    static const std::vector<Case> all = {
        {"Diffusion U-Net up block: 2x, 16x16x1280", 2, {16, 16, 1}, 1280, {2, 2, 1}},
        {"Diffusion U-Net up block: 2x, 32x32x640", 2, {32, 32, 1}, 640, {2, 2, 1}},
        {"Feature pyramid top-down: 2x, 25x25x256", 2, {25, 25, 1}, 256, {2, 2, 1}},
        {"Feature pyramid top-down: 2x, 50x50x256", 2, {50, 50, 1}, 256, {2, 2, 1}},
        {"YOLO neck: 2x, 20x20x512", 2, {20, 20, 1}, 512, {2, 2, 1}},
        {"YOLO neck: 2x, 40x40x256", 2, {40, 40, 1}, 256, {2, 2, 1}},
        {"U-Net decoder: 2x, 28x28x512", 2, {28, 28, 1}, 512, {2, 2, 1}},
        {"U-Net decoder: 2x, 56x56x256", 2, {56, 56, 1}, 256, {2, 2, 1}},
        {"Super-resolution trunk: 2x, 64x64x64", 2, {64, 64, 1}, 64, {2, 2, 1}},
        {"Segmentation head: 4x, 28x28x256", 2, {28, 28, 1}, 256, {4, 4, 1}},
        // HRNet-W32's exchange into its first branch: each narrower map brought to 56x56x32.
        {"HRNet exchange: 2x, 28x28x32", 2, {28, 28, 1}, 32, {2, 2, 1}},
        {"HRNet exchange: 4x, 14x14x32", 2, {14, 14, 1}, 32, {4, 4, 1}},
        {"HRNet exchange: 8x, 7x7x32", 2, {7, 7, 1}, 32, {8, 8, 1}},
        {"1-d decoder: 2x, 4096x128", 1, {4096, 1, 1}, 128, {2, 1, 1}},
        {"3-d U-Net decoder: 2x, 8x28x28x128", 3, {8, 28, 28}, 128, {2, 2, 2}},
        {"Video decoder, space only: 1x2x2, 8x28x28x128", 3, {8, 28, 28}, 128, {1, 2, 2}},
        // To its lateral's size, which is no whole multiple (a feature pyramid on an 800x1333 image: 100x167, 50x84, 25x42).
        {"Feature pyramid to its lateral: 50x84x256 to 100x167", 2, {50, 84, 1}, 256, {0, 0, 0}, {100, 167, 1}},
        {"Feature pyramid to its lateral: 13x13x256 to 25x25", 2, {13, 13, 1}, 256, {0, 0, 0}, {25, 25, 1}},
        {"1-d to a length: 4096x128 to 6000", 1, {4096, 1, 1}, 128, {0, 0, 0}, {6000, 1, 1}},
        {"3-d to a size: 8x28x28x128 to 12x50x50", 3, {8, 28, 28}, 128, {0, 0, 0}, {12, 50, 50}},
    };
    return all;
}

float valueAt(const void* memory, uint64_t i, DataType dtype) {
    if (dtype == DataType::BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(memory)[i]);
    if (dtype == DataType::FP16) return __half2float(static_cast<const half*>(memory)[i]);
    return static_cast<const float*>(memory)[i];
}

// Sixteenths: in [-8, 8) (x, lateral), or in (0, 8] (dy, so its sums have no cancellation). Exact in every dtype here.
Tensor filledHostTensor(DataType dtype, const std::vector<uint64_t>& dims, uint32_t salt, bool positive) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    Tensor host(cpu, TensorDescriptor(dtype, dims));
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    uint32_t x = salt * 2654435761U + 12345U;
    for (uint64_t i = 0; i < n; ++i) {
        x = x * 1664525U + 1013904223U;
        const int32_t step = static_cast<int32_t>((x >> 8) % 256U);
        const float v = positive ? static_cast<float>(step % 128 + 1) / 16.0f : static_cast<float>(step - 128) / 16.0f;
        if (dtype == DataType::BF16) {
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(v);
        } else if (dtype == DataType::FP16) {
            host.getMemPtr<half>()[i] = __float2half_rn(v);
        } else {
            host.getMemPtr<float>()[i] = v;
        }
    }
    return host;
}

struct Candidate {
    std::string name;
    std::vector<std::function<void()>> launches;  // one a set
    std::vector<double> samplesUs;
    std::string refused;  // why it has no launches, where it has none
    std::string stages;   // of a plan: its stages' kinds

    bool runs() const { return !launches.empty(); }
    double median() {
        if (samplesUs.empty()) return 0.0;
        std::sort(samplesUs.begin(), samplesUs.end());
        return samplesUs[samplesUs.size() / 2];
    }
};

// The first example of a device tensor, on the host.
std::vector<uint8_t> firstExample(const Tensor& tensor, uint64_t exampleBytes, Stream& stream) {
    std::vector<uint8_t> host(exampleBytes);
    check(cudaMemcpyAsync(host.data(), tensor.getMemPtr(), exampleBytes, cudaMemcpyDeviceToHost, stream.getStream()), "copy an example to the host");
    stream.synchronize();
    return host;
}

// x upsampled as the row has it: by its factors, or to its size.
Expression upsampled(const Expression& x, const Case& c) {
    if (c.whole()) return x.upsample(std::vector<uint64_t>(c.factor, c.factor + c.rank));
    return x.upsampleTo(std::vector<uint64_t>(c.out, c.out + c.rank));
}

std::string stagesOf(const StampedExecutionPlan& plan) {
    std::string names;
    for (const std::string& name : plan.stageKindNames()) names += (names.empty() ? "" : " + ") + name;
    return names;
}

// The reducer's way over a whole factor's gradient of `movedBytes`: the planner's rule on what the first of a pass an axis
// would leave, FP32 with the largest factor gone.
const char* reducerWay(const Case& c, uint64_t outputElements, uint64_t movedBytes) {
    uint64_t runs = 0, product = 1, largest = 1;
    for (uint32_t a = 0; a < c.rank; ++a) {
        runs += c.factor[a] > 1;
        product *= c.factor[a];
        largest = std::max(largest, c.factor[a]);
    }
    if (runs < 2) return "one pass";
    return ReductionInternal::Joined::joinedIsFaster(product, movedBytes, outputElements / largest * 4) ? "joined" : "a pass an axis";
}

// A whole factor's backward both ways.
struct BackwardRow {
    std::string name;
    double reducerUs, kernelUs;
    const char* way;
};

void runCase(const Options& o,
             uint64_t batch,
             const Case& c,
             const std::string& dtypeName,
             Stream& stream,
             std::FILE* csv,
             std::vector<BackwardRow>& backwards) {
    const DataType dtype = dtypeOf(dtypeName);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    const uint64_t elementBytes = static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));

    std::vector<uint64_t> xDims{batch}, yDims{batch};
    uint64_t xExample = c.channels, yExample = c.channels;
    std::string outName;
    for (uint32_t a = 0; a < c.rank; ++a) {
        xDims.push_back(c.in[a]);
        yDims.push_back(c.outputOf(a));
        xExample *= c.in[a];
        yExample *= c.outputOf(a);
        outName += (a == 0 ? "" : "x") + std::to_string(c.outputOf(a));
    }
    xDims.push_back(c.channels);
    yDims.push_back(c.channels);
    const uint64_t xElements = batch * xExample, yElements = batch * yExample;
    const uint64_t xBytes = xElements * elementBytes, yBytes = yElements * elementBytes;
    const uint64_t sets = std::clamp<uint64_t>((1ULL << 30) / yBytes + 1, 2, 64);

    // The roofs: x * 1.25 over as many elements as read and written are the pass's traffic.
    const uint64_t passRoofElements = (xElements + yElements) / 2;
    const uint64_t mergeRoofElements = (xElements + 2 * yElements) / 2;
    const Expression in = Expression::input("x", dtype, dtype);
    const Expression side = Expression::input("lateral", dtype, dtype);
    FusedEquation move = FusedEquation::compile(Expression::outputs({{"y", (in * Expression(1.25)).withOutputDType(dtype)}}).physicalOutputs(), 0);

    const Tensor xHost = filledHostTensor(dtype, xDims, 1, false);
    const Tensor dyHost = filledHostTensor(dtype, yDims, 2, true);
    const Tensor lateralHost = filledHostTensor(dtype, yDims, 3, false);
    std::vector<Tensor> xs, ys, dys, dxs, laterals, mergedYs, addedYs, kernelYs, kernelDxs, linearYs, linearDxs, roofIn, roofOut;
    std::vector<std::unique_ptr<StampedExecutionPlan>> plans;
    Candidate passRoof{"pass roof"}, mergeRoof{"merge roof"}, forward{"forward"}, backward{"backward"}, merged{"merged"}, add{"add"};
    Candidate kernelForward{"kernel forward"}, kernelBackward{"kernel backward"};
    Candidate linearForward{"linear forward"}, linearBackward{"linear backward"};
    const std::unordered_map<std::string, TensorScalarBinding> none;
    const auto keep = [&](StampedExecutionPlan&& plan) {
        plans.push_back(std::make_unique<StampedExecutionPlan>(std::move(plan)));
        return plans.back().get();
    };

    for (uint64_t set = 0; set < sets; ++set) {
        xs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
        ys.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        dys.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        dxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
        laterals.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        mergedYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        addedYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        kernelYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        kernelDxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
        linearYs.emplace_back(gpu, TensorDescriptor(dtype, yDims));
        linearDxs.emplace_back(gpu, TensorDescriptor(dtype, xDims));
        xs.back().copyFromAsync(xHost, stream);
        dys.back().copyFromAsync(dyHost, stream);
        laterals.back().copyFromAsync(lateralHost, stream);
        const auto roof = [&](uint64_t elements, Candidate& candidate) {
            roofIn.emplace_back(gpu, TensorDescriptor(dtype, {elements}));
            roofOut.emplace_back(gpu, TensorDescriptor(dtype, {elements}));
            check(cudaMemsetAsync(roofIn.back().getMemPtr(), 0, elements * elementBytes, stream.getStream()), "clear a roof input");
            const std::unordered_map<std::string, Tensor> inputs{{"x", roofIn.back()}};
            StampedExecutionPlan* const plan = keep(move.stamp(inputs, stream, none, {{"y", roofOut.back()}}));
            candidate.launches.push_back([plan]() { plan->run(); });
        };
        roof(passRoofElements, passRoof);
        roof(mergeRoofElements, mergeRoof);
    }

    // Thor's upsampling kernels: one launch a pass, at any output size.
    std::unique_ptr<UpsamplingForwardKernel> forwardKernel, linearForwardKernel;
    std::unique_ptr<UpsamplingBackwardKernel> backwardKernel, linearBackwardKernel;
    UpsamplingShape shape;
    shape.setDTypes(dtype);
    shape.batch = batch;
    shape.channels = c.channels;
    shape.rank = c.rank;
    for (uint32_t a = 0; a < c.rank; ++a) {
        shape.input[a] = c.in[a];
        shape.output[a] = c.outputOf(a);
    }
    try {
        forwardKernel = std::make_unique<UpsamplingForwardKernel>(shape, 0);
        backwardKernel = std::make_unique<UpsamplingBackwardKernel>(shape, 0);
        for (uint64_t set = 0; set < sets; ++set) {
            kernelForward.launches.push_back([&, set]() { forwardKernel->launch(xs[set], kernelYs[set], stream); });
            kernelBackward.launches.push_back([&, set]() { backwardKernel->launch(dys[set], kernelDxs[set], stream); });
        }
    } catch (const std::exception& e) {
        kernelForward.refused = kernelBackward.refused = e.what();
        kernelForward.launches.clear();
        kernelBackward.launches.clear();
    }
    try {
        UpsamplingShape linear = shape;
        linear.kind = UpsamplingKind::Linear;
        linearForwardKernel = std::make_unique<UpsamplingForwardKernel>(linear, 0);
        linearBackwardKernel = std::make_unique<UpsamplingBackwardKernel>(linear, 0);
        for (uint64_t set = 0; set < sets; ++set) {
            linearForward.launches.push_back([&, set]() { linearForwardKernel->launch(xs[set], linearYs[set], stream); });
            linearBackward.launches.push_back([&, set]() { linearBackwardKernel->launch(dys[set], linearDxs[set], stream); });
        }
    } catch (const std::exception& e) {
        linearForward.refused = linearBackward.refused = e.what();
        linearForward.launches.clear();
        linearBackward.launches.clear();
    }

    // Each form compiled and stamped apart, so that one the tree refuses costs this row its figures and nothing else.
    std::unique_ptr<FusedEquation> up, upBackward, upMerged, sum;
    try {
        up = std::make_unique<FusedEquation>(
            FusedEquation::compile(Expression::outputs({{"y", upsampled(in, c).withOutputDType(dtype)}}).physicalOutputs(), 0));
        for (uint64_t set = 0; set < sets; ++set) {
            const std::unordered_map<std::string, Tensor> inputs{{"x", xs[set]}};
            StampedExecutionPlan* const plan = keep(up->stamp(inputs, stream, none, {{"y", ys[set]}}));
            forward.stages = stagesOf(*plan);
            forward.launches.push_back([plan]() { plan->run(); });
        }
    } catch (const std::exception& e) {
        forward.refused = e.what();
        forward.launches.clear();
    }
    if (forward.runs()) {
        try {
            upBackward = std::make_unique<FusedEquation>(up->compileBackward({"x"}, "dy"));
            if (upBackward->requiresForwardExecutionForBackward()) throw std::runtime_error("the backward asks for its forward");
            for (uint64_t set = 0; set < sets; ++set) {
                const std::unordered_map<std::string, Tensor> inputs{{"x", xs[set]}, {"dy", dys[set]}};
                StampedExecutionPlan* const plan = keep(upBackward->stamp(inputs, stream, none, {{"x_grad", dxs[set]}}));
                backward.stages = stagesOf(*plan);
                backward.launches.push_back([plan]() { plan->run(); });
            }
        } catch (const std::exception& e) {
            backward.refused = e.what();
            backward.launches.clear();
        }
    } else {
        backward.refused = "no forward";
    }
    try {
        upMerged = std::make_unique<FusedEquation>(
            FusedEquation::compile(Expression::outputs({{"y", (upsampled(in, c) + side).withOutputDType(dtype)}}).physicalOutputs(), 0));
        for (uint64_t set = 0; set < sets; ++set) {
            const std::unordered_map<std::string, Tensor> inputs{{"x", xs[set]}, {"lateral", laterals[set]}};
            StampedExecutionPlan* const plan = keep(upMerged->stamp(inputs, stream, none, {{"y", mergedYs[set]}}));
            merged.stages = stagesOf(*plan);
            merged.launches.push_back([plan]() { plan->run(); });
        }
    } catch (const std::exception& e) {
        merged.refused = e.what();
        merged.launches.clear();
    }
    try {
        // The second of two stages: the upsampled tensor and the lateral, added.
        sum = std::make_unique<FusedEquation>(FusedEquation::compile(Expression::outputs({{"y", (in + side).withOutputDType(dtype)}}).physicalOutputs(), 0));
        for (uint64_t set = 0; set < sets; ++set) {
            const std::unordered_map<std::string, Tensor> inputs{{"x", ys[set]}, {"lateral", laterals[set]}};
            StampedExecutionPlan* const plan = keep(sum->stamp(inputs, stream, none, {{"y", addedYs[set]}}));
            add.launches.push_back([plan]() { plan->run(); });
        }
    } catch (const std::exception& e) {
        add.refused = e.what();
        add.launches.clear();
    }
    stream.synchronize();

    // Set 0's first example against the definition: output position o of an axis repeats input position
    // floor(o * in / out).
    const double rounding = dtype == DataType::FP32 ? 1e-5 : 1.0 / 64.0;
    const uint64_t out0 = c.outputOf(0), out1 = c.rank > 1 ? c.outputOf(1) : 1, out2 = c.rank > 2 ? c.outputOf(2) : 1;
    const auto inputOf = [&](uint64_t o0, uint64_t o1, uint64_t o2) {
        return ((o0 * c.in[0] / out0) * c.in[1] + o1 * c.in[1] / out1) * c.in[2] + o2 * c.in[2] / out2;
    };
    // How many pixels of a y are not the bits of the input they repeat.
    const auto yDiffering = [&](const Tensor& y) {
        const std::vector<uint8_t> x0 = firstExample(xs[0], xExample * elementBytes, stream);
        const std::vector<uint8_t> y0 = firstExample(y, yExample * elementBytes, stream);
        uint64_t differ = 0;
        for (uint64_t o0 = 0; o0 < out0; ++o0) {
            for (uint64_t o1 = 0; o1 < out1; ++o1) {
                for (uint64_t o2 = 0; o2 < out2; ++o2) {
                    const uint64_t to = ((o0 * out1 + o1) * out2 + o2) * c.channels, from = inputOf(o0, o1, o2) * c.channels;
                    differ += std::memcmp(y0.data() + to * elementBytes, x0.data() + from * elementBytes, c.channels * elementBytes) != 0;
                }
            }
        }
        return differ;
    };
    // How many elements of a dx are not the sum of the dy of the outputs that repeat them.
    const auto dxDiffering = [&](const Tensor& dx) {
        const std::vector<uint8_t> dx0 = firstExample(dx, xExample * elementBytes, stream);
        std::vector<double> sums(xExample, 0.0);
        for (uint64_t o0 = 0; o0 < out0; ++o0) {
            for (uint64_t o1 = 0; o1 < out1; ++o1) {
                for (uint64_t o2 = 0; o2 < out2; ++o2) {
                    const uint64_t from = ((o0 * out1 + o1) * out2 + o2) * c.channels, to = inputOf(o0, o1, o2) * c.channels;
                    for (uint64_t ch = 0; ch < c.channels; ++ch) sums[to + ch] += valueAt(dyHost.getMemPtr(), from + ch, dtype);
                }
            }
        }
        uint64_t differ = 0;
        for (uint64_t i = 0; i < xExample; ++i) {
            differ += !(std::fabs(valueAt(dx0.data(), i, dtype) - sums[i]) <= rounding * (1.0 + std::fabs(sums[i])));
        }
        return differ;
    };
    // The linear passes of the first example, from the definition in doubles: an output's coordinate along an axis is
    // max(0, (o + 0.5) * in / out - 0.5), and it is the two positions around it by how near each is. Beside each
    // element, the sizes of the values it sums: a weight is a float, so a term is right to about 1e-7 of its value.
    const auto linearDiffering = [&](const Tensor& y, const Tensor& dx, uint64_t& yDiffer, uint64_t& dxDiffer) {
        const std::vector<uint8_t> x0 = firstExample(xs[0], xExample * elementBytes, stream);
        const std::vector<uint8_t> y0 = firstExample(y, yExample * elementBytes, stream);
        const std::vector<uint8_t> dx0 = firstExample(dx, xExample * elementBytes, stream);
        const double typeRounding = dtype == DataType::FP32 ? 0.0 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 1.0 / 128.0;
        const auto close = [&](double got, double want, double sizes) {
            return std::fabs(got - want) <= typeRounding * std::fabs(want) + 2.0e-6 * (sizes + 1.0e-3);
        };
        struct Taps {
            uint64_t lower, upper;
            double upperWeight;
        };
        const auto tapsOf = [](uint64_t at, uint64_t in, uint64_t out) {
            const double coordinate = std::max(0.0, (static_cast<double>(at) + 0.5) * static_cast<double>(in) / static_cast<double>(out) - 0.5);
            const uint64_t lower = std::min<uint64_t>(static_cast<uint64_t>(std::floor(coordinate)), in - 1);
            return Taps{lower, lower + 1 < in ? lower + 1 : lower, coordinate - static_cast<double>(lower)};
        };
        std::vector<double> sums(xExample, 0.0), sumSizes(xExample, 0.0), want(c.channels), wantSizes(c.channels);
        for (uint64_t o0 = 0; o0 < out0; ++o0) {
            for (uint64_t o1 = 0; o1 < out1; ++o1) {
                for (uint64_t o2 = 0; o2 < out2; ++o2) {
                    const Taps taps[3] = {tapsOf(o0, c.in[0], out0), tapsOf(o1, c.in[1], out1), tapsOf(o2, c.in[2], out2)};
                    const uint64_t to = ((o0 * out1 + o1) * out2 + o2) * c.channels;
                    std::fill(want.begin(), want.end(), 0.0);
                    std::fill(wantSizes.begin(), wantSizes.end(), 0.0);
                    for (uint32_t corner = 0; corner < 8; ++corner) {
                        double weight = 1.0;
                        uint64_t at[3];
                        for (uint32_t a = 0; a < 3; ++a) {
                            const bool upper = ((corner >> (2 - a)) & 1u) != 0;
                            weight *= upper ? taps[a].upperWeight : 1.0 - taps[a].upperWeight;
                            at[a] = upper ? taps[a].upper : taps[a].lower;
                        }
                        if (weight == 0.0) continue;
                        const uint64_t from = ((at[0] * c.in[1] + at[1]) * c.in[2] + at[2]) * c.channels;
                        for (uint64_t ch = 0; ch < c.channels; ++ch) {
                            const double value = valueAt(x0.data(), from + ch, dtype), gradient = valueAt(dyHost.getMemPtr(), to + ch, dtype);
                            want[ch] += weight * value;
                            wantSizes[ch] += std::fabs(value);
                            sums[from + ch] += weight * gradient;
                            sumSizes[from + ch] += std::fabs(gradient);
                        }
                    }
                    for (uint64_t ch = 0; ch < c.channels; ++ch) yDiffer += !close(valueAt(y0.data(), to + ch, dtype), want[ch], wantSizes[ch]);
                }
            }
        }
        for (uint64_t i = 0; i < xExample; ++i) dxDiffer += !close(valueAt(dx0.data(), i, dtype), sums[i], sumSizes[i]);
    };
    uint64_t yDiffers = 0, dxDiffers = 0, mergedDiffers = 0, kernelYDiffers = 0, kernelDxDiffers = 0, linearYDiffers = 0, linearDxDiffers = 0;
    if (linearForward.runs()) {
        linearForward.launches[0]();
        linearBackward.launches[0]();
        linearDiffering(linearYs[0], linearDxs[0], linearYDiffers, linearDxDiffers);
    }
    if (forward.runs()) {
        forward.launches[0]();
        yDiffers = yDiffering(ys[0]);
    }
    if (backward.runs()) {
        backward.launches[0]();
        dxDiffers = dxDiffering(dxs[0]);
    }
    if (kernelForward.runs()) {
        kernelForward.launches[0]();
        kernelYDiffers = yDiffering(kernelYs[0]);
        kernelBackward.launches[0]();
        kernelDxDiffers = dxDiffering(kernelDxs[0]);
    }
    if (merged.runs()) {
        merged.launches[0]();
        const std::vector<uint8_t> merged0 = firstExample(mergedYs[0], yExample * elementBytes, stream);
        for (uint64_t o0 = 0; o0 < out0; ++o0) {
            for (uint64_t o1 = 0; o1 < out1; ++o1) {
                for (uint64_t o2 = 0; o2 < out2; ++o2) {
                    const uint64_t to = ((o0 * out1 + o1) * out2 + o2) * c.channels, from = inputOf(o0, o1, o2) * c.channels;
                    for (uint64_t ch = 0; ch < c.channels; ++ch) {
                        const double want = static_cast<double>(valueAt(xHost.getMemPtr(), from + ch, dtype)) +
                                            static_cast<double>(valueAt(lateralHost.getMemPtr(), to + ch, dtype));
                        mergedDiffers += !(std::fabs(valueAt(merged0.data(), to + ch, dtype) - want) <= rounding * (1.0 + std::fabs(want)));
                    }
                }
            }
        }
    }

    std::vector<Candidate*> candidates{&passRoof, &mergeRoof};
    for (Candidate* candidate : {&forward, &backward, &merged, &add, &kernelForward, &kernelBackward, &linearForward, &linearBackward}) {
        if (candidate->runs()) candidates.push_back(candidate);
    }
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "create event");
    check(cudaEventCreate(&stop), "create event");
    for (Candidate* candidate : candidates) {
        for (auto& launch : candidate->launches) launch();  // loads each kernel and touches every tensor
    }
    stream.synchronize();
    for (int sample = 0; sample < o.samples + 2; ++sample) {
        for (Candidate* candidate : candidates) {
            check(cudaEventRecord(start, stream.getStream()), "record start");
            for (auto& launch : candidate->launches) launch();
            check(cudaEventRecord(stop, stream.getStream()), "record stop");
            check(cudaEventSynchronize(stop), "sync stop");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            if (sample >= 2) candidate->samplesUs.push_back(1000.0 * ms / static_cast<double>(sets));
        }
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);

    const double passRoofUs = passRoof.median(), mergeRoofUs = mergeRoof.median();
    const double forwardUs = forward.median(), backwardUs = backward.median(), mergedUs = merged.median(), addUs = add.median();
    const double kernelForwardUs = kernelForward.median(), kernelBackwardUs = kernelBackward.median();
    const double linearForwardUs = linearForward.median(), linearBackwardUs = linearBackward.median();
    std::printf("%-48s %-4s %-9s out, sets %-2llu | pass roof %9.2f us, merge roof %9.2f us\n", c.name, dtypeName.c_str(), outName.c_str(),
                static_cast<unsigned long long>(sets), passRoofUs, mergeRoofUs);
    const double trafficGb = static_cast<double>(xBytes + yBytes) / 1e3;
    if (kernelForward.runs()) {
        std::printf("    kernel forward:              %9.2f us, of roof %5.2f, %7.1f GB/s | against the definition: y differs at %llu\n",
                    kernelForwardUs, passRoofUs / kernelForwardUs, trafficGb / kernelForwardUs, static_cast<unsigned long long>(kernelYDiffers));
        std::printf("    kernel backward:             %9.2f us, of roof %5.2f, %7.1f GB/s | against the definition: dx differs at %llu\n",
                    kernelBackwardUs, passRoofUs / kernelBackwardUs, trafficGb / kernelBackwardUs, static_cast<unsigned long long>(kernelDxDiffers));
    } else {
        std::printf("    kernels: not run (%s)\n", kernelForward.refused.c_str());
    }
    if (forward.runs()) {
        std::printf("    forward:                     %9.2f us, of roof %5.2f, %7.1f GB/s | against the definition: y differs at %llu | %s\n", forwardUs,
                    passRoofUs / forwardUs, trafficGb / forwardUs, static_cast<unsigned long long>(yDiffers), forward.stages.c_str());
    } else {
        std::printf("    forward: not run (%s)\n", forward.refused.c_str());
    }
    if (backward.runs()) {
        std::printf("    backward:                    %9.2f us, of roof %5.2f, %7.1f GB/s | against the definition: dx differs at %llu | %s\n", backwardUs,
                    passRoofUs / backwardUs, trafficGb / backwardUs, static_cast<unsigned long long>(dxDiffers), backward.stages.c_str());
    } else {
        std::printf("    backward: not run (%s)\n", backward.refused.c_str());
    }
    if (backward.runs() && kernelBackward.runs()) {
        std::printf("    the expression / the kernel: forward %5.2f, backward %5.2f\n", forwardUs / kernelForwardUs, backwardUs / kernelBackwardUs);
        if (c.whole()) {
            const char* const way = reducerWay(c, yElements, xBytes + yBytes);
            std::printf("    the reducer's way: %s\n", way);
            backwards.push_back({std::string(c.name) + ", " + dtypeName + ", batch " + std::to_string(batch), backwardUs, kernelBackwardUs, way});
        }
        std::printf("    a step (the expression):     %9.2f us, of roof %5.2f\n", forwardUs + backwardUs, 2.0 * passRoofUs / (forwardUs + backwardUs));
    }
    if (merged.runs()) {
        std::printf("    upsample + lateral:          %9.2f us, of roof %5.2f | against the definition: y differs at %llu | %s\n", mergedUs,
                    mergeRoofUs / mergedUs, static_cast<unsigned long long>(mergedDiffers), merged.stages.c_str());
        if (forward.runs() && add.runs()) {
            std::printf("    the same as two plans:       %9.2f us (forward %.2f + add %.2f), two plans / one %5.2f\n", forwardUs + addUs, forwardUs, addUs,
                        (forwardUs + addUs) / mergedUs);
        }
    } else {
        std::printf("    upsample + lateral: not run (%s)\n", merged.refused.c_str());
    }
    if (!add.runs()) std::printf("    add: not run (%s)\n", add.refused.c_str());
    if (linearForward.runs()) {
        std::printf("    linear forward:              %9.2f us, of roof %5.2f, %7.1f GB/s | against the definition: y differs at %llu\n",
                    linearForwardUs, passRoofUs / linearForwardUs, trafficGb / linearForwardUs, static_cast<unsigned long long>(linearYDiffers));
        std::printf("    linear backward:             %9.2f us, of roof %5.2f, %7.1f GB/s | against the definition: dx differs at %llu\n",
                    linearBackwardUs, passRoofUs / linearBackwardUs, trafficGb / linearBackwardUs, static_cast<unsigned long long>(linearDxDiffers));
        std::printf("    a step (linear):             %9.2f us, of roof %5.2f\n", linearForwardUs + linearBackwardUs,
                    2.0 * passRoofUs / (linearForwardUs + linearBackwardUs));
    } else {
        std::printf("    linear kernels: not run (%s)\n", linearForward.refused.c_str());
    }
    std::fflush(stdout);
    if (csv != nullptr) {
        const auto ull = [](uint64_t value) { return static_cast<unsigned long long>(value); };
        std::fprintf(csv,
                     "\"%s\",%s,%llu,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%llu,%llu,%llu,%llu,"
                     "%.3f,%.3f,%llu,%llu\n",
                     c.name, dtypeName.c_str(), ull(batch), c.rank, ull(c.in[0]), ull(c.in[1]), ull(c.in[2]), ull(c.channels), ull(out0), ull(out1),
                     ull(out2), ull(sets), passRoofUs, mergeRoofUs, forwardUs, backwardUs, mergedUs, addUs, kernelForwardUs, kernelBackwardUs,
                     ull(yDiffers), ull(dxDiffers), ull(mergedDiffers), ull(kernelYDiffers), ull(kernelDxDiffers), linearForwardUs, linearBackwardUs,
                     ull(linearYDiffers), ull(linearDxDiffers));
        std::fflush(csv);
    }

    plans.clear();
    stream.synchronize();
}

// The reducer's time over the kernel's, by the way the reducer takes, and each row where either is 5% behind.
void printBackwards(std::vector<BackwardRow> rows) {
    const auto ratio = [](const BackwardRow& row) { return row.reducerUs / row.kernelUs; };
    std::sort(rows.begin(), rows.end(), [&](const BackwardRow& a, const BackwardRow& b) { return ratio(a) < ratio(b); });
    std::printf("\nWhole factors' backward, the reducer's time / the upsampling kernel's:\n");
    for (const std::string way : {"one pass", "joined", "a pass an axis"}) {
        std::vector<double> ratios;
        for (const BackwardRow& row : rows) {
            if (row.way == way) ratios.push_back(ratio(row));
        }
        if (ratios.empty()) continue;
        std::printf("    %-15s %3zu rows: %.2f to %.2f, median %.2f\n", way.c_str(), ratios.size(), ratios.front(), ratios.back(), ratios[ratios.size() / 2]);
    }
    for (const BackwardRow& row : rows) {
        if (ratio(row) > 0.95 && ratio(row) < 1.05) continue;
        std::printf("    %5.2f  reducer %8.2f us, kernel %8.2f us  %-15s %s\n", ratio(row), row.reducerUs, row.kernelUs, row.way, row.name.c_str());
    }
}

// ---- the kernels fused with their neighbours ----

// What is with the upsampling kernel in a row of the table.
struct Neighbours {
    const char* what;
    UpsamplingKind kind;
    bool backward, before, after;
};
constexpr Neighbours kNeighbours[] = {
    {"nearest forward + add", UpsamplingKind::Nearest, false, false, true},  {"nearest backward + gate", UpsamplingKind::Nearest, true, false, true},
    {"product + nearest backward", UpsamplingKind::Nearest, true, true, false}, {"product + nearest backward + gate", UpsamplingKind::Nearest, true, true, true},
    {"linear forward + add", UpsamplingKind::Linear, false, false, true},    {"linear backward + gate", UpsamplingKind::Linear, true, false, true},
};

FusedKernelBenchmark::Row runFused(const Options& o, uint64_t batch, const Case& c, DataType dtype, const Neighbours& with, Stream& stream) {
    using FusedKernelBenchmark::pointwise;
    UpsamplingShape shape;
    shape.kind = with.kind;
    shape.setDTypes(dtype);
    shape.batch = batch;
    shape.channels = c.channels;
    shape.rank = c.rank;
    for (uint32_t a = 0; a < c.rank; ++a) {
        shape.input[a] = c.in[a];
        shape.output[a] = c.outputOf(a);
    }
    const uint64_t read = with.backward ? upsamplingOutputElements(shape) : upsamplingInputElements(shape);
    const uint64_t written = with.backward ? upsamplingInputElements(shape) : upsamplingOutputElements(shape);
    std::vector<FusableKernel> sequence;
    if (with.before) sequence.push_back(pointwise("product", "{m} = {a} * {b};", {"a", "b"}, "m", dtype, read));
    sequence.push_back(with.backward ? UpsamplingBackwardKernel::fusable(shape, "m", "s") : UpsamplingForwardKernel::fusable(shape, "m", "s"));
    if (with.after) sequence.push_back(with.backward ? pointwise("gate", "{z} = {w} > 0.0f ? {s} : 0.0f;", {"s", "w"}, "z", dtype, written) : pointwise("add", "{z} = {s} + {w};", {"s", "w"}, "z", dtype, written));
    const uint64_t needed = (read * (with.before ? 2 : 1) + written * (with.after ? 2 : 1)) * static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
    return FusedKernelBenchmark::run(sequence, with.before ? 1 : 0, needed, dtype, o.samples, stream);
}

void runFusedTable(const Options& o, Stream& stream) {
    std::FILE* const csv = o.csv.empty() ? nullptr : std::fopen((o.csv + ".fused.csv").c_str(), "w");
    FusedKernelBenchmark::printHeader(csv);
    const uint64_t batch = o.batches.back();
    for (const std::string& dtype : o.dtypes) {
        for (const Case& c : cases()) {
            const std::string name = c.name;
            if (!o.cases.empty() && name.find(o.cases) == std::string::npos) continue;
            const bool ofWhole = name == "U-Net decoder: 2x, 56x56x256" || name == "Segmentation head: 4x, 28x28x256" || name == "3-d U-Net decoder: 2x, 8x28x28x128";
            for (const Neighbours& with : kNeighbours) {
                if (c.whole() && (!ofWhole || with.kind == UpsamplingKind::Nearest)) continue;  // a broadcast and a sum there
                try {
                    FusedKernelBenchmark::print(runFused(o, batch, c, dtypeOf(dtype), with, stream), dtype, c.name, batch, with.what, csv);
                } catch (const std::exception& e) {
                    std::printf("%-5s %-52s %-34s not run: %s\n", dtype.c_str(), c.name, with.what, e.what());
                }
            }
        }
    }
    if (csv != nullptr) std::fclose(csv);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        ScopedGpu scopedGpu(0);
        Stream stream(0);
        if (!o.alone) {
            if (o.fused) runFusedTable(o, stream);
            return 0;
        }
        std::FILE* csv = nullptr;
        if (!o.csv.empty()) {
            csv = std::fopen(o.csv.c_str(), "w");
            if (csv == nullptr) throw std::runtime_error("cannot write " + o.csv);
            std::fprintf(csv, "case,dtype,batch,rank,in0,in1,in2,channels,out0,out1,out2,sets,pass_roof_us,merge_roof_us,forward_us,backward_us,"
                              "merged_us,add_us,kernel_forward_us,kernel_backward_us,y_differs,dx_differs,merged_y_differs,kernel_y_differs,"
                              "kernel_dx_differs,linear_forward_us,linear_backward_us,linear_y_differs,linear_dx_differs\n");
        }
        std::printf("thor_upsampling_benchmark: Expression::upsample as it is planned, and Thor's upsampling kernels, nearest and linear, by "
                    "themselves, median of %d samples\n",
                    o.samples);
        std::vector<BackwardRow> backwards;
        for (const uint64_t batch : o.batches) {
            for (const std::string& dtype : o.dtypes) {
                for (const Case& c : cases()) {
                    if (!o.cases.empty() && std::string(c.name).find(o.cases) == std::string::npos) continue;
                    std::printf("batch %llu: ", static_cast<unsigned long long>(batch));
                    runCase(o, batch, c, dtype, stream, csv, backwards);
                }
            }
        }
        printBackwards(std::move(backwards));
        if (csv != nullptr) std::fclose(csv);
        if (o.fused) runFusedTable(o, stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_upsampling_benchmark: %s\n", e.what());
        return 1;
    }
}
