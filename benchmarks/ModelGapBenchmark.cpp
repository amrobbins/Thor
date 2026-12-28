// thor_model_gap_benchmark: where the convolutional layers of public models are off what the GPU could do, ranked.
//
// The models are PublicModels.h's, walked from their published definitions: every different layer of a model with how often
// it runs. Each layer is placed by itself in a small network, as thor_conv_production_benchmark places them (rivets on both
// sides, so a layer computes dX as it does inside a model), and its own plans are timed cold as its network runs them: on the
// engine, with the fusing and with the choices a placement makes (PlanRotationTiming.h). Measures only.
//
//   inference   the forward of an inference placement. A convolution that a BatchNorm follows has it folded in, as a
//               placement folds it: it runs with a bias and the activation behind the normalization, and the
//               normalization itself costs nothing. A transposed convolution does not fold: it runs bare, and the
//               BatchNorm ("unfolded") is a row at inference too, whose roof is 0, for folding would leave nothing of it
//   training    the forward and the backward (dX, dW, dBias and SGD's update where it is in the plan) of a training
//               placement. There that convolution runs bare, and the BatchNorm is a row of its own
//   norms       BatchNorm, GroupNorm and InstanceNorm: Thor's kernels launched on tensors of the row's size, without the
//               activation that a network fuses into them (it moves no bytes). LayerNorm: its layer
//
// roof: the least time a pass could take on this GPU: the larger of its arithmetic at the rate of a large GEMM of the
// type, and a device copy that moves its bytes (both measured at the start). A pass's bytes:
//   forward     x, the weights, y. A training forward also writes what the backward needs and y does not tell: the sums
//               in front of a GELU or a swish, the places of a maximum whose windows overlap. A BatchNorm's, GroupNorm's
//               or InstanceNorm's reads x twice where it takes statistics
//   backward    a convolution: x, dY, dX, the weights and their gradient, and what its activation's gradient reads. A pooling:
//               dY, dX, and the places (or x, where windows tile the map). An upsampling: dY and dX. A LayerNorm: x, dY, dX; the
//               other norms read x and dY twice
// Direct kernels cannot reach the arithmetic side, which is tensor cores'. So a row's gap is the most there is to win, not a
// promise.
//
// What it prints:
//   a line a row as it is timed: the times and roofs of its passes, us
//   models     each model's sum over its layers, count x time and count x roof, and the share of each kind of layer
//   gaps       every pass of every row by what its gap, count x (time - roof), is of its model's time in that mode; a row that
//              several models have adds up. The --top largest, inference and training apart
// What no row has (PublicModels.h): activations that are layers of their own, sums, concatenations, attention. So the sums are
// not a model's whole time.
//
// --csv: a line for each model, row and pass, so that the lists can be made again otherwise, with the plans cuDNN's stages were
// given: two runs that differ on a row differ there where the choice did. contest: what the layer's own contest read when it was placed
// (ConvNdLayerContest.h), where it ran one: its first engine's forward and backward and its second's, us, on an x (or dY) that has just
// been written, which a row's times are not. A row that fails is named, and the exit code is 1.
//
//   thor_model_gap_benchmark [--models=resnet50,...] [--dtypes=bf16] [--modes=infer,train] [--layers=<text in the row's name>]
//       [--samples=5] [--interval-us=1000] [--max-instances=24] [--top=40] [--csv=FILE] [--list]
//       [--forms [--passes=forward,dX,dW] [--behind=nothing,identity,zeros,relu] [--kernels=listed,any-size] [--exchanged] [--slices]
//        [--strided] [--gemms] [--fp32-out]]
//       [--pieces=1,2,4,8,16]
// --layers takes several texts: a row that has one of them is timed.
// --forms places nothing either: every selected convolution that is not depthwise, each of its passes alone in cuDNN and in every
// other form that it can take there, against the pass's roof (ConvolutionFormTiming.h). --csv is then of the forms. --behind (nothing,
// unless it is given) puts a step behind each forward as well: an identity, a bias of zeros, or that and a ReLU. --kernels=any-size
// marks the graph as of any size, for which cuDNN lists other plans. Behind each time is its engine; --csv has every engine's. cuDNN
// can end the process at a graph it does not run, so each time is written as it is known, and --passes=dW apart from the others keeps
// theirs. --exchanged adds the filter gradient as a forward whose channels are the examples (ConvolutionForms.h) to dW's; behind
// it is what a copy of x and dY takes, which it needs in another order. --slices adds to a rank 3 one's dW, at stride 1 in the depth,
// the sum of its depth taps' (a rank 2 filter gradient each, on x and dY where they lie: every slice of dY against the one of x that
// many further on, slices as examples), without what the ends of the depth would take. --strided adds to dX's at a stride the forward
// over dY that computes it (ConvolutionFormTiming.h); behind it is what the permutation of its output into dX takes. --gemms adds to a
// rank 1 one's dW a GEMM a tap and example on x and dY where they lie. --fp32-out times every way of 16-bit operands once
// more with what the pass writes in FP32 (the roof is not of it). A transposed convolution's row is of the convolution whose input
// gradient it is: its forward is under dX, and its input gradient under forward.
// --pieces places nothing either: the transposed convolutions among the rows whose filter is their stride, as GEMMs a piece of their
// positions at a time, in each of so many pieces (TransposedPiecesTiming.h). --csv is then of those.
// THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES=64 times more than the first 16 plans of a list.
// --list places nothing: the models, their rows, and their parameters and multiply-adds beside the published ones.

#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/LeakyRelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Relu6.h"
#include "DeepLearning/Api/Layers/Activations/Sigmoid.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Activations/Tanh.h"
#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution3d.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose1d.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose2d.h"
#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose3d.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/Pooling.h"
#include "DeepLearning/Api/Layers/Utility/Upsample.h"
#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"
#include "benchmarks/ConvolutionFormTiming.h"
#include "benchmarks/PlanRotationTiming.h"
#include "benchmarks/PublicModels.h"
#include "benchmarks/TransposedPiecesTiming.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace Impl = ThorImplementation;
using namespace PlanRotation;
using PublicModels::Act;
using PublicModels::Kind;
using Row = PublicModels::Layer;

enum Pass : size_t { Inference, TrainingForward, Backward, kPasses };
constexpr const char* kPassNames[] = {"inference", "forward", "backward"};
constexpr const char* kKindNames[] = {"conv", "transposed", "pool", "upsample", "batchnorm", "groupnorm", "layernorm"};

struct Options {
    std::vector<std::string> models, dtypes = {"bf16"}, modes = {"infer", "train"}, layers;
    std::string csv;
    int samples = 5;
    double interval_us = 1000.0;
    uint64_t max_instances = 24;
    size_t top = 40;
    bool forms = false, exchanged = false, slices = false, strided = false, gemms = false, fp32_out = false, list = false;
    std::vector<std::string> passes = {"forward", "dX", "dW"}, behind = {"nothing"}, kernels = {"listed"};  // --forms'
    std::vector<uint64_t> pieces;
};

std::shared_ptr<Thor::Activation> activationOf(Act act) {
    switch (act) {
        case Act::None: return nullptr;
        case Act::Relu: return Thor::Relu::Builder().build();
        case Act::Relu6: return Thor::Relu6::Builder().build();
        case Act::LeakyRelu: return Thor::LeakyRelu::Builder().build();
        case Act::Swish: return Thor::Swish::Builder().build();
        case Act::Gelu: return Thor::Gelu::Builder().build();
        case Act::Sigmoid: return Thor::Sigmoid::Builder().build();
        case Act::Tanh: return Thor::Tanh::Builder().build();
    }
    throw std::invalid_argument("unknown activation");
}

// The convolution of a rank by its builder, with the filter, strides, dilations and paddings of the row's axes.
void setAxes(Thor::Convolution1d::Builder& builder, const std::vector<PublicModels::Axis>& a) {
    builder.filterWidth(a[0].filter).stride(a[0].stride).dilation(a[0].dilation).padding(a[0].before, a[0].after);
}
void setAxes(Thor::ConvolutionTranspose1d::Builder& builder, const std::vector<PublicModels::Axis>& a) {
    builder.filterWidth(a[0].filter).stride(a[0].stride).dilation(a[0].dilation).padding(a[0].before, a[0].after);
}
template <typename Builder>
void setAxes2d(Builder& builder, const std::vector<PublicModels::Axis>& a) {
    builder.filterHeight(a[0].filter).filterWidth(a[1].filter);
    builder.verticalStride(a[0].stride).horizontalStride(a[1].stride);
    builder.verticalDilation(a[0].dilation).horizontalDilation(a[1].dilation);
    builder.padding(a[0].before, a[0].after, a[1].before, a[1].after);
}
void setAxes(Thor::Convolution2d::Builder& builder, const std::vector<PublicModels::Axis>& a) { setAxes2d(builder, a); }
void setAxes(Thor::ConvolutionTranspose2d::Builder& builder, const std::vector<PublicModels::Axis>& a) { setAxes2d(builder, a); }
template <typename Builder>
void setAxes3d(Builder& builder, const std::vector<PublicModels::Axis>& a) {
    builder.filterDepth(a[0].filter).filterHeight(a[1].filter).filterWidth(a[2].filter);
    builder.depthStride(a[0].stride).verticalStride(a[1].stride).horizontalStride(a[2].stride);
    builder.depthDilation(a[0].dilation).verticalDilation(a[1].dilation).horizontalDilation(a[2].dilation);
    builder.padding(a[0].before, a[0].after, a[1].before, a[1].after, a[2].before, a[2].after);
}
void setAxes(Thor::Convolution3d::Builder& builder, const std::vector<PublicModels::Axis>& a) { setAxes3d(builder, a); }
void setAxes(Thor::ConvolutionTranspose3d::Builder& builder, const std::vector<PublicModels::Axis>& a) { setAxes3d(builder, a); }

// What a layer's build gives: its id and its output, which has to be the row's.
template <typename LayerT>
std::pair<uint64_t, Thor::Tensor> builtAs(const Row& row, const LayerT& layer) {
    const Thor::Tensor output = layer.getFeatureOutput().value();
    std::vector<uint64_t> dims = row.out_size;
    dims.push_back(row.out);
    if (output.getDimensions() != dims) throw std::logic_error("the layer's output is " + output.getDescriptorString() + ", not the row's");
    return {layer.getId(), output};
}

template <typename LayerT>
std::pair<uint64_t, Thor::Tensor> buildConvolution(const Row& row, bool inference, Thor::Network& network, const Thor::Tensor& x) {
    // In front of a BatchNorm: bare, or with it folded in.
    const bool bare = row.batch_normed && !(inference && PublicModels::foldsBatchNorm(row));
    typename LayerT::Builder builder;
    builder.network(network).featureInput(x).numOutputChannels(static_cast<uint32_t>(row.out)).groups(row.groups).hasBias(row.batch_normed ? !bare : row.bias);
    setAxes(builder, row.axes);
    if (bare || row.act == Act::None) {
        builder.noActivation();
    } else {
        builder.activation(activationOf(row.act));
    }
    return builtAs(row, builder.build());
}

std::pair<uint64_t, Thor::Tensor> buildLayer(const Row& row, bool inference, Thor::Network& network, const Thor::Tensor& x) {
    const auto along = [&](auto of) {
        std::vector<uint32_t> values;
        for (const PublicModels::Axis& axis : row.axes) values.push_back(of(axis));
        return values;
    };
    switch (row.kind) {
        case Kind::Convolution:
            if (row.rank() == 1) return buildConvolution<Thor::Convolution1d>(row, inference, network, x);
            if (row.rank() == 2) return buildConvolution<Thor::Convolution2d>(row, inference, network, x);
            return buildConvolution<Thor::Convolution3d>(row, inference, network, x);
        case Kind::Transposed:
            if (row.rank() == 1) return buildConvolution<Thor::ConvolutionTranspose1d>(row, inference, network, x);
            if (row.rank() == 2) return buildConvolution<Thor::ConvolutionTranspose2d>(row, inference, network, x);
            return buildConvolution<Thor::ConvolutionTranspose3d>(row, inference, network, x);
        case Kind::Pooling:
            return builtAs(row, Thor::Pooling::Builder()
                                    .network(network)
                                    .featureInput(x)
                                    .type(row.maximum ? Thor::Pooling::Type::MAX : Thor::Pooling::Type::AVERAGE)
                                    .window(along([](const PublicModels::Axis& axis) { return axis.filter; }))
                                    .stride(along([](const PublicModels::Axis& axis) { return axis.stride; }))
                                    .padding(along([](const PublicModels::Axis& axis) { return axis.before; }))
                                    .build());
        case Kind::Upsampling: {
            Thor::Upsample::Builder builder;
            builder.network(network).featureInput(x).mode(row.linear ? Thor::Upsample::Mode::LINEAR : Thor::Upsample::Mode::NEAREST);
            builder.alignCorners(row.align_corners).outputSize(std::vector<uint32_t>(row.out_size.begin(), row.out_size.end()));
            return builtAs(row, builder.build());
        }
        case Kind::LayerNorm:
            return builtAs(row, Thor::LayerNorm::Builder().network(network).featureInput(x).build());
        case Kind::BatchNorm:
        case Kind::GroupNorm:
            break;
    }
    throw std::logic_error("the row is no layer that is placed");
}

// A BatchNorm's, GroupNorm's or InstanceNorm's kernels on tensors of the row's size, as the layer launches them.
struct NormInstance {
    NormInstance(const Row& row, uint32_t batch, DataType dtype, Stream& stream)
        : grouped(row.kind == Kind::GroupNorm), plan(planOf(row, batch, dtype, stream.getGpuNum())) {
        const uint64_t channels = row.in, saved = channels * plan.samples;
        const std::vector<uint64_t> dims = {batch * PublicModels::product(row.size), channels};
        x = randomGpuTensor(dtype, dims, stream);
        dy = randomGpuTensor(dtype, dims, stream);
        y = randomGpuTensor(dtype, dims, stream);
        dx = randomGpuTensor(dtype, dims, stream);
        const auto parameter = [&](uint64_t values) { return randomGpuTensor(DataType::FP32, {values}, stream); };
        gamma = parameter(channels), beta = parameter(channels), dgamma = parameter(channels), dbeta = parameter(channels);
        running_mean = parameter(channels), running_variance = parameter(channels), mean = parameter(saved), inverse_deviation = parameter(saved);
        running_variance.fill(1.0, stream);
        workspace = Tensor(x.getPlacement(), TensorDescriptor(DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 16)}));
        forward(stream);
        stream.synchronize();
    }
    void forward(Stream& stream) {
        if (grouped) {
            Impl::launchInstanceNormForward(plan, x, y, gamma, beta, mean, inverse_deviation, 1.0e-5, workspace, stream);
        } else {
            Impl::launchBatchNormForwardTraining(plan, x, y, gamma, beta, running_mean, running_variance, mean, inverse_deviation, 0.1, 1.0e-5, workspace, stream);
        }
    }
    // On the running statistics.
    void inference(Stream& stream) { Impl::launchBatchNormForwardInference(plan, x, y, gamma, beta, running_mean, running_variance, 1.0e-5, workspace, stream); }
    void backward(Stream& stream) { Impl::launchBatchNormBackward(plan, x, dy, dx, gamma, beta, mean, inverse_deviation, dgamma, dbeta, workspace, stream); }

    static Impl::BatchNormKernelPlan planOf(const Row& row, uint32_t batch, DataType dtype, int gpu) {
        const uint64_t rows = PublicModels::product(row.size);
        if (row.kind == Kind::BatchNorm) return Impl::planBatchNormKernels(dtype, batch * rows, row.in, gpu);
        if (row.groups == row.in) return Impl::planInstanceNormKernels(dtype, batch, rows, row.in, gpu);
        return Impl::planGroupNormKernels(dtype, batch, rows, row.in, row.groups, gpu);
    }

    bool grouped;
    Impl::BatchNormKernelPlan plan;
    Tensor x, y, dx, dy, gamma, beta, dgamma, dbeta, running_mean, running_variance, mean, inverse_deviation, workspace;
};

// The bytes and multiply-adds of a pass (the head), and so its roof.
struct Work {
    double bytes = 0.0, macs = 0.0;
};
Work workOf(const Row& row, uint32_t batch, DataType dtype, Pass pass) {
    const double element = static_cast<double>(elementBytes(dtype)), n = batch;
    const double x = n * static_cast<double>(PublicModels::product(row.size) * row.in) * element;
    const double y = n * static_cast<double>(PublicModels::product(row.out_size) * row.out) * element;
    const double w = static_cast<double>(PublicModels::weights(row)) * element;
    switch (row.kind) {
        case Kind::Convolution:
        case Kind::Transposed: {
            const Act act = row.batch_normed && !(pass == Inference && PublicModels::foldsBatchNorm(row)) ? Act::None : row.act;
            const double sums = act == Act::Gelu || act == Act::Swish ? y : 0.0;
            const double macs = n * static_cast<double>(PublicModels::macs(row));
            if (pass != Backward) return {x + w + y + (pass == TrainingForward ? sums : 0.0), macs};
            return {(row.input_gradient ? 2.0 : 1.0) * x + y + 2.0 * w + (act == Act::None ? 0.0 : y), (row.input_gradient ? 2.0 : 1.0) * macs};
        }
        case Kind::Pooling: {
            if (!row.maximum) return {x + y, 0.0};
            uint64_t window = 1;
            bool tiles = true;
            for (const PublicModels::Axis& axis : row.axes) {
                window *= axis.filter;
                tiles = tiles && axis.filter <= axis.stride;
            }
            const double places = tiles ? 0.0 : y / element * (window <= 256 ? 1.0 : 4.0);
            if (pass != Backward) return {x + y + (pass == TrainingForward ? places : 0.0), 0.0};
            return {x + y + (tiles ? x : places), 0.0};
        }
        case Kind::Upsampling:
            return {x + y, 0.0};
        case Kind::LayerNorm:
            return {(pass == Backward ? 3.0 : 2.0) * x, 0.0};
        case Kind::BatchNorm:
            if (pass == Inference) return {};
            [[fallthrough]];
        case Kind::GroupNorm:
            return {(pass == Backward ? 5.0 : 3.0) * x, 0.0};
    }
    return {};
}

struct Measured {
    std::array<std::optional<double>, kPasses> us, roof_us;
    std::array<std::string, kPasses> how;  // the plan's stages, "graph" where cuDNN runs them as one
    std::array<std::string, kPasses> cudnn;  // what cuDNN's convolution stages were given (cudnnPlans)
    std::array<std::string, kPasses> contest;  // what the layer's contest read (contestRead)
};

// The last contest of a layer's engines, "first 417.0 482.2 / second 371.2 613.1": a forward and, of a training layer, a backward each.
// Empty where none was timed since there were `timed_before`.
std::string contestRead(uint64_t timed_before) {
    if (Impl::convNdLayerContestsTimed() == timed_before) return "";
    const std::optional<Impl::ConvNdLayerContestResult> of = Impl::lastConvNdLayerContest();
    if (!of.has_value()) return "";
    const auto engine = [&](const char* name, double forward_us, double backward_us) {
        return format("%s %.1f", name, forward_us) + (of->training ? format(" %.1f", backward_us) : "");
    };
    return engine("first", of->direct_forward_us, of->direct_backward_us) + " / " + engine("second", of->cudnn_forward_us, of->cudnn_backward_us);
}

// The cuDNN plans of the instances' convolution stages: a stage's form and engine with its knobs ("as it is turned round e58
// 2:5 7:6"), stages joined by " + "; an instance whose stages were given others follows after " / ", with how many have it.
// Without a comma, for the CSV.
std::string cudnnPlans(const std::vector<InstancePlan>& instances) {
    std::vector<std::pair<std::string, size_t>> distinct;
    for (const InstancePlan& instance : instances) {
        std::string text;
        for (const Impl::CudnnFrontendConvolutionOwnershipDiagnostic& stage : instance.plan->convolutionOwnershipDiagnostics()) {
            if (!text.empty()) text += " + ";
            text += stage.form + " e" + std::to_string(stage.selection.engine_id);
            for (const auto& [knob, value] : stage.selection.knobs) text += " " + std::to_string(knob) + ":" + std::to_string(value);
        }
        const auto same = std::find_if(distinct.begin(), distinct.end(), [&](const auto& seen) { return seen.first == text; });
        if (same == distinct.end()) distinct.emplace_back(text, 1);
        else ++same->second;
    }
    if (distinct.size() == 1) return distinct.front().first;
    std::string out;
    for (const auto& [text, count] : distinct) out += (out.empty() ? "" : " / ") + std::to_string(count) + "x " + text;
    return out;
}

// What times rows of a dtype on this GPU.
class Bench {
   public:
    Bench(const Options& options, DataType dtype, double max_bytes) : options_(options), dtype_(dtype), stream_(0), timer_(options.samples, options.interval_us, stream_) {
        cudaDeviceProp properties;
        Cold::checkCuda(cudaGetDeviceProperties(&properties, 0), "device properties");
        l2_bytes_ = static_cast<uint64_t>(properties.l2CacheSize);
        const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
        // Past the largest copy its curve goes on in proportion, so the rings need not hold the largest pass.
        const uint64_t largest = std::min<uint64_t>(static_cast<uint64_t>(max_bytes), Cold::GiB);
        const uint64_t ring_bytes = std::max<uint64_t>(512 * Cold::MiB, 2 * Cold::Ring::span(largest) + 256);
        Cold::Ring in(gpu, ring_bytes), out(gpu, ring_bytes);
        // The least time of each size over a few curves, with the device idle before each: a curve is nothing but
        // copies, and one alone was 1.26 TB/s at 256 MB in one session and 1.53 in another whose rows were within 1 %.
        for (int curve = 0; curve < 4; ++curve) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const Cold::CopyCurve next = Cold::copyCurve(in, out, stream_, largest, options.interval_us, 4096);
            if (curve == 0) copy_ = next;
            for (size_t i = 0; i < copy_.points.size(); ++i) copy_.points[i].second = std::min(copy_.points[i].second, next.points[i].second);
        }
        tflops_ = gemmTflops(dtype, stream_);
        std::printf("# %s: a GEMM %.1f TFLOPS, a copy of 256 MB %.2f TB/s, L2 %.0f MB\n", dtypeName(dtype), tflops_, 256.0e6 / (copy_.us(256.0e6) * 1.0e6), static_cast<double>(l2_bytes_) / 1.0e6);
    }

    [[nodiscard]] double roof(const Work& work) const { return work.bytes == 0.0 ? 0.0 : std::max(2.0 * work.macs / (tflops_ * 1.0e6), copy_.us(work.bytes)); }

    // The least time a copy that reads and writes these bytes takes.
    [[nodiscard]] double copyUs(double bytes) const { return copy_.us(bytes); }

    [[nodiscard]] Stream& stream() { return stream_; }

    // Between two runs of one instance the others move at least three times the L2, where the limit allows.
    [[nodiscard]] uint64_t instancesOf(const Work& backward) const {
        return std::clamp<uint64_t>(1 + Cold::ceilDiv(3 * l2_bytes_, std::max<uint64_t>(static_cast<uint64_t>(backward.bytes), 1)), 2, options_.max_instances);
    }

    [[nodiscard]] double coldUs(const std::vector<InstancePlan>& instances) { return timer_.time(instances).cold_us; }

    Measured measure(const Row& row, uint32_t batch, bool infer, bool train) {
        Measured of;
        const Work backward = workOf(row, batch, dtype_, Backward);
        const uint64_t instances = instancesOf(backward);
        const auto timed = [&](Pass pass, const std::vector<InstancePlan>& plans, std::string how) {
            of.us[pass] = timer_.time(plans).cold_us;
            of.roof_us[pass] = roof(workOf(row, batch, dtype_, pass));
            of.how[pass] = std::move(how);
        };
        if (row.kind == Kind::BatchNorm || row.kind == Kind::GroupNorm) {
            std::vector<std::unique_ptr<NormInstance>> norms;
            std::vector<InstancePlan> forwards, inferences, backwards;
            for (uint64_t i = 0; i < instances; ++i) {
                NormInstance* const norm = norms.emplace_back(std::make_unique<NormInstance>(row, batch, dtype_, stream_)).get();
                inferences.push_back({.launch = [norm](Stream& stream) { norm->inference(stream); }});
                forwards.push_back({.launch = [norm](Stream& stream) { norm->forward(stream); }});
                backwards.push_back({.launch = [norm](Stream& stream) { norm->backward(stream); }});
            }
            // A GroupNorm's forward is the same in both, and a BatchNorm that is folded has none at inference.
            if (infer && row.kind == Kind::GroupNorm) timed(Inference, forwards, "norm kernels");
            if (infer && row.kind == Kind::BatchNorm && !row.batch_normed) timed(Inference, inferences, "norm kernels");
            if (!train) return of;
            timed(TrainingForward, forwards, "norm kernels");
            timed(Backward, backwards, "norm kernels");
            return of;
        }
        for (const bool inference : {true, false}) {
            if (inference ? !infer : !train) continue;
            std::vector<PlacedLayer> placed;
            std::vector<InstancePlan> forwards, backwards;
            std::vector<uint64_t> dims = row.size;
            dims.push_back(row.in);
            const uint64_t contests_before = Impl::convNdLayerContestsTimed();
            for (uint64_t i = 0; i < instances; ++i) {
                placed.push_back(placeOnDenseInput(
                    inference ? "gap_infer" : "gap_train", dims, dtype_, batch, inference, row.input_gradient,
                    [&](Thor::Network& network, const Thor::Tensor& x) { return buildLayer(row, inference, network, x); }, stream_));
                forwards.push_back(forwardOf(placed.back(), inference));
                if (!inference) backwards.push_back(backwardOf(placed.back()));
            }
            const Impl::NetworkKernelFusion* const fusion = placed.front().placed->getStampedNetwork(0).getKernelFusion();
            const bool graph = fusion != nullptr && std::any_of(fusion->convolutions().begin(), fusion->convolutions().end(), [](const auto& convolution) { return convolution.fused; });
            timed(inference ? Inference : TrainingForward, forwards, joinStages(*forwards.front().plan) + (graph ? " as one graph" : ""));
            of.cudnn[inference ? Inference : TrainingForward] = cudnnPlans(forwards);
            of.contest[inference ? Inference : TrainingForward] = contestRead(contests_before);
            if (inference) continue;
            // Again, so that each backward reads what its own forward kept.
            for (const InstancePlan& forward : forwards) {
                Stream stream = forward.plan->stampingStream();
                forward.runOn(stream);
                stream.synchronize();
            }
            timed(Backward, backwards, joinStages(*backwards.front().plan));
            of.cudnn[Backward] = cudnnPlans(backwards);
        }
        return of;
    }

   private:
    const Options& options_;
    DataType dtype_;
    Stream stream_;
    RotationTimer timer_;
    uint64_t l2_bytes_ = 0;
    Cold::CopyCurve copy_;
    double tflops_ = 0.0;
};

// The rows of all models: each different one once, with the models that have it and how often.
struct Entry {
    Row row;
    uint32_t batch;
    std::vector<std::pair<size_t, uint32_t>> models;
    Measured measured;
    [[nodiscard]] std::string name() const { return PublicModels::nameOf(row) + " b" + std::to_string(batch); }
};
std::vector<Entry> entriesOf(const std::vector<PublicModels::Model>& models, const std::vector<std::string>& having) {
    std::vector<Entry> entries;
    for (size_t m = 0; m < models.size(); ++m) {
        for (const auto& [row, count] : models[m].layers()) {
            const std::string name = PublicModels::nameOf(row);
            const auto has = [&](const std::string& text) { return name.find(text) != std::string::npos; };
            if (!having.empty() && std::none_of(having.begin(), having.end(), has)) continue;
            const auto known = std::find_if(entries.begin(), entries.end(), [&, &row = row](const Entry& entry) { return entry.row == row && entry.batch == models[m].batch(); });
            Entry& entry = known != entries.end() ? *known : entries.emplace_back(Entry{row, models[m].batch(), {}, {}});
            entry.models.emplace_back(m, count);
        }
    }
    return entries;
}

struct Sums {
    double us = 0.0, roof_us = 0.0;
    std::map<Kind, double> by_kind;
};
bool isIn(Pass pass, bool training) { return (pass != Inference) == training; }

void printModels(const std::vector<PublicModels::Model>& models, const std::vector<std::array<Sums, 2>>& sums) {
    std::printf("\nmodels: count x time over a model's rows\n%-18s %5s %-9s %11s %11s %7s  %s\n", "model", "batch", "mode", "us", "roof us", "of roof", "share of each kind, %");
    for (size_t m = 0; m < models.size(); ++m) {
        for (const bool training : {false, true}) {
            const Sums& of = sums[m][training];
            if (of.us <= 0.0) continue;
            std::string kinds;
            for (const auto& [kind, us] : of.by_kind) kinds += format("%s%s %.1f", kinds.empty() ? "" : ", ", kKindNames[static_cast<size_t>(kind)], 100.0 * us / of.us);
            std::printf("%-18s %5u %-9s %11.1f %11.1f %7.2f  %s\n", models[m].name().c_str(), models[m].batch(), training ? "training" : "inference",
                        of.us, of.roof_us, of.roof_us / of.us, kinds.c_str());
        }
    }
}

void printGaps(const std::vector<PublicModels::Model>& models, const std::vector<Entry>& entries, const std::vector<std::array<Sums, 2>>& sums, bool training, size_t top) {
    struct Gap {
        const Entry* entry;
        Pass pass;
        double share = 0.0;
        std::vector<std::pair<double, std::string>> of_models;
    };
    std::vector<Gap> gaps;
    for (const Entry& entry : entries) {
        for (const Pass pass : {Inference, TrainingForward, Backward}) {
            if (!isIn(pass, training) || !entry.measured.us[pass].has_value()) continue;
            Gap gap{&entry, pass};
            for (const auto& [model, count] : entry.models) {
                const double share = 100.0 * count * (*entry.measured.us[pass] - *entry.measured.roof_us[pass]) / sums[model][training].us;
                gap.share += share;
                gap.of_models.emplace_back(share, format("%s x%u %.1f", models[model].name().c_str(), count, share));
            }
            std::sort(gap.of_models.rbegin(), gap.of_models.rend());
            gaps.push_back(std::move(gap));
        }
    }
    if (gaps.empty()) return;
    std::sort(gaps.begin(), gaps.end(), [](const Gap& a, const Gap& b) { return a.share > b.share; });
    std::printf("\ngaps, %s: count x (time - roof), %% of the model's sum above; of several models added up\n%7s %-9s %10s %10s %7s  %-52s %s\n", training ? "training" : "inference", "gap %", "pass", "us",
                "roof us", "of roof", "row", "models, and what runs");
    for (size_t i = 0; i < std::min(top, gaps.size()); ++i) {
        const Gap& gap = gaps[i];
        std::string of;
        for (size_t m = 0; m < std::min<size_t>(3, gap.of_models.size()); ++m) of += (of.empty() ? "" : ", ") + gap.of_models[m].second;
        if (gap.of_models.size() > 3) of += format(" and %zu more", gap.of_models.size() - 3);
        const double us = *gap.entry->measured.us[gap.pass], roof_us = *gap.entry->measured.roof_us[gap.pass];
        std::printf("%7.1f %-9s %10.2f %10.2f %7.2f  %-52s %s [%s]\n", gap.share, kPassNames[gap.pass], us, roof_us, roof_us / us,
                    gap.entry->name().c_str(), of.c_str(), gap.entry->measured.how[gap.pass].c_str());
    }
}

void listModels(const std::vector<PublicModels::Model>& models) {
    for (const PublicModels::Model& model : models) {
        const auto published = [](const std::optional<double>& of) { return of.has_value() ? format("%.3f", *of) : std::string("-"); };
        std::printf("%s, batch %u: %.3f M parameters (published: %s), %.3f G multiply-adds an example in these layers (published: %s)\n", model.name().c_str(), model.batch(),
                    static_cast<double>(model.parameters()) / 1.0e6, published(model.publishedParameters()).c_str(), model.gmacs(), published(model.publishedGmacs()).c_str());
        for (const auto& [row, count] : model.layers()) std::printf("  %4u x %s\n", count, PublicModels::nameOf(row).c_str());
    }
}

// --forms: the passes of the convolutions among the rows in each of their forms. Returns how many of the forms failed.
size_t printForms(const std::vector<Entry>& entries, Bench& bench, DataType dtype, const Options& options, FILE* csv) {
    using namespace ConvolutionForms;
    const auto has = [](const std::vector<std::string>& of, const char* one) { return std::find(of.begin(), of.end(), one) != of.end(); };
    size_t failed = 0;
    std::printf("\nforms: us of a pass alone in cuDNN, and what of the first form's time it is\n");
    for (const Entry& entry : entries) {
        const Row& row = entry.row;
        if (!PublicModels::isConvolution(row) || (row.groups == row.in && row.in > 1)) continue;
        const uint64_t element = elementBytes(dtype);
        const LayerPass input_gradient = row.kind == Kind::Transposed ? Forward : InputGradient;  // the row's, of the convolution timed
        const std::vector<ConvolutionForm> forms = Impl::convolutionForms(asItIs(row, entry.batch));
        // Each of the three passes moves the same bytes and does the same arithmetic.
        const uint64_t elements = PublicModels::product(forms.front().x) + PublicModels::product(forms.front().w) + PublicModels::product(forms.front().y);
        const double roof_us = bench.roof({static_cast<double>(elements * element), entry.batch * static_cast<double>(PublicModels::macs(row))});
        std::printf("\n%s, %s: roof %.2f us\n  %-48s", entry.name().c_str(), dtypeName(dtype), roof_us, "");
        for (const char* const pass : kLayerPassNames) std::printf(" %20s", pass);
        std::printf("\n");
        std::array<double, kLayerPasses> first{};  // us of the first form alone, 0 where there is none
        // A form's way to run the layer's pass, by so many runs of a pass of its own: a column of the line and a line of the CSV.
        const auto print = [&](FormTimer& timer, const std::string& name, LayerPass pass, LayerPass of_form, CudnnBehindPass behind, bool any_size,
                               uint64_t runs = 1, bool fp32_out = false) {
            try {
                Impl::CudnnFusedConv1dProbeResult of = timer.time(of_form, behind, any_size, fp32_out);
                of.us *= static_cast<double>(runs);
                if (!of.supported) {
                    std::printf(" %20s", "cuDNN does not");
                    return;
                }
                if (first[pass] == 0.0) first[pass] = of.us;
                std::printf(" %20s", format("%.2f (%.2f) %s", of.us, of.us / first[pass], of.timed.substr(0, of.timed.find(' ')).c_str()).c_str());
                if (csv == nullptr) return;
                std::string winner = of.winner;
                std::replace(winner.begin(), winner.end(), ',', ' ');
                std::fprintf(csv, "%s,%u,%s,%s,%s,%.3f,%.3f,%.4f,%.1f,%lld,%zu,%s,%s\n", dtypeName(dtype), entry.batch, PublicModels::nameOf(row).c_str(),
                             name.c_str(), kLayerPassNames[pass], of.us, roof_us, roof_us / of.us, of.host_us, static_cast<long long>(of.plans), of.candidates,
                             winner.c_str(), of.timed.c_str());
                std::fflush(csv);
            } catch (const std::exception& error) {
                std::printf(" FAILED: %s", error.what());
                ++failed;
            }
        };
        for (const ConvolutionForm& form : forms) {
            FormTimer timer(form, dtype, bench.stream());
            for (size_t way = 0; way < 4 * std::size(kBehind); ++way) {
                const Behind& behind = kBehind[way / 4];
                const bool any_size = way % 2 != 0, fp32_out = way / 2 % 2 != 0;
                if (fp32_out && (!options.fp32_out || dtype == DataType::FP32)) continue;
                if (!has(options.behind, behind.option) || !has(options.kernels, any_size ? "any-size" : "listed")) continue;
                const std::string name = form.name + behind.name + (any_size ? Impl::kAnySizeForm : "") + (fp32_out ? " / FP32 out" : "");
                std::printf("  %-48s", name.c_str());
                for (const LayerPass pass : {Forward, InputGradient, FilterGradient}) {
                    std::fflush(stdout);
                    if (!has(options.passes, kLayerPassNames[pass]) || (!row.input_gradient && pass == input_gradient)) {
                        std::printf(" %20s", "-");
                        continue;
                    }
                    print(timer, name, pass, pass, behind.step, any_size, 1, fp32_out);
                }
                std::printf("\n");
                std::fflush(stdout);
            }
        }
        if (options.slices && has(options.passes, "dW")) {
            if (const std::optional<ConvolutionForm> slices = slicesAsExamples(forms.front())) {
                const uint64_t taps = forms.front().w[1];
                for (const ConvolutionForm& form : Impl::convolutionForms(*slices)) {
                    FormTimer timer(form, dtype, bench.stream());
                    std::printf("  %-48s %20s %20s", form.name.c_str(), "-", "-");
                    std::fflush(stdout);
                    print(timer, form.name, FilterGradient, FilterGradient, CudnnBehindPass::NOTHING, false, taps);
                    std::printf("  of %llu runs\n", static_cast<unsigned long long>(taps));
                    std::fflush(stdout);
                }
            }
        }
        // A gradient as the forward of another convolution, and what a permutation of so many bytes takes beside it: a line a form.
        const auto printAsForward = [&](const ConvolutionForm& forward, LayerPass pass, double moved_bytes, const char* moved) {
            for (const ConvolutionForm& form : Impl::convolutionForms(forward)) {
                const bool described_otherwise = form.name.rfind(forward.name, 0) != 0;
                if (described_otherwise && forward.exchanged) continue;  // (a map of one position a side has it of another rank too)
                FormTimer timer(form, dtype, bench.stream());
                for (const bool any_size : {false, true}) {
                    if (!has(options.kernels, any_size ? "any-size" : "listed") || (any_size && form.turned)) continue;
                    const std::string name = (described_otherwise ? forward.name + " " : "") + form.name + (any_size ? Impl::kAnySizeForm : "");
                    std::printf("  %-48s %20s", name.c_str(), "-");
                    if (pass == FilterGradient) std::printf(" %20s", "-");
                    std::fflush(stdout);
                    print(timer, name, pass, Forward, CudnnBehindPass::NOTHING, any_size);
                    std::printf("  and %.1f to move %s\n", bench.copyUs(2.0 * moved_bytes), moved);
                    std::fflush(stdout);
                }
            }
        };
        const double bytes = static_cast<double>(element);
        if (options.exchanged && has(options.passes, "dW")) {
            if (const std::optional<ConvolutionForm> form = Impl::filterGradientAsForward(forms.front()))
                printAsForward(*form, FilterGradient, bytes * static_cast<double>(PublicModels::product(form->x) + PublicModels::product(form->w)),
                               "x and dY");
        }
        if (options.strided && has(options.passes, "dX")) {
            if (const std::optional<ConvolutionForm> form = inputGradientAsForward(forms.front()))
                printAsForward(*form, InputGradient, bytes * static_cast<double>(PublicModels::product(form->y)), "dX");
        }
        if (options.gemms && has(options.passes, "dW")) {
            if (const std::optional<TapGemms> gemms = timeTapGemms(forms.front(), dtype, bench.stream(), options.samples)) {
                const std::string took = format("%.2f (%.2f)", gemms->us, gemms->us / first[FilterGradient]);
                std::printf("  %-48s %20s %20s %20s  %llu GEMMs\n", "a GEMM a tap and example", "-", "-", took.c_str(),
                            static_cast<unsigned long long>(gemms->count));
                if (csv != nullptr)
                    std::fprintf(csv, "%s,%u,%s,a GEMM a tap and example,dW,%.3f,%.3f,%.4f,0.0,0,0,,\n", dtypeName(dtype), entry.batch,
                                 PublicModels::nameOf(row).c_str(), gemms->us, roof_us, roof_us / gemms->us);
                std::fflush(stdout);
            }
        }
    }
    return failed;
}

// --pieces. Returns how many rows failed.
size_t printPieces(const std::vector<Entry>& entries, Bench& bench, DataType dtype, const Options& options, FILE* csv) {
    size_t failed = 0;
    std::printf("\npieces: us of a transposed convolution as GEMMs, forward and backward, so many pieces of its positions at a time\n");
    for (const Entry& entry : entries) {
        if (!TransposedPieces::covers(entry.row)) continue;
        const Work forward = workOf(entry.row, entry.batch, dtype, TrainingForward), backward = workOf(entry.row, entry.batch, dtype, Backward);
        const double forward_roof = bench.roof(forward), backward_roof = bench.roof(backward);
        std::printf("\n%s, %s: roof %.2f forward, %.2f backward\n", entry.name().c_str(), dtypeName(dtype), forward_roof, backward_roof);
        for (const uint64_t pieces : options.pieces) {
            if (TransposedPieces::rowsOf(entry.row, entry.batch) % pieces != 0) continue;
            try {
                std::vector<std::unique_ptr<TransposedPieces::Instance>> instances;
                std::vector<InstancePlan> forwards, backwards;
                for (uint64_t i = 0; i < bench.instancesOf(backward); ++i) {
                    const TransposedPieces::Instance* const instance =
                        instances.emplace_back(std::make_unique<TransposedPieces::Instance>(entry.row, entry.batch, dtype, pieces, bench.stream())).get();
                    forwards.push_back({.launch = [instance](Stream& stream) { instance->forward(stream); }});
                    backwards.push_back({.launch = [instance](Stream& stream) { instance->backward(stream); }});
                }
                const double scratch_mb = instances.front()->scratchBytes() / 1.0e6;
                const double forward_us = bench.coldUs(forwards), backward_us = bench.coldUs(backwards);
                std::printf("  %4llu pieces, a scratch of %8.2f MB: forward %9.2f (%.2f of roof)  backward %9.2f (%.2f of roof)\n",
                            static_cast<unsigned long long>(pieces), scratch_mb, forward_us, forward_roof / forward_us, backward_us, backward_roof / backward_us);
                if (csv != nullptr) {
                    std::fprintf(csv, "%s,%u,%s,%llu,%.3f,%.3f,%.3f,%.3f,%.3f\n", dtypeName(dtype), entry.batch, PublicModels::nameOf(entry.row).c_str(),
                                 static_cast<unsigned long long>(pieces), scratch_mb, forward_us, forward_roof, backward_us, backward_roof);
                    std::fflush(csv);
                }
            } catch (const std::exception& error) {
                std::printf("  %4llu pieces: FAILED: %s\n", static_cast<unsigned long long>(pieces), error.what());
                ++failed;
            }
            std::fflush(stdout);
        }
    }
    return failed;
}

int run(const Options& options) {
    std::vector<PublicModels::Model> models;
    for (PublicModels::Model& model : PublicModels::all())
        if (options.models.empty() || std::find(options.models.begin(), options.models.end(), model.name()) != options.models.end()) models.push_back(std::move(model));
    if (models.empty() || (!options.models.empty() && models.size() != options.models.size())) throw std::invalid_argument("--models names a model there is not (--list has them)");
    if (options.list) {
        listModels(models);
        return 0;
    }
    const auto has = [](const std::vector<std::string>& in, const char* item) { return std::find(in.begin(), in.end(), item) != in.end(); };
    const bool infer = has(options.modes, "infer"), train = has(options.modes, "train");
    std::unique_ptr<FILE, int (*)(FILE*)> csv(options.csv.empty() ? nullptr : std::fopen(options.csv.c_str(), "w"), [](FILE* file) { return file == nullptr ? 0 : std::fclose(file); });
    if (!options.csv.empty() && csv == nullptr) throw std::runtime_error("cannot write " + options.csv);
    if (csv != nullptr) {
        std::fprintf(csv.get(), "%s\n", options.forms ? "dtype,batch,row,form,pass,us,roof_us,of_roof,host_us,plans,candidates,winner,engines"
                                                      : options.pieces.empty()
                                                          ? "dtype,model,batch,row,kind,count,pass,us,roof_us,of_roof,how,cudnn,contest"
                                                          : "dtype,batch,row,pieces,scratch_mb,forward_us,forward_roof_us,backward_us,backward_roof_us");
    }

    size_t failed = 0;
    for (const std::string& dtype_name : options.dtypes) {
        const DataType dtype = dtype_name == "bf16"   ? DataType::BF16
                               : dtype_name == "fp32" ? DataType::FP32
                               : dtype_name == "fp16" ? DataType::FP16
                                                      : throw std::invalid_argument("--dtypes takes bf16, fp16 and fp32");
        const auto start = std::chrono::steady_clock::now();
        std::vector<Entry> entries = entriesOf(models, options.layers);
        double max_bytes = 0.0;
        for (const Entry& entry : entries) max_bytes = std::max(max_bytes, workOf(entry.row, entry.batch, dtype, Backward).bytes);
        std::printf("# %zu models, %zu different rows, samples %d\n", models.size(), entries.size(), options.samples);
        Bench bench(options, dtype, max_bytes);
        if (options.forms) {
            failed += printForms(entries, bench, dtype, options, csv.get());
            const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
            std::printf("\n# %s in %.1f minutes, %zu forms failed\n", dtypeName(dtype), took.count() / 60.0, failed);
            continue;
        }
        if (!options.pieces.empty()) {
            failed += printPieces(entries, bench, dtype, options, csv.get());
            continue;
        }
        std::vector<std::array<Sums, 2>> sums(models.size());
        for (size_t e = 0; e < entries.size(); ++e) {
            Entry& entry = entries[e];
            if (entry.row.kind == Kind::BatchNorm && entry.row.batch_normed && !train) continue;
            std::printf("%4zu/%zu %-52s", e + 1, entries.size(), entry.name().c_str());
            std::fflush(stdout);
            try {
                entry.measured = bench.measure(entry.row, entry.batch, infer, train);
            } catch (const std::exception& error) {
                std::printf(" FAILED: %s\n", error.what());
                ++failed;
                continue;
            }
            for (const Pass pass : {Inference, TrainingForward, Backward}) {
                if (!entry.measured.us[pass].has_value()) continue;
                const double us = *entry.measured.us[pass], roof_us = *entry.measured.roof_us[pass];
                std::printf("  %s %.2f (roof %.2f)", kPassNames[pass], us, roof_us);
                for (const auto& [model, count] : entry.models) {
                    Sums& of = sums[model][pass != Inference];
                    of.us += count * us;
                    of.roof_us += count * roof_us;
                    of.by_kind[entry.row.kind] += count * us;
                    if (csv != nullptr)
                        std::fprintf(csv.get(), "%s,%s,%u,%s,%s,%u,%s,%.3f,%.3f,%.4f,%s,%s,%s\n", dtypeName(dtype), models[model].name().c_str(), entry.batch,
                                     PublicModels::nameOf(entry.row).c_str(),
                                     kKindNames[static_cast<size_t>(entry.row.kind)], count, kPassNames[pass], us, roof_us, roof_us / us, entry.measured.how[pass].c_str(),
                                     entry.measured.cudnn[pass].c_str(), entry.measured.contest[pass].c_str());
                }
            }
            std::printf("\n");
            std::fflush(stdout);
            if (csv != nullptr) std::fflush(csv.get());
        }
        std::printf("\n# %s in %.1f minutes, %zu rows failed\n", dtypeName(dtype), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60.0, failed);
        printModels(models, sums);
        for (const bool training : {false, true}) printGaps(models, entries, sums, training, options.top);
    }
    return failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options options;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            const auto valueOf = [&](const char* name) -> std::optional<std::string> {
                const std::string prefix = std::string(name) + "=";
                return argument.rfind(prefix, 0) == 0 ? std::optional<std::string>(argument.substr(prefix.size())) : std::nullopt;
            };
            if (const auto models = valueOf("--models")) {
                options.models = splitList(*models);
            } else if (const auto dtypes = valueOf("--dtypes")) {
                options.dtypes = splitList(*dtypes);
            } else if (const auto modes = valueOf("--modes")) {
                options.modes = splitList(*modes);
            } else if (const auto layers = valueOf("--layers")) {
                options.layers = splitList(*layers);
            } else if (const auto samples = valueOf("--samples")) {
                options.samples = std::max(3, std::stoi(*samples));
            } else if (const auto interval = valueOf("--interval-us")) {
                options.interval_us = std::max(50.0, std::stod(*interval));
            } else if (const auto instances = valueOf("--max-instances")) {
                options.max_instances = std::max<uint64_t>(2, std::stoull(*instances));
            } else if (const auto top = valueOf("--top")) {
                options.top = std::stoul(*top);
            } else if (const auto csv = valueOf("--csv")) {
                options.csv = *csv;
            } else if (const auto passes = valueOf("--passes")) {
                options.passes = splitList(*passes);
            } else if (const auto behind = valueOf("--behind")) {
                options.behind = splitList(*behind);
            } else if (const auto kernels = valueOf("--kernels")) {
                options.kernels = splitList(*kernels);
            } else if (const auto pieces = valueOf("--pieces")) {
                for (const std::string& count : splitList(*pieces)) options.pieces.push_back(std::max<uint64_t>(1, std::stoull(count)));
            } else if (argument == "--forms") {
                options.forms = true;
            } else if (argument == "--exchanged") {
                options.exchanged = true;
            } else if (argument == "--slices") {
                options.slices = true;
            } else if (argument == "--strided") {
                options.strided = true;
            } else if (argument == "--gemms") {
                options.gemms = true;
            } else if (argument == "--fp32-out") {
                options.fp32_out = true;
            } else if (argument == "--list") {
                options.list = true;
            } else {
                throw std::invalid_argument("unknown argument '" + argument + "' (the head of ModelGapBenchmark.cpp has the usage)");
            }
        }
        for (const std::string& pass : options.passes)
            if (pass != "forward" && pass != "dX" && pass != "dW") throw std::invalid_argument("--passes takes forward, dX and dW");
        for (const std::string& behind : options.behind)
            if (behind != "nothing" && behind != "identity" && behind != "zeros" && behind != "relu")
                throw std::invalid_argument("--behind takes nothing, identity, zeros and relu");
        for (const std::string& kernels : options.kernels)
            if (kernels != "listed" && kernels != "any-size") throw std::invalid_argument("--kernels takes listed and any-size");
        return run(options);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "thor_model_gap_benchmark: %s\n", error.what());
        return 2;
    }
}
