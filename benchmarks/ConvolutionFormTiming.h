#pragma once

// Each form of a convolution's passes (Utilities/Expression/ConvolutionForms.h) timed by itself in cuDNN:
// thor_model_gap_benchmark --forms. A stamped pass times them against each other and keeps the fastest; this shows what the others
// take, and the forward turned round, which a stamped forward leaves out. A form is timed as its pass alone and, by --behind, with a
// step behind the pass (CudnnBehindPass), which a stamped pass does not try, and by --kernels as a graph of any size, for which cuDNN
// lists other plans. A stamped pass times those of what cuDNN runs as a forward, for it takes no gradient so.
//
// Times are the plan contest's on cold operands of random values (of zeros through patch 2587). The turn of the filter, a small
// kernel in front of the pass or behind it, is not in them, the winners' values are not checked, and nothing is known of what is
// behind the convolution.

#include "Utilities/Expression/ConvolutionForms.h"
#include "Utilities/Expression/CudnnConvNdPassProbe.h"
#include "benchmarks/PlanRotationTiming.h"
#include "benchmarks/PublicModels.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace ConvolutionForms {

using ThorImplementation::ConvolutionForm;

// The convolution of a row. A transposed convolution's is the one whose input gradient is its forward: that one's x is its y.
inline ConvolutionForm asItIs(const PublicModels::Layer& row, uint64_t batch) {
    if (row.kind == PublicModels::Kind::Transposed) {
        PublicModels::Layer convolution = row;
        convolution.kind = PublicModels::Kind::Convolution;
        std::swap(convolution.size, convolution.out_size);
        std::swap(convolution.in, convolution.out);
        return asItIs(convolution, batch);
    }
    ConvolutionForm form;
    form.x = {batch}, form.w = {row.out}, form.y = {batch};
    form.groups = row.groups;
    const auto addAxis = [&](uint64_t size, uint64_t out_size, const PublicModels::Axis& axis) {
        form.x.push_back(size), form.w.push_back(axis.filter), form.y.push_back(out_size);
        form.strides.push_back(axis.stride), form.dilations.push_back(axis.dilation);
        form.pre_padding.push_back(axis.before), form.post_padding.push_back(axis.after);
    };
    for (uint32_t axis = 0; axis < row.rank(); ++axis) addAxis(row.size[axis], row.out_size[axis], row.axes[axis]);
    if (row.rank() == 1) addAxis(1, 1, {});  // along the height, as Expression::conv1d has it
    form.x.push_back(row.in), form.w.push_back(row.in / row.groups), form.y.push_back(row.out);
    return form;
}

// The rank 2 convolution of one of a rank 3 one's depth taps, which has the slices of the depth as examples; none where the depth has
// one tap, a stride, or another size in y than in x.
inline std::optional<ConvolutionForm> slicesAsExamples(const ConvolutionForm& layer) {
    if (layer.strides.size() != 3 || layer.w[1] == 1 || layer.strides[0] != 1 || layer.x[1] != layer.y[1]) return std::nullopt;
    ConvolutionForm form = layer;
    form.name = "a depth tap at a time";
    for (std::vector<uint64_t>* const dims : {&form.x, &form.y}) dims->front() *= (*dims)[1];
    for (std::vector<uint64_t>* const dims : {&form.x, &form.w, &form.y}) dims->erase(dims->begin() + 1);
    for (std::vector<int64_t>* const of : {&form.strides, &form.dilations, &form.pre_padding, &form.post_padding}) of->erase(of->begin());
    return form;
}

// The input gradient of a convolution with a stride as a forward at stride 1 over dY, whose channels are dX's at every remainder of
// its positions by the strides:
//
//   dX[s * j + r, c] = sum over v and k of  w[k, r + zeros - s * v, c] * dY[j + v, k]   where the filter has that tap
//
// so y'[j, r, c], and one permutation puts it in dX's order. cuDNN runs forwards on engines (those for any size among them) that it has
// for no backward-data pass at a stride. The filter has zeros where a remainder has fewer taps than another: a 3x3 at stride 2 is a
// 2x2 with 4 times the outputs, 16 / 9 of the arithmetic; a 2x2 at stride 2, a transposed convolution's, is a 1x1 and no more of it.
// Its x is dY [N, axes of y..., K], its w [remainders * C, taps'..., K / groups] and its y [N, ceil(axes of x / s)..., remainders * C]
// (of a group's, its remainders together). None at stride 1, with a dilation, or where dY would have to be cut (fewer than no zeros).
inline std::optional<ConvolutionForm> inputGradientAsForward(const ConvolutionForm& layer) {
    const auto floorOf = [](int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
    ConvolutionForm form;
    form.name = "dX as a forward";
    form.groups = layer.groups;
    form.x = {layer.y.front()}, form.w = {layer.x.back()}, form.y = {layer.x.front()};
    bool strided = false;
    for (size_t axis = 0; axis < layer.strides.size(); ++axis) {
        const int64_t stride = layer.strides[axis], zeros = layer.pre_padding[axis], taps = static_cast<int64_t>(layer.w[axis + 1]);
        const int64_t in = static_cast<int64_t>(layer.x[axis + 1]), out = static_cast<int64_t>(layer.y[axis + 1]);
        if (layer.dilations[axis] != 1) return std::nullopt;
        strided = strided || stride > 1;
        const int64_t least = -floorOf(taps - 1 - zeros, stride), most = floorOf(stride - 1 + zeros, stride);  // v's
        const int64_t reach = most - least, positions = (in + stride - 1) / stride;
        if (least > 0 || positions + reach + least < out) return std::nullopt;
        form.w.front() *= static_cast<uint64_t>(stride);
        form.x.push_back(layer.y[axis + 1]), form.w.push_back(static_cast<uint64_t>(reach + 1)), form.y.push_back(static_cast<uint64_t>(positions));
        form.strides.push_back(1), form.dilations.push_back(1);
        form.pre_padding.push_back(-least), form.post_padding.push_back(positions + reach + least - out);
    }
    if (!strided) return std::nullopt;
    form.x.push_back(layer.y.back()), form.w.push_back(layer.y.back() / layer.groups), form.y.push_back(form.w.front());
    return form;
}

// The filter gradient of a rank 1 convolution without groups as GEMMs on the layer's own tensors: a tap's of an example is
// dY^T [K, positions] * x [positions, C], x's rows a stride apart, so one GEMM for each, all added up in FP32.
struct TapGemms {
    uint64_t count = 0;
    double us = 0.0;  // all of them, one after another
};
inline std::optional<TapGemms> timeTapGemms(const ConvolutionForm& layer, PlanRotation::DataType dtype, Stream& stream, int samples) {
    using PlanRotation::DataType;
    using PlanRotation::Tensor;
    if (layer.strides.size() != 2 || layer.x[2] != 1 || layer.w[2] != 1 || layer.groups != 1 || dtype == DataType::FP8_E4M3) return std::nullopt;
    const int64_t examples = static_cast<int64_t>(layer.x[0]), size = static_cast<int64_t>(layer.x[1]), in = static_cast<int64_t>(layer.x[3]);
    const int64_t positions = static_cast<int64_t>(layer.y[1]), out = static_cast<int64_t>(layer.y[3]), taps = static_cast<int64_t>(layer.w[1]);
    const Tensor x = PlanRotation::randomGpuTensor(dtype, layer.x, stream), dy = PlanRotation::randomGpuTensor(dtype, layer.y, stream);
    Tensor dw = PlanRotation::randomGpuTensor(DataType::FP32, layer.w, stream);
    const size_t element = PlanRotation::elementBytes(dtype);
    const cudaDataType_t type = dtype == DataType::FP32 ? CUDA_R_32F : dtype == DataType::BF16 ? CUDA_R_16BF : CUDA_R_16F;
    const cublasComputeType_t compute = dtype == DataType::FP32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    cublasHandle_t created = nullptr;
    if (cublasCreate(&created) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
    const std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, cublasStatus_t (*)(cublasHandle_t)> handle(created, cublasDestroy);
    cublasSetStream(handle.get(), stream.getStream());
    TapGemms of;
    const auto run = [&]() {
        of.count = 0;
        for (int64_t example = 0; example < examples; ++example) {
            for (int64_t tap = 0; tap < taps; ++tap) {
                // The positions of y whose tap is on x: position * stride + reach in [0, size).
                const int64_t reach = tap * layer.dilations[0] - layer.pre_padding[0], stride = layer.strides[0];
                const int64_t first = reach >= 0 ? 0 : (-reach + stride - 1) / stride;
                const int64_t end = std::min(positions, size - reach <= 0 ? 0 : (size - reach - 1) / stride + 1);
                if (first >= end) continue;
                const float one = 1.0f;
                const char* const rows = static_cast<const char*>(x.getMemPtr()) + (example * size + first * stride + reach) * in * element;
                const char* const upstream = static_cast<const char*>(dy.getMemPtr()) + (example * positions + first) * out * element;
                const cublasStatus_t status = cublasGemmEx(handle.get(), CUBLAS_OP_N, CUBLAS_OP_T, in, out, end - first, &one, rows, type, in * stride,
                                                           upstream, type, out, &one, dw.getMemPtr<float>() + tap * in, CUDA_R_32F, taps * in, compute,
                                                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed: status " + std::to_string(static_cast<int>(status)));
                ++of.count;
            }
        }
    };
    for (int i = 0; i < 3; ++i) run();
    std::vector<double> us;
    for (int sample = 0; sample < 2 * samples + 1; ++sample) {
        stream.synchronize();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        Event start = stream.putEvent(true);
        run();
        Event stop = stream.putEvent(true, true);
        us.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start));
    }
    std::nth_element(us.begin(), us.begin() + samples, us.end());
    of.us = us[static_cast<size_t>(samples)];
    return of;
}

enum LayerPass : size_t { Forward, InputGradient, FilterGradient, kLayerPasses };
constexpr const char* kLayerPassNames[] = {"forward", "dX", "dW"};  // and --passes' options

// cuDNN's pass of a form that is a layer's pass.
inline ThorImplementation::CudnnConv2dProbePass passOf(const ConvolutionForm& form, LayerPass pass) {
    using Probe = ThorImplementation::CudnnConv2dProbePass;
    if (pass == FilterGradient) return Probe::BACKWARD_FILTER;
    return (pass == Forward) != form.turned ? Probe::FORWARD : Probe::BACKWARD_DATA;
}

using ThorImplementation::CudnnBehindPass;
struct Behind {
    const char* option;  // --behind's
    const char* name;    // behind the form's
    CudnnBehindPass step;
};
constexpr Behind kBehind[] = {
    {"nothing", "", CudnnBehindPass::NOTHING}, {"identity", " + identity", CudnnBehindPass::IDENTITY}, {"zeros", " + zero bias", CudnnBehindPass::ZERO_BIAS},
    {"relu", " + zero bias + ReLU", CudnnBehindPass::ZERO_BIAS_RELU}};  // the last for its time alone: an inference layer's graph

// A form on operands of its own.
class FormTimer {
   public:
    FormTimer(ConvolutionForm form, PlanRotation::DataType dtype, Stream& stream)
        : form_(std::move(form)),
          stream_(stream),
          x_(PlanRotation::randomGpuTensor(dtype, form_.x, stream)),
          y_(PlanRotation::randomGpuTensor(dtype, form_.y, stream)),
          w_(PlanRotation::randomGpuTensor(dtype, form_.w, stream)) {
        spec_.stride = form_.strides, spec_.dilation = form_.dilations;
        spec_.pre_padding = form_.pre_padding, spec_.post_padding = form_.post_padding;
        spec_.dtype = dtype;
        stream.synchronize();
    }

    // supported = false where cuDNN does not run it. fp32_out: what the pass writes is FP32.
    ThorImplementation::CudnnFusedConv1dProbeResult time(LayerPass pass, CudnnBehindPass behind, bool any_size, bool fp32_out = false) {
        using Probe = ThorImplementation::CudnnConv2dProbePass;
        spec_.pass = passOf(form_, pass);
        spec_.behind = behind;
        spec_.any_size = any_size;
        spec_.written_dtype.reset();
        if (!fp32_out) return ThorImplementation::probeCudnnConvNdPass(spec_, x_, w_, y_, stream_);
        spec_.written_dtype = PlanRotation::DataType::FP32;
        const std::vector<uint64_t>& dims = spec_.pass == Probe::FORWARD ? form_.y : spec_.pass == Probe::BACKWARD_DATA ? form_.x : form_.w;
        PlanRotation::Tensor written = PlanRotation::randomGpuTensor(PlanRotation::DataType::FP32, dims, stream_);
        const auto or_written = [&](Probe writes_it, PlanRotation::Tensor& tensor) -> PlanRotation::Tensor& { return spec_.pass == writes_it ? written : tensor; };
        return ThorImplementation::probeCudnnConvNdPass(spec_, or_written(Probe::BACKWARD_DATA, x_), or_written(Probe::BACKWARD_FILTER, w_),
                                                        or_written(Probe::FORWARD, y_), stream_);
    }

   private:
    ConvolutionForm form_;
    Stream& stream_;
    PlanRotation::Tensor x_, y_, w_;
    ThorImplementation::CudnnConvNdPassProbeSpec spec_;
};

}  // namespace ConvolutionForms
