#include "Utilities/Expression/RaggedMixConv1dDirect.h"

#include "Utilities/Expression/DirectConvSourceText.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Implementation/Tensor/TensorPlacement.h"

namespace ThorImplementation {

namespace {

// The engine as a test or a benchmark set it: 0 the environment's, else 1 + the RaggedMixKernels value.
std::atomic<uint32_t> mix_kernels_for_tests{0};

// A tensor's alignment and end padding, for dZ after the floats in one scratch (as DirectConvNdStage.cpp's backward).
constexpr uint64_t kTensorAlignmentBytes = 256;
constexpr uint64_t kTensorEndPaddingBytes = 128;

// Whether the pre-activation a training forward kept is read in place of Z summed again: where its dtype (the
// output's) keeps at least the precision of every tensor Z is summed from, x and the filter, which here are of one
// dtype (DirectConvNd::keptSumsAreRead, the rule the dense stages go by too).
bool keptSumsAreRead(const RaggedMixConv1dSpec& spec) { return DirectConvNd::keptSumsAreRead(spec.output_dtype, spec.dtype, spec.dtype); }

// The gradient kernel's spec for the gradients asked for (DirectConvNdStage.cpp's gradientSpecOf, on a mixing
// convolution): dZ is stored where dX reads it and where the gradient is several walks; dW is in the filter's dtype,
// as the GEMM engine's; the bias operand is dropped where dBias is not asked for. The derivative is the stage's, of
// what the stage gives beside dY:
//   - the forward's result (DerivativeFrom::RESULT): the result's derivative;
//   - the pre-activation the forward kept (DerivativeFrom::PREACTIVATION): the epilogue's own, where the kept sums are
//     read (keptSumsAreRead; DirectConvNd::derivativeAtTheKeptSums).
// Either is read as stored where DirectConvNd::derivativeFromResultByRule says a stored value is (a gradient of
// several kernels at Z) and those kernels exist, and where the filter is not held (a kernel that sums Z reads it).
// Else Z is summed again from x and the filter: the result's derivative of the result summed again
// (DirectConvNd::derivativeAtZAsTheResults: the same function, 0 at a tie of max(z, 0) as well), or the epilogue's
// own at Z.
// Throws std::invalid_argument for a backward without the filter that would read it: dX, or a derivative that no
// kernel takes from what is stored.
struct BackwardKernels {
    DirectConvNd::GradientSpec gradient;
    bool has_gradient_kernel = false;
    bool bias_gradient = false;
};

BackwardKernels backwardKernelsOf(const RaggedMixConv1dSpec& spec, const RaggedMixConv1dBackward::Gradients& gradients, bool filter_held) {
    const bool of_result = gradients.derivative_from == DirectConv1d::DerivativeFrom::RESULT;
    const bool given_is_read = of_result || keptSumsAreRead(spec);
    if (!filter_held && gradients.input) throw std::invalid_argument("A mixing convolution's gradient of x reads the filter.");
    BackwardKernels out;
    DirectConvNd::GradientSpec& g = out.gradient;
    g.forward = raggedMixConv1dDirectSpec(spec);
    if (of_result) {
        g.forward.epilogue = DirectConvNd::derivativeAtZAsTheResults(g.forward.epilogue);
    } else if (given_is_read) {
        g.forward.epilogue = DirectConvNd::derivativeAtTheKeptSums(g.forward.epilogue);
    }
    out.bias_gradient = gradients.bias && g.forward.epilogue.bias_operand >= 0;
    if (!out.bias_gradient) g.forward.epilogue.bias_operand = -1;
    const bool has_derivative = !g.forward.epilogue.derivative.empty();
    out.has_gradient_kernel = has_derivative || gradients.filter || out.bias_gradient;
    g.filter_gradient = gradients.filter || out.bias_gradient;
    g.filter_gradient_dtype = spec.dtype;
    g.bias_gradient_dtype = gradients.bias_dtype;
    g.store_dz = has_derivative && gradients.input;
    g.derivative_from_result = false;
    const auto storeDzWhereTheWalksNeedIt = [&](DirectConvNd::GradientSpec& candidate) {
        if (!has_derivative || !candidate.filter_gradient || candidate.store_dz) return;
        try {
            (void)DirectConvNd::gradientParts(candidate);
        } catch (const std::invalid_argument&) {
            candidate.store_dz = true;
        }
    };
    storeDzWhereTheWalksNeedIt(g);
    if (given_is_read && out.has_gradient_kernel && has_derivative && (!filter_held || DirectConvNd::derivativeFromResultByRule(g))) {
        DirectConvNd::GradientSpec at_stored = g;
        at_stored.derivative_from_result = true;
        at_stored.store_dz = has_derivative && gradients.input;
        storeDzWhereTheWalksNeedIt(at_stored);
        try {
            (void)DirectConvNd::gradientParts(at_stored);
            g = at_stored;
        } catch (const std::invalid_argument&) {
            // No kernels that read a stored value: Z's.
        }
    }
    if (!filter_held && has_derivative && !g.derivative_from_result)
        throw std::invalid_argument("A mixing convolution's backward kernels without the filter take the derivative from a stored value.");
    return out;
}

}  // namespace

RaggedMixKernels parseRaggedMixKernels(const char* text) {
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "rule") == 0) return RaggedMixKernels::RULE;
    if (std::strcmp(text, "gemm") == 0) return RaggedMixKernels::GEMM;
    throw std::invalid_argument(std::string("THOR_RAGGED_MIX_KERNELS is rule or gemm, not \"") + text + "\".");
}

RaggedMixKernels raggedMixKernels() {
    const uint32_t set = mix_kernels_for_tests.load();
    if (set != 0) return static_cast<RaggedMixKernels>(set - 1U);
    static const RaggedMixKernels from_environment = parseRaggedMixKernels(std::getenv("THOR_RAGGED_MIX_KERNELS"));
    return from_environment;
}

void setRaggedMixKernelsForTests(std::optional<RaggedMixKernels> kernels) {
    mix_kernels_for_tests.store(kernels.has_value() ? 1U + static_cast<uint32_t>(kernels.value()) : 0U);
}

DirectConvNd::ForwardSpec raggedMixConv1dDirectSpec(const RaggedMixConv1dSpec& spec) {
    if (spec.groups == 0 || spec.input_channels == 0 || spec.output_channels == 0 || spec.input_channels % spec.groups != 0 ||
        spec.output_channels % spec.groups != 0 || spec.kernel_width == 0 || spec.dilation == 0)
        throw std::invalid_argument("A mixing convolution's groups divide its channels, and its width and dilation are not 0.");
    const uint64_t inputs_per_group = spec.input_channels / spec.groups;
    const uint64_t outputs_per_group = spec.output_channels / spec.groups;
    if (inputs_per_group > std::numeric_limits<uint32_t>::max() || outputs_per_group > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("A mixing convolution's channels a group overflow uint32_t.");
    DirectConvNd::ForwardSpec out;
    out.input_dtype = spec.dtype;
    out.filter_dtype = spec.dtype;
    out.output_dtype = spec.output_dtype;
    out.channels = spec.output_channels;
    out.channels_per_group = static_cast<uint32_t>(inputs_per_group);
    out.outputs_per_group = static_cast<uint32_t>(outputs_per_group);
    // A sequence: the rows' values on the walked axis and a last axis of one position and one tap. A row's length is
    // its offsets'.
    out.input_size = {1, 1};
    out.output_size = {1, 1};
    out.kernel = {spec.kernel_width, 1};
    out.stride = {1, 1};
    out.dilation = {spec.dilation, 1};
    out.pre_padding = {spec.pre_padding, 0};
    out.epilogue = spec.epilogue;
    out.filter_transposed = true;  // [C_in, R * m], as the GEMM reads it
    out.ragged = DirectConvNd::ForwardSpec::Ragged{spec.offsets_dtype};
    return out;
}

namespace {

// The forward's spec: the convolution's, keeping its sums in y's dtype where the plan keeps the pre-activation.
DirectConvNd::ForwardSpec forwardSpecOf(const RaggedMixConv1dSpec& spec, bool keep_preactivation) {
    DirectConvNd::ForwardSpec forward = raggedMixConv1dDirectSpec(spec);
    if (keep_preactivation) forward.kept_sums = spec.output_dtype;
    return forward;
}

}  // namespace

bool raggedMixConv1dForwardOnDirectKernels(const RaggedMixConv1dSpec& spec, bool keep_preactivation) {
    if (raggedMixKernels() == RaggedMixKernels::GEMM) return false;
    // The kernels store an FP8 output under a scale with its amax (DirectConvFp8Store), which a mixing stage does not
    // give them yet: such a stage stays on the GEMMs.
    if (!DirectConvText::isValueDType(spec.output_dtype)) return false;
    try {
        const DirectConvNd::ForwardSpec forward = forwardSpecOf(spec, keep_preactivation);
        DirectConvNd::validate(forward);
        for (const DirectConvNd::ForwardSpec& part : DirectConvNd::forwardParts(forward)) (void)DirectConvNd::forwardLayout(part);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool raggedMixConv1dBackwardOnDirectKernels(const RaggedMixConv1dSpec& spec, const RaggedMixConv1dBackward::Gradients& gradients, bool filter_held) {
    if (raggedMixKernels() == RaggedMixKernels::GEMM) return false;
    if (!gradients.input && !gradients.filter && !gradients.bias) return false;
    try {
        const BackwardKernels kernels = backwardKernelsOf(spec, gradients, filter_held);
        DirectConvNd::validate(kernels.gradient.forward);
        if (kernels.has_gradient_kernel) (void)DirectConvNd::gradientParts(kernels.gradient);
        if (gradients.input) {
            for (const DirectConvNd::ForwardSpec& dx : DirectConvNd::inputGradientSpecs(kernels.gradient.forward)) {
                for (const DirectConvNd::ForwardSpec& part : DirectConvNd::forwardParts(dx)) (void)DirectConvNd::forwardLayout(part);
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool raggedMixConv1dBackwardReadsTheStoredValue(const RaggedMixConv1dSpec& spec,
                                                const RaggedMixConv1dBackward::Gradients& gradients,
                                                bool filter_held) {
    if (!raggedMixConv1dBackwardOnDirectKernels(spec, gradients, filter_held)) return false;
    return backwardKernelsOf(spec, gradients, filter_held).gradient.derivative_from_result;
}

RaggedMixConv1dDirectForward::RaggedMixConv1dDirectForward(const RaggedMixConv1dSpec& spec, bool keep_preactivation, int device_num)
    : spec_(spec), device_num_(device_num), keeps_preactivation_(keep_preactivation) {
    // The partial sums are the same with the kept sums as without: only the kernel that stores y differs.
    partial_elements_ = DirectConvNdForward::partialElementsOf(forwardSpecOf(spec, keep_preactivation), spec.capacity);
    if (partial_elements_ > std::numeric_limits<uint64_t>::max() / sizeof(float))
        throw std::overflow_error("A mixing convolution's forward scratch overflows uint64_t.");
    // A forward that keeps nothing has one kernel, compiled now. One that keeps its pre-activation waits to be told
    // whether a plan reads it (prepare): the keeping kernel is slower than the other even where it stores nothing.
    if (!keep_preactivation) prepare(false);
}

const DirectConvNdForward& RaggedMixConv1dDirectForward::kernel(bool stores_preactivation) const {
    if (stores_preactivation && !keeps_preactivation_)
        throw std::invalid_argument("A mixing convolution's forward takes a pre-activation only where it was built to keep it.");
    std::unique_ptr<DirectConvNdForward>& kernels = stores_preactivation ? keeping_ : plain_;
    // A compile that throws leaves the flag unset: the next call compiles again.
    std::call_once(stores_preactivation ? keeping_once_ : plain_once_, [&] {
        kernels = std::make_unique<DirectConvNdForward>(forwardSpecOf(spec_, stores_preactivation), device_num_);
        (stores_preactivation ? keeping_ready_ : plain_ready_).store(true, std::memory_order_release);
    });
    return *kernels;
}

void RaggedMixConv1dDirectForward::prepare(bool stores_preactivation) const { (void)kernel(stores_preactivation); }

bool RaggedMixConv1dDirectForward::prepared(bool stores_preactivation) const {
    return (stores_preactivation ? keeping_ready_ : plain_ready_).load(std::memory_order_acquire);
}

uintptr_t RaggedMixConv1dDirectForward::kernelFunction(bool stores_preactivation) const {
    return prepared(stores_preactivation) ? (stores_preactivation ? keeping_ : plain_)->kernelFunction() : 0;
}

void RaggedMixConv1dDirectForward::run(const Tensor& x,
                                       const Tensor& offsets,
                                       const Tensor& filter,
                                       const std::vector<Tensor>& channel_operands,
                                       Tensor& y,
                                       Tensor* preactivation,
                                       const Tensor* scratch,
                                       uint64_t active_values,
                                       uint64_t num_rows,
                                       Stream& stream) const {
    if (!keeps_preactivation_ && preactivation != nullptr)
        throw std::invalid_argument("A mixing convolution's forward takes a pre-activation only where it was built to keep it.");
    if (active_values == 0) return;
    // The kernels that store the sums where the run has a tensor for them, else those that store y alone.
    const DirectConvNdForward& forward = kernel(preactivation != nullptr);
    if (partial_elements_ == 0) {
        forward.runRagged(x, offsets, filter, channel_operands, y, active_values, num_rows, stream, nullptr, preactivation);
        return;
    }
    if (scratch == nullptr || scratch->getArraySizeInBytes() < scratchBytes())
        throw std::runtime_error("A mixing convolution's forward scratch is smaller than its kernels need.");
    Tensor partial = Tensor::startOfAllocation(*scratch, TensorDescriptor(DataType::FP32, {partial_elements_}));
    forward.runRagged(x, offsets, filter, channel_operands, y, active_values, num_rows, stream, &partial, preactivation);
}

RaggedMixConv1dDirectBackward::RaggedMixConv1dDirectBackward(const RaggedMixConv1dSpec& spec,
                                                             const RaggedMixConv1dBackward::Gradients& gradients,
                                                             bool filter_held,
                                                             int device_num)
    : output_dtype_(spec.output_dtype), capacity_(spec.capacity), output_channels_(spec.output_channels) {
    if (!gradients.input && !gradients.filter && !gradients.bias)
        throw std::invalid_argument("A mixing convolution's backward has no gradient to write.");
    const BackwardKernels kernels = backwardKernelsOf(spec, gradients, filter_held);
    bias_gradient_ = kernels.bias_gradient;
    from_stored_ = kernels.gradient.derivative_from_result;
    if (kernels.has_gradient_kernel) {
        gradient_ = std::make_unique<DirectConvNdGradient>(kernels.gradient, device_num);
        float_elements_ = gradient_->scratchElements(capacity_);
        if (gradient_->storesDz()) {
            if (capacity_ != 0 && output_channels_ > std::numeric_limits<uint64_t>::max() / capacity_)
                throw std::overflow_error("A mixing convolution's dZ overflows uint64_t.");
            dz_bytes_ = TensorDescriptor(output_dtype_, {capacity_, output_channels_}).getArraySizeInBytes();
        }
        if (!gradients.filter && kernels.bias_gradient) {
            // dBias without dW: the finish writes both.
            const uint64_t filter_columns = static_cast<uint64_t>(spec.kernel_width) * (spec.output_channels / spec.groups);
            filter_gradient_unused_ = Tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, device_num),
                                             TensorDescriptor(spec.dtype, {spec.input_channels, filter_columns}));
        }
    }
    if (gradients.input) {
        input_gradient_ = std::make_unique<DirectConvNdInputGradient>(kernels.gradient.forward, device_num);
        // dX's kernels run after the gradient's, in the same floats.
        float_elements_ = std::max(float_elements_, input_gradient_->partialElements(capacity_));
    }
    if (float_elements_ > (std::numeric_limits<uint64_t>::max() - kTensorEndPaddingBytes - kTensorAlignmentBytes) / sizeof(float))
        throw std::overflow_error("A mixing convolution's backward scratch overflows uint64_t.");
    const uint64_t float_bytes = float_elements_ * sizeof(float);
    if (dz_bytes_ != 0 && float_bytes != 0) {
        // dZ after the floats, as a tensor of its own: on a tensor's alignment, a tensor's end padding past them.
        dz_offset_ = (float_bytes + kTensorEndPaddingBytes + kTensorAlignmentBytes - 1) / kTensorAlignmentBytes * kTensorAlignmentBytes;
    }
    if (dz_bytes_ > std::numeric_limits<uint64_t>::max() - dz_offset_)
        throw std::overflow_error("A mixing convolution's backward scratch overflows uint64_t.");
}

const std::string& RaggedMixConv1dDirectBackward::kernelSource() const {
    return gradient_ ? gradient_->source() : input_gradient_->kernels().back()->source();
}

void RaggedMixConv1dDirectBackward::run(const Tensor& derivative_at,
                                        const Tensor& dy,
                                        const Tensor& x,
                                        const Tensor& offsets,
                                        const Tensor& filter,
                                        const std::vector<Tensor>& channel_operands,
                                        Tensor* dx,
                                        Tensor* dw,
                                        Tensor* dbias,
                                        const Tensor* scratch,
                                        uint64_t active_values,
                                        uint64_t num_rows,
                                        Stream& stream) const {
    if (active_values == 0) throw std::invalid_argument("A mixing convolution's backward kernels run on a batch with values.");
    if ((input_gradient_ != nullptr) != (dx != nullptr))
        throw std::invalid_argument("A mixing convolution's backward takes dX exactly where it was built for it.");
    Tensor floats;  // the sums' sets and the partial sums of a filter taken in parts, one after another
    Tensor dz;
    if (scratchBytes() != 0) {
        if (scratch == nullptr || scratch->getArraySizeInBytes() < scratchBytes())
            throw std::runtime_error("A mixing convolution's backward scratch is smaller than its kernels need.");
        if (float_elements_ != 0) floats = Tensor::startOfAllocation(*scratch, TensorDescriptor(DataType::FP32, {float_elements_}));
        if (dz_bytes_ != 0) {
            const TensorDescriptor dz_descriptor(output_dtype_, {capacity_, output_channels_});
            if (dz_offset_ == 0) {
                dz = Tensor::startOfAllocation(*scratch, dz_descriptor);
            } else {
                // Past the floats, in the same buffer, which the tensor keeps alive.
                Tensor allocation = *scratch;
                dz = Tensor::onBorrowedMemory(allocation.getPlacement(), dz_descriptor,
                                              static_cast<uint8_t*>(allocation.getMemPtr<void>()) + dz_offset_, std::make_shared<Tensor>(allocation));
            }
        }
    }
    if (gradient_) {
        // Left uninitialized where the kernel does not write them.
        Tensor dw_tensor;
        if (dw != nullptr) {
            dw_tensor = *dw;
        } else if (filter_gradient_unused_.has_value()) {
            dw_tensor = filter_gradient_unused_.value();
        }
        Tensor dbias_tensor;
        if (dbias != nullptr) dbias_tensor = *dbias;
        gradient_->runRagged(x, offsets, filter, channel_operands, dy, dz, dw_tensor, dbias_tensor, floats, active_values, num_rows, stream,
                             from_stored_ ? &derivative_at : nullptr);
    }
    if (input_gradient_) {
        // dZ where the gradient kernel stored it; dY is dZ where the epilogue has no derivative.
        input_gradient_->runRagged(dz_bytes_ != 0 ? dz : dy, offsets, filter, *dx, active_values, num_rows, stream,
                                   float_elements_ != 0 ? &floats : nullptr);
    }
}

}  // namespace ThorImplementation
