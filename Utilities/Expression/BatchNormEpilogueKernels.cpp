#include "Utilities/Expression/BatchNormEpilogueKernels.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernelsText.h"

#include <sstream>
#include <stdexcept>

namespace ThorImplementation {
namespace {

constexpr uint32_t kThreadsPerBlock = 256;

void replaceAll(std::string& text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
        text.replace(at, from.size(), to);
}

// A line of the epilogue's text with the pre-activation named `acc`. One value a call of the function it goes into, so
// the names the statements declare need no suffix.
std::string line(std::string text) {
    replaceAll(text, "{acc}", "acc");
    replaceAll(text, "{j}", "");
    if (text.find("{e") != std::string::npos || text.find("{v") != std::string::npos || text.find("{y}") != std::string::npos)
        throw std::invalid_argument("A batch normalization epilogue reads only the normalized value: " + text);
    return text;
}

// The kernel's name in BatchNormKernels.cuh.
const char* textName(BatchNormEpilogueKernel kernel) {
    switch (kernel) {
        case BatchNormEpilogueKernel::Apply:
            return "batchNormApplyKernel";
        case BatchNormEpilogueKernel::BackwardSums:
            return "batchNormBackwardSumsKernel";
        case BatchNormEpilogueKernel::BackwardApply:
            return "batchNormBackwardApplyKernel";
    }
    throw std::invalid_argument("Unknown batch normalization epilogue kernel.");
}

uint32_t packetElements(DataType dtype, BatchNormKernelForm form) {
    if (form == BatchNormKernelForm::Elements)
        return 1;
    return dtype == DataType::FP32 ? 4 : 8;
}

}  // namespace

bool batchNormKernelsTakeEpilogue(const Expression& epilogue) {
    try {
        const DirectConv1d::Epilogue text = directConv1dKernelEpilogue(epilogue, DirectConv1dBias{0.0});
        return text.channel_operands.empty() && text.value_operands.empty();
    } catch (const std::exception&) {
        return false;  // not pointwise in z alone, or a derivative the kernels cannot compute
    }
}

std::string batchNormEpilogueKernelName(BatchNormEpilogueKernel kernel) {
    switch (kernel) {
        case BatchNormEpilogueKernel::Apply:
            return "thor_batchnorm_apply";
        case BatchNormEpilogueKernel::BackwardSums:
            return "thor_batchnorm_backward_sums";
        case BatchNormEpilogueKernel::BackwardApply:
            return "thor_batchnorm_backward_apply";
    }
    throw std::invalid_argument("Unknown batch normalization epilogue kernel.");
}

namespace {

// The epilogue as the kernels take it (BatchNormKernels.cuh, EPILOGUE).
std::string epilogueText(const DirectConv1d::Epilogue& epilogue) {
    if (!epilogue.channel_operands.empty() || !epilogue.value_operands.empty())
        throw std::invalid_argument("A batch normalization epilogue takes no operands: it reads only the normalized value.");
    std::ostringstream ss;
    ss << "// The activation: its value and its derivative at the normalized value acc.\n";
    ss << "struct Epilogue {\n";
    ss << "    static __device__ __forceinline__ float result(float acc) {\n";
    for (const std::string& statement : epilogue.statements)
        ss << "        " << line(statement) << "\n";
    ss << "        return " << line(epilogue.result) << ";\n";
    ss << "    }\n";
    ss << "    static __device__ __forceinline__ float derivative(float acc) {\n";
    if (epilogue.derivative.empty()) {
        ss << "        return 1.0f;\n";
    } else {
        for (const std::string& statement : epilogue.derivative_statements)
            ss << "        " << line(statement) << "\n";
        ss << "        return " << line(epilogue.derivative) << ";\n";
    }
    ss << "    }\n";
    ss << "};\n\n";
    return ss.str();
}

}  // namespace

std::string batchNormEpilogueKernelSource(const DirectConv1d::Epilogue& epilogue,
                                          DataType dtype,
                                          BatchNormKernelForm form,
                                          BatchNormEpilogueKernel kernel) {
    KernelStitcher::KernelSource source = annotatedKernel(thor::batchnorm::kHeaderSource, textName(kernel),
                                                          {batchNormElementType(dtype), std::to_string(packetElements(dtype, form)), "Epilogue"});
    source.prelude = epilogueText(epilogue) + source.prelude;
    return standaloneSource(source, batchNormEpilogueKernelName(kernel), {dtype});
}

BatchNormEpilogueKernels::BatchNormEpilogueKernels(const Expression& epilogue,
                                                   DataType dtype,
                                                   BatchNormKernelForm form,
                                                   int deviceNum,
                                                   bool withBackward)
    : dtype_(dtype), form_(form), deviceNum_(deviceNum), withBackward_(withBackward) {
    // No bias: the normalization's shift is in z already.
    const DirectConv1d::Epilogue text = directConv1dKernelEpilogue(epilogue, DirectConv1dBias{0.0});
    epilogue_ = epilogueText(text);
    const auto compile = [&](BatchNormEpilogueKernel kernel, uint32_t tensors) {
        return compileDirectKernel(batchNormEpilogueKernelSource(text, dtype, form, kernel), batchNormEpilogueKernelName(kernel), tensors,
                                   deviceNum, kThreadsPerBlock);
    };
    apply_ = compile(BatchNormEpilogueKernel::Apply, 3);
    if (withBackward) {
        try {
            backwardSums_ = compile(BatchNormEpilogueKernel::BackwardSums, 8);
            backwardApply_ = compile(BatchNormEpilogueKernel::BackwardApply, 4);
        } catch (...) {
            releaseDirectKernel(backwardSums_);
            releaseDirectKernel(apply_);
            throw;
        }
    }
}

BatchNormEpilogueKernels::~BatchNormEpilogueKernels() {
    releaseDirectKernel(backwardApply_);
    releaseDirectKernel(backwardSums_);
    releaseDirectKernel(apply_);
}

void BatchNormEpilogueKernels::requirePlan(const BatchNormKernelPlan& plan) const {
    if (plan.dtype != dtype_ || plan.form != form_ || plan.gpuNum != deviceNum_)
        throw std::invalid_argument("Thor batch normalization: the plan is not of the epilogue kernels' type, form and GPU.");
}

FusableKernel BatchNormEpilogueKernels::fusableApply(const BatchNormKernelPlan& plan, const BatchNormApplyFusion& apply) const {
    requirePlan(plan);
    return fusableBatchNormApply(plan, apply, epilogue_);
}

FusableKernel BatchNormEpilogueKernels::fusableBackwardSums(const BatchNormKernelPlan& plan, const BatchNormBackwardSumsFusion& sums) const {
    requirePlan(plan);
    return fusableBatchNormBackwardSums(plan, sums, epilogue_);
}

FusableKernel BatchNormEpilogueKernels::fusableBackwardApply(const BatchNormKernelPlan& plan, const BatchNormBackwardApplyFusion& apply) const {
    requirePlan(plan);
    return fusableBatchNormBackwardApply(plan, apply, epilogue_);
}

void BatchNormEpilogueKernels::apply(const BatchNormKernelPlan& plan, const Tensor& x, Tensor& y, const Tensor& workspace, Stream stream) const {
    requirePlan(plan);
    requireBatchNormRows(plan, x, x, "x");
    requireBatchNormRows(plan, y, x, "y");
    const BatchNormWorkspaceView view = batchNormWorkspaceView(plan, workspace, x);
    BatchNormPartition part = batchNormPartition(plan);
    const void* xPointer = x.getMemPtr();
    void* yPointer = y.getMemPtr();
    const float* coef = view.coef;
    void* arguments[] = {&xPointer, &yPointer, &coef, &part};
    ScopedGpu scopedGpu(deviceNum_);
    CU_CHECK(cuLaunchKernel(apply_.function, plan.statsBlocks, plan.samples, 1, kThreadsPerBlock, 1, 1, 0, stream.getStream(), arguments,
                            nullptr));
}

void BatchNormEpilogueKernels::forwardTraining(const BatchNormKernelPlan& plan,
                                               const Tensor& x,
                                               Tensor& y,
                                               const Tensor& gamma,
                                               const Tensor& beta,
                                               Tensor& runningMean,
                                               Tensor& runningVariance,
                                               Tensor& saveMean,
                                               Tensor& saveInvStd,
                                               double exponentialAverageFactor,
                                               double epsilon,
                                               const Tensor& workspace,
                                               Stream stream) const {
    requirePlan(plan);
    requireBatchNormRows(plan, y, x, "y");
    launchBatchNormStatistics(plan, x, gamma, beta, runningMean, runningVariance, saveMean, saveInvStd, exponentialAverageFactor, epsilon,
                              workspace, stream);
    apply(plan, x, y, workspace, stream);
}

void BatchNormEpilogueKernels::instanceNormForward(const BatchNormKernelPlan& plan,
                                                   const Tensor& x,
                                                   Tensor& y,
                                                   const Tensor& gamma,
                                                   const Tensor& beta,
                                                   Tensor& saveMean,
                                                   Tensor& saveInvStd,
                                                   double epsilon,
                                                   const Tensor& workspace,
                                                   Stream stream) const {
    requirePlan(plan);
    requireBatchNormRows(plan, y, x, "y");
    launchBatchNormSampleStatistics(plan, x, gamma, beta, saveMean, saveInvStd, epsilon, workspace, stream);
    apply(plan, x, y, workspace, stream);
}

void BatchNormEpilogueKernels::forwardInference(const BatchNormKernelPlan& plan,
                                                const Tensor& x,
                                                Tensor& y,
                                                const Tensor& gamma,
                                                const Tensor& beta,
                                                const Tensor& runningMean,
                                                const Tensor& runningVariance,
                                                double epsilon,
                                                const Tensor& workspace,
                                                Stream stream) const {
    requirePlan(plan);
    requireBatchNormRows(plan, x, x, "x");
    requireBatchNormRows(plan, y, x, "y");
    launchBatchNormInferenceCoefficients(plan, x, gamma, beta, runningMean, runningVariance, epsilon, workspace, stream);
    apply(plan, x, y, workspace, stream);
}

void BatchNormEpilogueKernels::backward(const BatchNormKernelPlan& plan,
                                        const Tensor& x,
                                        const Tensor& dy,
                                        std::optional<Tensor> dx,
                                        const Tensor& gamma,
                                        const Tensor& beta,
                                        const Tensor& saveMean,
                                        const Tensor& saveInvStd,
                                        Tensor& dGamma,
                                        Tensor& dBeta,
                                        const Tensor& workspace,
                                        Stream stream,
                                        bool summed) const {
    requirePlan(plan);
    if (!withBackward_)
        throw std::runtime_error("Thor batch normalization: these epilogue kernels were compiled without the backward.");
    requireBatchNormRows(plan, x, x, "x");
    requireBatchNormRows(plan, dy, x, "dy");
    if (dx.has_value())
        requireBatchNormRows(plan, dx.value(), x, "dx");
    const BatchNormWorkspaceView view = batchNormWorkspaceView(plan, workspace, x);
    BatchNormPartition part = batchNormPartition(plan);
    const void* xPointer = x.getMemPtr();
    const void* dyPointer = dy.getMemPtr();
    if (!summed) {
        // The sums read gamma, beta and the saved statistics; the finish checks them (FP32, [channels], x's GPU).
        for (const Tensor* tensor : {&gamma, &beta, &saveMean, &saveInvStd}) {
            if (!tensor->isInitialized() || tensor->getDataType() != DataType::FP32 || tensor->getTotalNumElements() < plan.channels ||
                tensor->getPlacement() != x.getPlacement())
                throw std::invalid_argument("Thor batch normalization: gamma, beta and the saved statistics must be FP32 [channels] on x's GPU.");
        }
        THOR_THROW_IF_FALSE(stream.getGpuNum() == x.getPlacement().getDeviceNum());
        const float* gammaPointer = gamma.getMemPtr<float>();
        const float* betaPointer = beta.getMemPtr<float>();
        const float* meanPointer = saveMean.getMemPtr<float>();
        const float* invStdPointer = saveInvStd.getMemPtr<float>();
        float* partialG = view.partialA;
        float* partialGX = view.partialB;
        void* arguments[] = {&xPointer, &dyPointer, &gammaPointer, &betaPointer, &meanPointer, &invStdPointer, &partialG, &partialGX, &part};
        ScopedGpu scopedGpu(deviceNum_);
        CU_CHECK(cuLaunchKernel(backwardSums_.function, plan.statsBlocks, plan.samples, 1, kThreadsPerBlock, 1, 1, 0, stream.getStream(), arguments,
                                nullptr));
    }
    launchBatchNormBackwardFinish(plan, x, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    if (!dx.has_value())
        return;  // the parameter gradients alone
    launchBackwardApply(plan, x, dy, dx.value(), workspace, stream);
}

void BatchNormEpilogueKernels::backwardOnRunningStatistics(const BatchNormKernelPlan& plan,
                                                           const Tensor& x,
                                                           const Tensor& dy,
                                                           Tensor& dx,
                                                           const Tensor& gamma,
                                                           const Tensor& beta,
                                                           const Tensor& runningMean,
                                                           const Tensor& runningVariance,
                                                           double epsilon,
                                                           const Tensor& workspace,
                                                           Stream stream) const {
    requirePlan(plan);
    if (!withBackward_)
        throw std::runtime_error("Thor batch normalization: these epilogue kernels were compiled without the backward.");
    requireBatchNormRows(plan, x, x, "x");
    requireBatchNormRows(plan, dy, x, "dy");
    requireBatchNormRows(plan, dx, x, "dx");
    launchBatchNormRunningBackwardCoefficients(plan, x, gamma, beta, runningMean, runningVariance, epsilon, workspace, stream);
    launchBackwardApply(plan, x, dy, dx, workspace, stream);
}

// The caller has checked the plan and the tensors. dx = a * g - k2 - xhat * k3 from the workspace's coefficients.
void BatchNormEpilogueKernels::launchBackwardApply(const BatchNormKernelPlan& plan,
                                                   const Tensor& x,
                                                   const Tensor& dy,
                                                   Tensor& dx,
                                                   const Tensor& workspace,
                                                   Stream& stream) const {
    const BatchNormWorkspaceView view = batchNormWorkspaceView(plan, workspace, x);
    BatchNormPartition part = batchNormPartition(plan);
    const void* xPointer = x.getMemPtr();
    const void* dyPointer = dy.getMemPtr();
    void* dxPointer = dx.getMemPtr();
    const float* coef = view.coef;
    void* arguments[] = {&xPointer, &dyPointer, &dxPointer, &coef, &part};
    ScopedGpu scopedGpu(deviceNum_);
    CU_CHECK(cuLaunchKernel(backwardApply_.function, plan.statsBlocks, plan.samples, 1, kThreadsPerBlock, 1, 1, 0, stream.getStream(), arguments,
                            nullptr));
}

}  // namespace ThorImplementation
