// BoxIouLossExpression (the Expression form of the box IoU losses, with CustomLoss's AutoDiff gradient) against the
// BoxIoU kernel it replaced, ported here to the host: the kernel's formula with its forward-mode dual numbers (D4), so
// its ties too, where its min and max give the whole derivative to their first operand. The loss and the prediction
// gradient, every kind, [batch, 4] and [batch, boxes, 4], FP32, FP16 and BF16. The expression matched the kernel
// itself on the GPU (zips 2333-2338) before the kernel was deleted.

#include "DeepLearning/Implementation/Layers/Loss.h"
#include "DeepLearning/Implementation/Layers/Loss/BoxIouLossExpression.h"
#include "DeepLearning/Implementation/Layers/Loss/LossGradientExpression.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpuPlacement(TensorPlacement::MemDevices::GPU, 0);
constexpr float kEps = 1.0e-7f;

bool haveGpu() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

Tensor gpuTensor(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor host(cpuPlacement, TensorDescriptor(dtype, dims));
    for (uint64_t i = 0; i < values.size(); ++i) {
        if (dtype == DataType::FP16) {
            host.getMemPtr<half>()[i] = __float2half_rn(values[i]);
        } else if (dtype == DataType::BF16) {
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(values[i]);
        } else {
            host.getMemPtr<float>()[i] = values[i];
        }
    }
    Tensor device(gpuPlacement, host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<float> hostValues(const Tensor& device, Stream& stream) {
    Tensor host = device.clone(cpuPlacement);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    std::vector<float> values(host.getTotalNumElements());
    for (uint64_t i = 0; i < values.size(); ++i) {
        values[i] = host.getDataType() == DataType::FP16   ? __half2float(host.getMemPtr<half>()[i])
                    : host.getDataType() == DataType::BF16 ? __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i])
                                                           : host.getMemPtr<float>()[i];
    }
    return values;
}

// Hand-picked ties first (each coordinate tied in turn, the same box, a degenerate label, disjoint boxes, one box inside
// the other), then random boxes on a 1/4 grid (exact in FP16), a quarter of them with a tied coordinate.
void makeBoxes(uint64_t boxes, std::vector<float>& predictions, std::vector<float>& labels) {
    const std::vector<std::vector<float>> fixed = {
        {1, 1, 5, 5, 1, 2, 6, 7},  {1, 1, 5, 5, 0, 1, 6, 7},  {1, 1, 5, 5, 0, 0, 5, 7},  {1, 1, 5, 5, 0, 0, 6, 5},
        {1, 1, 5, 5, 1, 1, 5, 5},  {1, 1, 5, 5, 2, 2, 2, 4},  {1, 1, 3, 3, 4, 1, 6, 3},  {0, 0, 8, 8, 2, 2, 4, 4},
        {2, 2, 4, 4, 0, 0, 8, 8},  {1, 1, 5, 5, 5, 1, 9, 5},
    };
    predictions.assign(4 * boxes, 0.0f);
    labels.assign(4 * boxes, 0.0f);
    std::mt19937 rng(2331);
    std::uniform_int_distribution<int> corner(0, 120);
    std::uniform_int_distribution<int> extent(1, 80);
    std::uniform_int_distribution<int> shift(-8, 8);
    std::uniform_int_distribution<int> form(0, 7);
    for (uint64_t b = 0; b < boxes; ++b) {
        float p[4];
        float t[4];
        if (b < fixed.size()) {
            for (int c = 0; c < 4; ++c) {
                p[c] = fixed[b][c];
                t[c] = fixed[b][4 + c];
            }
        } else {
            p[0] = corner(rng) * 0.25f;
            p[1] = corner(rng) * 0.25f;
            p[2] = p[0] + extent(rng) * 0.25f;
            p[3] = p[1] + extent(rng) * 0.25f;
            for (int c = 0; c < 4; ++c) t[c] = p[c] + shift(rng) * 0.25f;
            const int f = form(rng);
            if (f < 4) t[f] = p[f];
            if (t[2] <= t[0]) t[2] = t[0] + 0.25f;
            if (t[3] <= t[1]) t[3] = t[1] + 0.25f;
        }
        for (int c = 0; c < 4; ++c) {
            predictions[4 * b + c] = p[c];
            labels[4 * b + c] = t[c];
        }
    }
}

// The value stored in dtype.
float stored(DataType dtype, float value) {
    if (dtype == DataType::FP16) return __half2float(__float2half_rn(value));
    if (dtype == DataType::BF16) return __bfloat162float(__float2bfloat16_rn(value));
    return value;
}

// The deleted kernel's dual numbers: a value and its derivative by each of the prediction's four coordinates.
struct D4 {
    float v = 0.0f;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};
D4 constant(float value) {
    D4 r;
    r.v = value;
    return r;
}
D4 variable(float value, int coordinate) {
    D4 r = constant(value);
    r.g[coordinate] = 1.0f;
    return r;
}
D4 operator+(const D4& a, const D4& b) {
    D4 r;
    r.v = a.v + b.v;
    for (int i = 0; i < 4; ++i) r.g[i] = a.g[i] + b.g[i];
    return r;
}
D4 operator+(const D4& a, float b) { return a + constant(b); }
D4 operator-(const D4& a, const D4& b) {
    D4 r;
    r.v = a.v - b.v;
    for (int i = 0; i < 4; ++i) r.g[i] = a.g[i] - b.g[i];
    return r;
}
D4 operator-(float a, const D4& b) { return constant(a) - b; }
D4 operator*(const D4& a, const D4& b) {
    D4 r;
    r.v = a.v * b.v;
    for (int i = 0; i < 4; ++i) r.g[i] = a.g[i] * b.v + a.v * b.g[i];
    return r;
}
D4 operator*(const D4& a, float b) {
    D4 r;
    r.v = a.v * b;
    for (int i = 0; i < 4; ++i) r.g[i] = a.g[i] * b;
    return r;
}
D4 operator/(const D4& a, const D4& b) {
    D4 r;
    const float invB = 1.0f / b.v;
    const float invB2 = invB * invB;
    r.v = a.v * invB;
    for (int i = 0; i < 4; ++i) r.g[i] = (a.g[i] * b.v - a.v * b.g[i]) * invB2;
    return r;
}
D4 dmin(const D4& a, const D4& b) { return (a.v <= b.v) ? a : b; }
D4 dmax(const D4& a, const D4& b) { return (a.v >= b.v) ? a : b; }
D4 positiveLength(const D4& hi, const D4& lo) { return dmax(hi - lo, constant(0.0f)); }
D4 square(const D4& value) { return value * value; }
D4 datan(const D4& value) {
    D4 r;
    r.v = std::atan(value.v);
    const float scale = 1.0f / (1.0f + value.v * value.v);
    for (int i = 0; i < 4; ++i) r.g[i] = value.g[i] * scale;
    return r;
}

// The kernel's training path for one box: the loss and its gradient by the prediction.
D4 kernelReference(BoxIouExpressionKind kind, const float* prediction, const float* label, float eps) {
    const D4 px1 = variable(prediction[0], 0), py1 = variable(prediction[1], 1), px2 = variable(prediction[2], 2),
             py2 = variable(prediction[3], 3);
    const D4 tx1 = constant(label[0]), ty1 = constant(label[1]), tx2 = constant(label[2]), ty2 = constant(label[3]);
    const D4 pW = positiveLength(px2, px1), pH = positiveLength(py2, py1);
    const D4 tW = positiveLength(tx2, tx1), tH = positiveLength(ty2, ty1);
    const D4 pArea = pW * pH, tArea = tW * tH;
    const D4 interW = positiveLength(dmin(px2, tx2), dmax(px1, tx1));
    const D4 interH = positiveLength(dmin(py2, ty2), dmax(py1, ty1));
    const D4 interArea = interW * interH;
    const D4 unionArea = dmax(pArea + tArea - interArea, constant(eps));
    const D4 iou = interArea / (unionArea + eps);
    const D4 enclosingW = positiveLength(dmax(px2, tx2), dmin(px1, tx1));
    const D4 enclosingH = positiveLength(dmax(py2, ty2), dmin(py1, ty1));
    const D4 enclosingArea = dmax(enclosingW * enclosingH, constant(eps));
    const D4 enclosingDiagSq = dmax(square(enclosingW) + square(enclosingH) + eps, constant(eps));
    D4 loss = 1.0f - iou;
    if (kind == BoxIouExpressionKind::GIOU) {
        loss = loss + ((enclosingArea - unionArea) / (enclosingArea + eps));
    } else if (kind == BoxIouExpressionKind::DIOU || kind == BoxIouExpressionKind::CIOU) {
        const D4 centerDistanceSq = (square((px1 + px2) - (tx1 + tx2)) + square((py1 + py2) - (ty1 + ty2))) * 0.25f;
        loss = loss + (centerDistanceSq / enclosingDiagSq);
        if (kind == BoxIouExpressionKind::CIOU) {
            constexpr float pi = 3.141592653589793238462643383279502884f;
            const D4 v = square(datan(tW / (tH + eps)) - datan(pW / (pH + eps))) * (4.0f / (pi * pi));
            const D4 alpha = v / ((1.0f - iou) + v + eps);
            loss = loss + (alpha * v);
        }
    }
    return loss;
}

void expectExpressionMatchesKernel(BoxIouExpressionKind kind, DataType dtype, const std::vector<uint64_t>& dims) {
    if (!haveGpu()) GTEST_SKIP() << "CUDA device is required.";
    SCOPED_TRACE("kind " + std::to_string(static_cast<int>(kind)) + " " + TensorDescriptor::getElementTypeName(dtype) +
                 " rank " + std::to_string(dims.size()));
    Stream stream(0);
    const uint64_t boxes = dims.size() == 2 ? dims[0] : dims[0] * dims[1];
    const std::vector<uint64_t> lossDims = dims.size() == 2 ? std::vector<uint64_t>{dims[0], 1} : std::vector<uint64_t>{dims[0], dims[1]};
    std::vector<float> predictionValues;
    std::vector<float> labelValues;
    makeBoxes(boxes, predictionValues, labelValues);
    const Tensor predictions = gpuTensor(dtype, dims, predictionValues, stream);
    const Tensor labels = gpuTensor(dtype, dims, labelValues, stream);

    // The kernel's values, on the host, from the stored inputs.
    const float scale = Loss::getLossScalingFactor();
    std::vector<float> kLoss(boxes);
    std::vector<float> kGrad(4 * boxes);
    for (uint64_t b = 0; b < boxes; ++b) {
        float p[4];
        float t[4];
        for (int c = 0; c < 4; ++c) {
            p[c] = stored(dtype, predictionValues[4 * b + c]);
            t[c] = stored(dtype, labelValues[4 * b + c]);
        }
        const D4 value = kernelReference(kind, p, t, kEps);
        kLoss[b] = value.v;
        for (int c = 0; c < 4; ++c) kGrad[4 * b + c] = stored(dtype, value.g[c] * scale);
    }

    // The expression, as CustomLoss runs it in training.
    Tensor exprLoss(gpuPlacement, TensorDescriptor(DataType::FP32, lossDims));
    Tensor exprGradient(gpuPlacement, TensorDescriptor(dtype, dims));
    const DynamicExpression train = autodiffLossAndGradientExpression(
        boxIouLossExpression(kind, kEps), {"predictions"}, {{"predictions_grad", dtype}}, "BoxIouLossExpressionTest");
    const DynamicExpression::TensorMap outputs{{"loss", exprLoss}, {"predictions_grad", exprGradient}};
    PreparedDynamicExpression prepared(train.build({{"predictions", predictions}, {"labels", labels}}, outputs, stream), stream);
    StampedExecutionPlan plan = prepared.stamp(outputs);
    plan.run();

    const std::vector<float> eLoss = hostValues(exprLoss, stream);
    const std::vector<float> eGrad = hostValues(exprGradient, stream);
    // A 16-bit gradient: within one rounding of the stored type (BF16 keeps 8 bits, FP16 11).
    const float relative = dtype == DataType::BF16 ? 1.6e-2f : dtype == DataType::FP16 ? 2.0e-3f : 1.0e-4f;
    uint64_t wrong = 0;
    for (uint64_t i = 0; i < boxes; ++i) {
        if (!(std::fabs(eLoss[i] - kLoss[i]) <= 1.0e-5f + 1.0e-5f * std::fabs(kLoss[i])) && ++wrong <= 8)
            ADD_FAILURE() << "loss of box " << i << ": expression " << eLoss[i] << ", kernel " << kLoss[i];
    }
    for (uint64_t i = 0; i < 4 * boxes; ++i) {
        const float tolerance = relative * (scale + std::fabs(kGrad[i]));
        if (!(std::fabs(eGrad[i] - kGrad[i]) <= tolerance) && ++wrong <= 8)
            ADD_FAILURE() << "gradient of box " << i / 4 << " coordinate " << i % 4 << ": expression " << eGrad[i] << ", kernel "
                          << kGrad[i];
    }
    EXPECT_EQ(wrong, 0U);
}

}  // namespace

TEST(BoxIouLossExpression, IouMatchesTheKernel) {
    expectExpressionMatchesKernel(BoxIouExpressionKind::IOU, DataType::FP32, {1031, 4});
    expectExpressionMatchesKernel(BoxIouExpressionKind::IOU, DataType::FP16, {37, 29, 4});
}
TEST(BoxIouLossExpression, GiouMatchesTheKernel) {
    expectExpressionMatchesKernel(BoxIouExpressionKind::GIOU, DataType::FP32, {37, 29, 4});
    expectExpressionMatchesKernel(BoxIouExpressionKind::GIOU, DataType::FP16, {1031, 4});
}
TEST(BoxIouLossExpression, DiouMatchesTheKernel) {
    expectExpressionMatchesKernel(BoxIouExpressionKind::DIOU, DataType::FP32, {1031, 4});
    expectExpressionMatchesKernel(BoxIouExpressionKind::DIOU, DataType::FP16, {37, 29, 4});
}
TEST(BoxIouLossExpression, CiouMatchesTheKernel) {
    expectExpressionMatchesKernel(BoxIouExpressionKind::CIOU, DataType::FP32, {37, 29, 4});
    expectExpressionMatchesKernel(BoxIouExpressionKind::CIOU, DataType::FP16, {1031, 4});
}
TEST(BoxIouLossExpression, Bf16MatchesTheKernelsFormulaOnTheStoredValues) {
    for (BoxIouExpressionKind kind :
         {BoxIouExpressionKind::IOU, BoxIouExpressionKind::GIOU, BoxIouExpressionKind::DIOU, BoxIouExpressionKind::CIOU}) {
        expectExpressionMatchesKernel(kind, DataType::BF16, {37, 29, 4});
    }
}
