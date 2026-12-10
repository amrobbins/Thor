#include "Utilities/TensorOperations/DeepLearning/BatchNormalizationInferenceBackward.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

bool hasCudaDevice() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

TensorPlacement cpu() { return TensorPlacement(TensorPlacement::MemDevices::CPU); }
TensorPlacement gpu() { return TensorPlacement(TensorPlacement::MemDevices::GPU, 0); }

float readAsFloat(const Tensor& host, DataType dtype, uint64_t i) {
    switch (dtype) {
        case DataType::FP16:
            return __half2float(host.getMemPtr<half>()[i]);
        case DataType::BF16:
            return __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
        default:
            return host.getMemPtr<float>()[i];
    }
}

void writeFromFloat(Tensor& host, DataType dtype, uint64_t i, float value) {
    switch (dtype) {
        case DataType::FP16:
            host.getMemPtr<half>()[i] = __float2half_rn(value);
            return;
        case DataType::BF16:
            host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16_rn(value);
            return;
        default:
            host.getMemPtr<float>()[i] = value;
            return;
    }
}

// dx = dy * scale[c] / sqrt(var[c] + eps), c = i % C, for channels-last [N, C] and [N, spatial..., C] inputs.
void checkShape(const std::vector<uint64_t>& dimensions, DataType dtype, Stream& stream) {
    SCOPED_TRACE("dims[0]=" + std::to_string(dimensions.front()) + " C=" + std::to_string(dimensions.back()) + " rank=" +
                 std::to_string(dimensions.size()) + " " + TensorDescriptor::getElementTypeName(dtype));
    const uint64_t channels = dimensions.back();
    const float epsilon = 1.0e-3f;

    Tensor hostInput(cpu(), TensorDescriptor(dtype, dimensions));
    const uint64_t total = hostInput.getTotalNumElements();
    for (uint64_t i = 0; i < total; ++i) {
        writeFromFloat(hostInput, dtype, i, static_cast<float>(static_cast<int>((i * 37) % 23) - 11) * 0.125f);
    }
    Tensor hostScale(cpu(), TensorDescriptor(DataType::FP32, {channels}));
    Tensor hostVariance(cpu(), TensorDescriptor(DataType::FP32, {channels}));
    for (uint64_t c = 0; c < channels; ++c) {
        hostScale.getMemPtr<float>()[c] = 0.5f + 0.25f * static_cast<float>(c % 7);
        hostVariance.getMemPtr<float>()[c] = 0.1f + 0.3f * static_cast<float>(c % 5);
    }

    Tensor input(gpu(), hostInput.getDescriptor());
    Tensor output(gpu(), hostInput.getDescriptor());
    Tensor scale(gpu(), hostScale.getDescriptor());
    Tensor variance(gpu(), hostVariance.getDescriptor());
    input.copyFromAsync(hostInput, stream);
    scale.copyFromAsync(hostScale, stream);
    variance.copyFromAsync(hostVariance, stream);
    output.memsetAsync(stream, 0xFF);  // NaN in every float type: every element must be written

    launchBatchNormalizationInferenceBackward(input, output, scale, variance, epsilon, static_cast<uint32_t>(channels), stream);
    Tensor hostOutput(cpu(), hostInput.getDescriptor());
    hostOutput.copyFromAsync(output, stream);
    stream.synchronize();

    const float tolerance = dtype == DataType::FP32 ? 1.0e-6f : (dtype == DataType::FP16 ? 1.0e-3f : 8.0e-3f);
    uint64_t wrong = 0;
    for (uint64_t i = 0; i < total; ++i) {
        const uint64_t c = i % channels;
        const float x = readAsFloat(hostInput, dtype, i);
        const float expected =
            x * hostScale.getMemPtr<float>()[c] / std::sqrt(hostVariance.getMemPtr<float>()[c] + epsilon);
        const float got = readAsFloat(hostOutput, dtype, i);
        if (!(std::fabs(got - expected) <= tolerance * std::fabs(expected) + 1.0e-7f) && wrong++ < 8) {
            ADD_FAILURE() << "element " << i << " channel " << c << ": got " << got << ", expected " << expected;
        }
    }
    EXPECT_EQ(wrong, 0u);
}

}  // namespace

// Every shape the layer passes ([N, C], [N, H, W, C], [N, D, H, W, C]), channel counts that split 16-byte packets
// (1, odd, a multiple of the packet), element counts that leave a tail, and a tensor past the old 65535-block grid.
// The kernel keeps one block's channel window in shared memory (W = min(C, 256 * packet) factors): 1031, 2048 and
// 2500 channels reach and pass that window for every type (1024 FP32 / 2048 FP16 and BF16 elements per block), with
// windows that start mid-tensor, wrap at C, and are or are not a multiple of the packet.
TEST(BatchNormalizationInferenceBackward, MatchesTheReferenceForEveryShapeAndType) {
    if (!hasCudaDevice()) {
        GTEST_SKIP() << "CUDA device is required.";
    }
    Stream stream(0);
    const std::vector<std::vector<uint64_t>> shapes = {
        {7, 5}, {1, 3}, {33, 129}, {3, 5, 7, 4}, {2, 2, 3, 5, 3}, {5, 8, 8, 64}, {2, 1, 1, 17}, {1, 3, 3, 1}, {5, 1031}, {3, 2048}, {4, 2500}, {2, 3, 1, 1031}};
    for (const DataType dtype : {DataType::FP32, DataType::FP16, DataType::BF16}) {
        for (const std::vector<uint64_t>& shape : shapes) {
            checkShape(shape, dtype, stream);
        }
    }
    checkShape({2, 1700, 1700, 3}, DataType::FP16, stream);  // 17.3M elements, 2.2M threads
}
