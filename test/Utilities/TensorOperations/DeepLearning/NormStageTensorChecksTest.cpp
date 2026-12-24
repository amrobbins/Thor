#include "Utilities/Expression/NormStage.h"

#include "gtest/gtest.h"

#include <stdexcept>
#include <vector>

using namespace ThorImplementation;

// The norms' stamped stages run Thor's kernels on the active rows of full-capacity tensors (no capacity buckets): what a
// stage checks at stamping is its tensors against the compiled shapes and dtypes.
namespace {

const TensorPlacement cpuPlacement(TensorPlacement::MemDevices::CPU);
constexpr uint64_t CAPACITY_ROWS = 5;
constexpr uint64_t HIDDEN = 16;

}  // namespace

TEST(NormStageTensorChecks, LayerNormAndRmsNormCheckTheirStampedTensors) {
    const Tensor io(cpuPlacement, TensorDescriptor(DataType::FP32, {CAPACITY_ROWS, HIDDEN}));
    const Tensor parameter(cpuPlacement, TensorDescriptor(DataType::FP32, {HIDDEN}));
    const Tensor otherWidth(cpuPlacement, TensorDescriptor(DataType::FP32, {HIDDEN + 1}));
    const Tensor halfIo(cpuPlacement, TensorDescriptor(DataType::FP16, {CAPACITY_ROWS, HIDDEN}));

    CompiledLayerNorm layerNorm;
    layerNorm.normalized_feature_count = HIDDEN;
    layerNorm.input_dtype = DataType::FP32;
    layerNorm.scale_dtype = DataType::FP32;
    layerNorm.bias_dtype = DataType::FP32;
    layerNorm.output_dtype = DataType::FP32;
    EXPECT_NO_THROW(layerNorm.checkTensors(io, parameter, parameter, io));
    EXPECT_THROW(layerNorm.checkTensors(io, otherWidth, parameter, io), std::runtime_error);

    CompiledRmsNorm rmsNorm;
    rmsNorm.normalized_feature_count = HIDDEN;
    rmsNorm.input_dtype = DataType::FP32;
    rmsNorm.scale_dtype = DataType::FP32;
    rmsNorm.output_dtype = DataType::FP32;
    EXPECT_NO_THROW(rmsNorm.checkTensors(io, parameter, io));
    EXPECT_THROW(rmsNorm.checkTensors(io, otherWidth, io), std::runtime_error);
    EXPECT_THROW(rmsNorm.checkTensors(halfIo, parameter, halfIo), std::runtime_error);  // not the compiled dtype

    CompiledRmsNormBackward rmsNormBackward;
    rmsNormBackward.normalized_feature_count = HIDDEN;
    rmsNormBackward.input_dtype = DataType::FP32;
    rmsNormBackward.scale_dtype = DataType::FP32;
    rmsNormBackward.dy_dtype = DataType::FP32;
    rmsNormBackward.dx_dtype = DataType::FP32;
    rmsNormBackward.dscale_dtype = DataType::FP32;
    EXPECT_NO_THROW(rmsNormBackward.checkTensors(io, parameter, io, io, parameter));
    EXPECT_THROW(rmsNormBackward.checkTensors(io, parameter, io, io, otherWidth), std::runtime_error);
}
