// AutoDiff through ops it has no rule for: each is refused by name, as the other backward-only ops are. These fell to
// the VJP dispatch's default before, whose message, "buildBackwardOutputs encountered unknown ExprOp.", named neither
// the op nor the reason.

#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Expression.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

using Dims = std::unordered_map<std::string, std::vector<uint64_t>>;

PhysicalOutputs resolved(PhysicalOutputs outputs) {
    resolveOutputsDTypesInPlace(outputs, std::vector<DataType>(outputs.expr->numInputs(), DataType::FP32));
    return outputs;
}

bool holdsInput(const PhysicalOutputs& outputs, const std::string& name) {
    for (const NamedInput& input : outputs.expr->inputs) {
        if (input.name == name) {
            return true;
        }
    }
    return false;
}

bool holdsOp(const PhysicalOutputs& outputs, ExprOp op) {
    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op == op) {
            return true;
        }
    }
    return false;
}

// The message of the runtime_error that differentiating outputs with respect to wrt throws ("" if none).
std::string backwardError(const PhysicalOutputs& outputs,
                          const std::vector<std::string>& wrt,
                          const std::optional<Dims>& dims = std::nullopt) {
    try {
        (void)buildSelfContainedBackwardOutputs(resolved(outputs), wrt, std::optional<std::string>{"upstream"}, dims);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

}  // namespace

// MIN's gradient masks (MIN_GRAD_LEFT/RIGHT, and MAX's) are piecewise constant, like the comparisons, and are refused
// like them when a second order reaches one.
TEST(AutoDiffBackwardOpRefusal, SecondOrderThroughAMinGradientMaskIsRefusedByName) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const PhysicalOutputs forward = resolved(Expression::outputs({{"y", x.min(w)}}).physicalOutputs());
    const Dims dims = {{"x", {2, 3}}, {"w", {2, 3}}};
    const PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"x"}, std::optional<std::string>{"dy"}, dims);
    ASSERT_TRUE(holdsOp(backward, ExprOp::MIN_GRAD_LEFT));
    ASSERT_TRUE(holdsInput(backward, "x"));

    const std::string error = backwardError(backward, {"x"});
    EXPECT_NE(error.find("does not support backward for op MIN_GL"), std::string::npos) << error;
}

// A convolution's backward-data op, reached by a second order with respect to the upstream gradient: differentiated
// (AutoDiffVjp's transposed-convolution rule), to the convolution of the second upstream gradient by the same filter.
TEST(AutoDiffBackwardOpRefusal, SecondOrderThroughConvolutionBackwardDataIsTheConvolution) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const PhysicalOutputs forward =
        resolved(Expression::outputs({{"y", Expression::conv2d(x, w, ConvolutionSpatial2d{})}}).physicalOutputs());
    const Dims dims = {{"x", {1, 3, 3, 1}}, {"w", {1, 2, 2, 1}}};
    const PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"x"}, std::optional<std::string>{"dy"}, dims);
    ASSERT_TRUE(holdsOp(backward, ExprOp::CONV2D_BACKWARD_DATA));

    EXPECT_EQ(backwardError(backward, {"dy"}), "");
    const PhysicalOutputs second = buildSelfContainedBackwardOutputs(resolved(backward), {"dy"}, std::optional<std::string>{"upstream"}, std::nullopt);
    EXPECT_TRUE(holdsOp(second, ExprOp::CONV2D));
    EXPECT_FALSE(holdsOp(second, ExprOp::CONV2D_BACKWARD_DATA));
}

// A convolution's filter gradient, reached by a second order with respect to the upstream gradient: refused by name.
TEST(AutoDiffBackwardOpRefusal, SecondOrderThroughAConvolutionsFilterGradientIsRefusedByName) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const Expression w = Expression::input("w", DataType::FP32, DataType::FP32);
    const PhysicalOutputs forward =
        resolved(Expression::outputs({{"y", Expression::conv2d(x, w, ConvolutionSpatial2d{})}}).physicalOutputs());
    const Dims dims = {{"x", {1, 3, 3, 1}}, {"w", {1, 2, 2, 1}}};
    const PhysicalOutputs backward = buildSelfContainedBackwardOutputs(forward, {"w"}, std::optional<std::string>{"dy"}, dims);
    ASSERT_TRUE(holdsOp(backward, ExprOp::CONV2D_BACKWARD_FILTER));

    const std::string error = backwardError(backward, {"dy"});
    EXPECT_NE(error.find("second derivatives through a convolution's filter gradient"), std::string::npos) << error;
}
