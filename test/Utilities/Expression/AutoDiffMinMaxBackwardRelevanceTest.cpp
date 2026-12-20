// AutoDiff over a graph that holds a min/max backward op (REDUCE_MIN/MAX_BACKWARD, SCAN_MIN/MAX_BACKWARD and their
// segmented forms), as a backward graph does when it is differentiated again. The reverse-relevance pass had no case
// for the reduce and scan ones and threw "Unsupported op while computing reverse relevance" before any rule ran. It
// now treats them as the segmented reduce ones (the forward input and the incoming gradient matter, the offsets do
// not), and a second order through them is refused by name, as for the other backward ops.

#include "Utilities/Expression/AutoDiff.h"
#include "test/Utilities/Expression/AutoDiffTestSupport.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/Expression.h"

#include "gtest/gtest.h"

#include <optional>
#include <stdexcept>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

PhysicalOutputs resolvedForward(const Expression& y) {
    PhysicalOutputs forward = Expression::outputs({{"y", y}}).physicalOutputs();
    resolveOutputsDTypesInPlace(forward, std::vector<DataType>(forward.expr->numInputs(), DataType::FP32));
    return forward;
}

// The first-order backward of y with respect to x [2, 3], its upstream gradient named dy.
PhysicalOutputs firstOrderBackward(const Expression& y) {
    const std::unordered_map<std::string, std::vector<uint64_t>> dims = {{"x", {2, 3}}};
    return buildSelfContainedBackwardOutputs(resolvedForward(y), {"x"}, std::optional<std::string>{"dy"}, dims);
}

bool holdsOp(const PhysicalOutputs& outputs, ExprOp op) {
    for (const ExprNode& node : outputs.expr->nodes) {
        if (node.op == op) {
            return true;
        }
    }
    return false;
}

// The message of the runtime_error that differentiating backward with respect to its upstream gradient throws.
std::string secondOrderError(PhysicalOutputs backward) {
    try {
        resolveOutputsDTypesInPlace(backward, std::vector<DataType>(backward.expr->numInputs(), DataType::FP32));
        (void)buildSelfContainedBackwardOutputs(backward, {"dy"}, std::optional<std::string>{"ddx"});
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "";
}

}  // namespace

TEST(AutoDiffMinMaxBackward, SecondOrderThroughReduceMaxBackwardIsRefusedByName) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const PhysicalOutputs backward = firstOrderBackward(x.reduce_max({1}));
    ASSERT_TRUE(holdsOp(backward, ExprOp::REDUCE_MAX_BACKWARD));

    const std::string error = secondOrderError(backward);
    EXPECT_NE(error.find("second derivatives through reduce min/max backward"), std::string::npos) << error;
}

TEST(AutoDiffMinMaxBackward, SecondOrderThroughScanMaxBackwardIsRefusedByName) {
    const Expression x = Expression::input("x", DataType::FP32, DataType::FP32);
    const PhysicalOutputs backward = firstOrderBackward(x.scan(ScanOp::Max, 1));
    ASSERT_TRUE(holdsOp(backward, ExprOp::SCAN_MAX_BACKWARD));

    const std::string error = secondOrderError(backward);
    EXPECT_NE(error.find("second derivatives through scan min/max backward"), std::string::npos) << error;
}
