// sinkReshapesBelowPointwiseOps (ReshapeSinking.h). A layer such as FullyConnected computes [B*P, O], reshapes it to
// [B, P, O] and runs its epilogue there. A pointwise epilogue must come back as the graph the layers built before they
// reshaped first: the epilogue on the fold, each auxiliary input reshaped to the fold, one reshape at the end. That is
// the graph whose `+ aux` the GEMM lowering takes as its addend, and the one autodiff differentiates.
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/ReshapeSinking.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t kBatch = 2;
constexpr uint64_t kPrefix = 3;
constexpr uint64_t kInputFeatures = 4;
constexpr uint64_t kOutputFeatures = 2;

const std::vector<uint64_t> kFoldDims = {kBatch * kPrefix, kOutputFeatures};
const std::vector<uint64_t> kPublicDims = {kBatch, kPrefix, kOutputFeatures};

Expression x() { return Expression::input("x"); }
Expression w() { return Expression::input("w"); }
Expression aux() { return Expression::input("aux"); }

// The projection on the fold, [B*P, O].
Expression folded() { return Expression::matmul(x(), w()); }

std::unordered_map<std::string, std::vector<uint64_t>> inputDims() {
    return {{"x", {kBatch * kPrefix, kInputFeatures}}, {"w", {kInputFeatures, kOutputFeatures}}, {"aux", kPublicDims}};
}

PhysicalOutputs physical(const Expression& value) { return Expression::outputs({{"y", value}}).physicalOutputs(); }

}  // namespace

TEST(ReshapeSinking, APointwiseEpilogueReturnsToTheFold) {
    const Expression written = folded().reshape(kPublicDims) * 2.0f + aux();
    const Expression onFold = (folded() * 2.0f + aux().reshape(kFoldDims)).reshape(kPublicDims);

    const PhysicalOutputs moved = sinkReshapesBelowPointwiseOps(physical(written), inputDims());
    EXPECT_EQ(canonicalize(moved), canonicalize(physical(onFold)));
    EXPECT_NE(canonicalize(moved), canonicalize(physical(written)));
}

TEST(ReshapeSinking, AnEpilogueThatUsesAnAxisStaysOnThePublicShape) {
    // The mean over P is [B, 1, O]: it broadcasts, so the subtraction cannot move to the fold, and nothing above it can.
    const Expression publicValue = folded().reshape(kPublicDims);
    const PhysicalOutputs written = physical(publicValue - publicValue.reduce_mean({1}) + aux());

    const PhysicalOutputs result = sinkReshapesBelowPointwiseOps(written, inputDims());
    EXPECT_EQ(result.expr.get(), written.expr.get());
}

TEST(ReshapeSinking, AnOperandBroadcastOtherThanAsAScalarStopsTheMove) {
    std::unordered_map<std::string, std::vector<uint64_t>> dims = inputDims();
    dims["bias"] = {kOutputFeatures};
    const PhysicalOutputs written = physical(folded().reshape(kPublicDims) + Expression::input("bias"));

    const PhysicalOutputs result = sinkReshapesBelowPointwiseOps(written, dims);
    EXPECT_EQ(result.expr.get(), written.expr.get());
}

TEST(ReshapeSinking, AReshapeThatIsAlsoAnOutputStays) {
    const Expression publicValue = folded().reshape(kPublicDims);
    const PhysicalOutputs written = Expression::outputs({{"public", publicValue}, {"y", publicValue + aux()}}).physicalOutputs();
    const PhysicalOutputs onFold =
        Expression::outputs({{"public", publicValue}, {"y", (folded() + aux().reshape(kFoldDims)).reshape(kPublicDims)}})
            .physicalOutputs();

    EXPECT_EQ(canonicalize(sinkReshapesBelowPointwiseOps(written, inputDims())), canonicalize(onFold));
}

TEST(ReshapeSinking, UnknownInputDimsLeaveTheExpressionAsWritten) {
    std::unordered_map<std::string, std::vector<uint64_t>> dims = inputDims();
    dims.erase("aux");
    const PhysicalOutputs written = physical(folded().reshape(kPublicDims) + aux());

    const PhysicalOutputs result = sinkReshapesBelowPointwiseOps(written, dims);
    EXPECT_EQ(result.expr.get(), written.expr.get());
}
