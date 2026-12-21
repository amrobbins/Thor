#pragma once

#include <cstdint>
#include <memory>

namespace ThorImplementation {

class LogicalExpressionNode;
class LogicalCudaKernelApplication;

using LogicalExpression = std::shared_ptr<const LogicalExpressionNode>;
using LogicalCudaKernelApplicationPtr = std::shared_ptr<const LogicalCudaKernelApplication>;

// The kinds of a node's dependencies: one per node reference of ExprNode, in kExprNodeReferenceFields' order
// (Expression.h). Physical walks name a node's operands by them too (forEachNodeOperandOfKind).
enum class LogicalDependencyKind : uint8_t {
    Lhs = 0,
    Rhs,
    Aux,
    Alpha,
    Beta,
    RopeEffectiveSequenceLength,
    RopePositionIds,
    AttentionSeqLenQ,
    AttentionSeqLenKv,
    AttentionRaggedOffsetQ,
    AttentionRaggedOffsetKv,
    AttentionPageTableK,
    AttentionPageTableV,
    AttentionDropoutSeed,
    AttentionDropoutOffset,
    AttentionDescaleQ,
    AttentionDescaleK,
    AttentionDescaleV,
    AttentionDescaleS,
    AttentionScaleS,
    AttentionScaleO,
    AttentionAmaxS,
    AttentionAmaxO,
    MatmulBlockScalesLhs,
    MatmulBlockScalesRhs,
    Fp8StoredRows,
    Fp8StoredRowsScales,
    Fp8StoredColumns,
    Fp8StoredColumnsScales,
    Count,
};

}  // namespace ThorImplementation
