#include "Utilities/Expression/GeneralFormLowering.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "Utilities/Expression/ExprShapeRules.h"

namespace ThorImplementation {

std::optional<UpsamplingRepeat> upsamplingRepeatOf(const ExprNode& node, const std::vector<uint64_t>& input_dims) {
    if (!isUpsampleOp(node.op)) {
        throw std::runtime_error("upsamplingRepeatOf takes an UPSAMPLE node.");
    }
    const std::vector<uint64_t> output_dims = inferUpsampleOutputDims(node, input_dims);
    if (node.upsample_linear || output_dims == input_dims) {
        return std::nullopt;
    }
    UpsamplingRepeat repeat;
    for (size_t axis = 0; axis < input_dims.size(); ++axis) {
        repeat.apart.push_back(input_dims[axis]);
        repeat.repeated.push_back(input_dims[axis]);
        if (output_dims[axis] == input_dims[axis]) {
            continue;  // an axis that is not repeated has no axis to repeat along
        }
        if (output_dims[axis] % input_dims[axis] != 0) {
            return std::nullopt;
        }
        repeat.apart.push_back(1);
        repeat.repeated.push_back(output_dims[axis] / input_dims[axis]);
    }
    return repeat;
}

std::vector<uint64_t> PoolingTiles::perWindow() const {
    std::vector<uint64_t> dims = apart;
    for (const uint64_t axis : window_axes) {
        dims.at(axis) = 1;
    }
    return dims;
}

std::optional<PoolingTiles> poolingTilesOf(const ExprNode& node, const std::vector<uint64_t>& input_dims) {
    if (!isPoolOp(node.op)) {
        throw std::runtime_error("poolingTilesOf takes a POOL node.");
    }
    if (!node.pool_average) {
        return std::nullopt;
    }
    const std::vector<uint64_t> output_dims = inferPoolOutputDims(node, input_dims);
    PoolingTiles tiles;
    tiles.apart.push_back(input_dims.front());
    for (size_t a = 0; a < node.pool_window.size(); ++a) {
        const uint64_t in = input_dims[a + 1], out = output_dims[a + 1], window = node.pool_window[a], before = node.pool_padding_before[a];
        // Padding is no part of an average: one window that reaches past the axis is of the axis.
        const bool whole = out == 1 && window - before >= in;
        if (!whole && (before != 0 || node.pool_stride[a] != window || out * window != in)) {
            return std::nullopt;
        }
        const uint64_t inside = in / out;
        if (out != 1 || inside == 1) {
            tiles.apart.push_back(out);
        }
        if (inside != 1) {
            tiles.window_axes.push_back(tiles.apart.size());
            tiles.apart.push_back(inside);
            tiles.positions *= inside;
        }
    }
    tiles.apart.push_back(input_dims.back());
    if (tiles.window_axes.empty()) {
        return std::nullopt;
    }
    return tiles;
}

bool expressionMayHaveGeneralForms(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return (isUpsampleOp(node.op) && !node.upsample_linear) || (isPoolOp(node.op) && node.pool_average);
    });
}

bool lowerToGeneralForms(PhysicalExpression& expr,
                         std::vector<NamedOutput>& outputs,
                         const std::vector<std::vector<uint64_t>>& node_dims,
                         const std::vector<DataType>& node_dtypes,
                         const std::function<bool(uint32_t)>& operand_is_non_dense_view) {
    if (node_dims.size() != expr.nodes.size() || node_dtypes.size() != expr.nodes.size()) {
        throw std::runtime_error("lowerToGeneralForms needs every node's dims and dtype.");
    }
    std::vector<ExprNode> lowered;
    lowered.reserve(expr.nodes.size() + 2);
    std::vector<uint32_t> renumbered(expr.nodes.size(), UINT32_MAX);
    bool changed = false;
    const auto push = [&](ExprNode node) {
        lowered.push_back(std::move(node));
        return static_cast<uint32_t>(lowered.size() - 1);
    };
    const auto reshaped = [](uint32_t operand, const std::vector<uint64_t>& dims) {
        ExprNode reshape{};
        reshape.op = ExprOp::RESHAPE;
        reshape.lhs = operand;
        reshape.reshape_dims = dims;
        return reshape;
    };
    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& source = expr.nodes[node_idx];
        ExprNode node = source;
        forEachNodeReference(node, [&](uint32_t& ref) {
            if (ref != UINT32_MAX) {
                ref = renumbered.at(ref);
            }
        });
        // The op's own node is the last of its general form's.
        if ((isUpsampleOp(source.op) || isPoolOp(source.op)) && !operand_is_non_dense_view(source.lhs)) {
            const std::vector<uint64_t>& input_dims = node_dims.at(source.lhs);
            const std::optional<UpsamplingRepeat> repeat = isUpsampleOp(source.op) ? upsamplingRepeatOf(source, input_dims) : std::nullopt;
            const std::optional<PoolingTiles> tiles = isPoolOp(source.op) ? poolingTilesOf(source, input_dims) : std::nullopt;
            if (repeat.has_value()) {
                ExprNode broadcast{};
                broadcast.op = ExprOp::BROADCAST_TO;
                broadcast.lhs = push(reshaped(node.lhs, repeat->apart));
                broadcast.broadcast_dims = repeat->repeated;
                // A reshape given another dtype than its operand's converts to it in the same launch.
                ExprNode result = reshaped(push(std::move(broadcast)), node_dims[node_idx]);
                result.output_dtype = node.output_dtype;
                result.compute_dtype = node.compute_dtype;
                node = std::move(result);
                changed = true;
            } else if (tiles.has_value()) {
                ExprNode mean{};
                mean.op = ExprOp::REDUCE_AVG;
                mean.lhs = tiles->apart == input_dims ? node.lhs : push(reshaped(node.lhs, tiles->apart));
                mean.reduction_axes = tiles->window_axes;
                mean.output_dtype = node_dtypes[node_idx];  // a reduction not given one has FP32, a pooling its input's
                node = tiles->perWindow() == node_dims[node_idx] ? std::move(mean) : reshaped(push(std::move(mean)), node_dims[node_idx]);
                changed = true;
            }
        }
        renumbered[node_idx] = push(std::move(node));
    }
    if (!changed) {
        return false;
    }
    expr.nodes = std::move(lowered);
    for (NamedOutput& output : outputs) {
        output.node_idx = renumbered.at(output.node_idx);
    }
    if (expr.output_node != UINT32_MAX) {
        expr.output_node = renumbered.at(expr.output_node);
    }
    return true;
}

}  // namespace ThorImplementation
