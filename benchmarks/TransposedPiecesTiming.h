#pragma once

// A transposed convolution whose filter is its stride (ConvNdLayerContest.h, ConvTransposeForm) as GEMMs, a piece of its positions at a
// time: thor_model_gap_benchmark --pieces.
//
// The layer's GEMM form writes the whole product and reads it again to put it in the output's order, and its backward does the same with
// dY: of 64 to 32 channels at 128^3 in BF16, 268 MB each time, where the L2 holds 101. In pieces, every piece's product goes to the
// same scratch, small enough to stay in the L2: it is read from there and written over, and only x and y move to and from memory. The
// backward's scratch is dY in the product's order, which both gradients and the bias's sum read before the next piece takes it.
// A piece is a run of the first axis (of all examples), whose elements are one after another in x and in y. One piece is what the
// layer runs, but for the bias's gradient: the layer sums dY itself.
// The filter's and the bias's gradients are each piece's own in FP32, added up behind the last; one piece writes them in the layer's type.

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "benchmarks/PlanRotationTiming.h"
#include "benchmarks/PublicModels.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace TransposedPieces {

using ThorImplementation::Expression;
using ThorImplementation::FusedEquation;
using ThorImplementation::StampedExecutionPlan;
using PlanRotation::DataType;
using PlanRotation::Tensor;
using Dims = std::vector<uint64_t>;

inline bool covers(const PublicModels::Layer& row) {
    return row.kind == PublicModels::Kind::Transposed && row.groups == 1 && std::all_of(row.axes.begin(), row.axes.end(), [](const PublicModels::Axis& axis) {
               return axis.filter == axis.stride && axis.dilation == 1 && axis.before == 0 && axis.after == 0;
           });
}
// The positions along the first axis of all examples, which the pieces divide.
inline uint64_t rowsOf(const PublicModels::Layer& row, uint64_t batch) { return batch * row.size.front(); }

// One of a tensor's `pieces` equal runs, as a tensor of its own dims on the same memory.
inline Tensor pieceOf(const Tensor& whole, const Dims& dims, uint64_t piece) {
    const uint64_t bytes = PublicModels::product(dims) * PlanRotation::elementBytes(whole.getDataType());
    char* const start = const_cast<char*>(static_cast<const char*>(whole.getMemPtr())) + piece * bytes;
    return Tensor::onBorrowedMemory(whole.getPlacement(), PlanRotation::TensorDescriptor(whole.getDataType(), dims), start, std::make_shared<Tensor>(whole));
}

// A layer's operands and its plans in so many pieces.
class Instance {
   public:
    Instance(const PublicModels::Layer& row, uint64_t batch, DataType dtype, uint64_t pieces, Stream& stream) {
        const size_t rank = row.axes.size();
        const uint64_t in = row.in, out = row.out, rows = rowsOf(row, batch) / pieces;
        uint64_t behind = 1, taps = 1;  // positions behind the first axis
        for (size_t axis = 1; axis < rank; ++axis) behind *= row.size[axis];
        for (const PublicModels::Axis& axis : row.axes) taps *= axis.filter;
        const uint64_t positions = rows * behind;
        const Dims x_dims = {positions, in}, y_dims = {positions * taps, out}, product_dims = {positions, taps * out};

        // y's axes (rows, s0, j1, s1, .., K) in the product (rows, j1, .., s0, s1, .., K): extents and strides, neighbours joined.
        Dims extents, strides;
        const auto addAxis = [&](uint64_t extent, uint64_t stride) {
            if (extent == 1) return;
            if (!extents.empty() && strides.back() == extent * stride) {
                extents.back() *= extent, strides.back() = stride;
            } else {
                extents.push_back(extent), strides.push_back(stride);
            }
        };
        uint64_t position_stride = positions * taps * out, tap_stride = taps * out;
        for (size_t axis = 0; axis < rank; ++axis) {
            const uint64_t extent = axis == 0 ? rows : row.size[axis];
            position_stride /= extent, tap_stride /= row.axes[axis].filter;
            addAxis(extent, position_stride);
            addAxis(row.axes[axis].filter, tap_stride);
        }
        addAxis(out, 1);

        const Dims whole_x = {positions * pieces, in}, whole_y = {positions * taps * pieces, out}, filter = {in, taps * out};
        x_ = PlanRotation::randomGpuTensor(dtype, whole_x, stream), dy_ = PlanRotation::randomGpuTensor(dtype, whole_y, stream);
        y_ = PlanRotation::randomGpuTensor(dtype, whole_y, stream), dx_ = PlanRotation::randomGpuTensor(dtype, whole_x, stream);
        w_ = PlanRotation::randomGpuTensor(dtype, filter, stream), b_ = PlanRotation::randomGpuTensor(dtype, {out}, stream);
        dw_ = PlanRotation::randomGpuTensor(dtype, filter, stream), db_ = PlanRotation::randomGpuTensor(dtype, {out}, stream);
        scratch_ = PlanRotation::randomGpuTensor(dtype, product_dims, stream);

        const Expression x = Expression::input("x", dtype, dtype), w = Expression::input("w", dtype, dtype), b = Expression::input("b", dtype, dtype);
        const Expression product = Expression::input("product", dtype, dtype), dy = Expression::input("dy", dtype, dtype);
        const int gpu = stream.getGpuNum();
        const auto compile = [&](const std::string& name, const Expression& value) {
            return FusedEquation::compile(Expression::outputs({{name, value}}).physicalOutputs(), gpu);
        };
        const auto stamp = [&](std::vector<StampedExecutionPlan>& plans, const FusedEquation& equation, const std::unordered_map<std::string, Tensor>& inputs,
                               const std::string& name, const Tensor& output) {
            plans.push_back(equation.stamp(inputs, stream, {}, {{name, output}}));
            if (plans.back().outputCopyCountForDiagnostics() != 0) throw std::runtime_error("a piece's plan copies its output");
        };
        // A single axis: the product is in the output's order as it is.
        const bool permutes = extents.size() > 1;
        const FusedEquation multiply = compile("product", Expression::matmul(x, w, false, false, DataType::FP32, dtype));
        const FusedEquation finish =
            compile("y", (permutes ? product.stridedView(extents, strides) : product).reshape(y_dims).withOutputDType(dtype) + b.unsqueeze({0}));
        const FusedEquation order = compile("product", (permutes ? dy.reshape(extents).stridedViewBackward(product_dims, extents, strides)
                                                                 : dy.reshape(product_dims) * Expression(1.0))
                                                           .withOutputDType(dtype));
        const FusedEquation multiply_dx = compile("dx", Expression::matmul(product, w, false, true, DataType::FP32, dtype));
        const DataType sum_dtype = pieces > 1 ? DataType::FP32 : dtype;
        const FusedEquation multiply_dw = compile("dw", Expression::matmul(x, product, true, false, DataType::FP32, sum_dtype));
        const FusedEquation sum_db = compile("db", product.reshape(y_dims).reduce_sum({0}, {0}).withOutputDType(sum_dtype));
        std::unordered_map<std::string, Tensor> dws, dbs;
        std::optional<Expression> dw_sum, db_sum;
        for (uint64_t piece = 0; piece < pieces; ++piece) {
            const Tensor x_piece = pieceOf(x_, x_dims, piece), y_piece = pieceOf(y_, y_dims, piece);
            stamp(forward_, multiply, {{"x", x_piece}, {"w", w_}}, "product", scratch_);
            stamp(forward_, finish, {{"product", scratch_}, {"b", b_}}, "y", y_piece);
            stamp(backward_, order, {{"dy", pieceOf(dy_, y_dims, piece)}}, "product", scratch_);
            stamp(backward_, multiply_dx, {{"product", scratch_}, {"w", w_}}, "dx", pieceOf(dx_, x_dims, piece));
            if (pieces == 1) {
                stamp(backward_, multiply_dw, {{"x", x_piece}, {"product", scratch_}}, "dw", dw_);
                stamp(backward_, sum_db, {{"product", scratch_}}, "db", db_);
                break;
            }
            const std::string of = std::to_string(piece);
            dws.emplace("dw" + of, PlanRotation::randomGpuTensor(DataType::FP32, filter, stream));
            dbs.emplace("db" + of, PlanRotation::randomGpuTensor(DataType::FP32, {out}, stream));
            stamp(backward_, multiply_dw, {{"x", x_piece}, {"product", scratch_}}, "dw", dws.at("dw" + of));
            stamp(backward_, sum_db, {{"product", scratch_}}, "db", dbs.at("db" + of));
            const Expression own_dw = Expression::input("dw" + of, DataType::FP32, DataType::FP32), own_db = Expression::input("db" + of, DataType::FP32, DataType::FP32);
            dw_sum = dw_sum.has_value() ? *dw_sum + own_dw : own_dw;
            db_sum = db_sum.has_value() ? *db_sum + own_db : own_db;
        }
        if (pieces > 1) {
            stamp(backward_, compile("dw", dw_sum->withOutputDType(dtype)), dws, "dw", dw_);
            stamp(backward_, compile("db", db_sum->withOutputDType(dtype)), dbs, "db", db_);
        }
    }

    void forward(Stream& stream) const {
        for (const StampedExecutionPlan& plan : forward_) plan.runOn(stream);
    }
    void backward(Stream& stream) const {
        for (const StampedExecutionPlan& plan : backward_) plan.runOn(stream);
    }
    [[nodiscard]] double scratchBytes() const { return static_cast<double>(scratch_.getArraySizeInBytes()); }

   private:
    Tensor x_, y_, dx_, dy_, w_, b_, dw_, db_, scratch_;
    std::vector<StampedExecutionPlan> forward_, backward_;
};

}  // namespace TransposedPieces
