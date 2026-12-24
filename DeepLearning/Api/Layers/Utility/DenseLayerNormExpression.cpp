#include "DeepLearning/Api/Layers/Utility/DenseLayerNormExpression.h"

#include "Utilities/Expression/FusedEquation.h"

#include <memory>
#include <vector>

namespace Thor {

ThorImplementation::DynamicExpression denseLayerNormExpression(const std::string& scale, const std::string& bias, uint64_t hidden, double epsilon) {
    using ThorImplementation::DataType;
    using ThorImplementation::DynamicExpression;
    using ThorImplementation::Expression;
    return DynamicExpression(
        {"feature_input", scale, bias},
        {"feature_output"},
        [scale, bias, hidden, epsilon](const DynamicExpression::TensorMap& inputs, const DynamicExpression::TensorMap& outputs, Stream& stream) {
            const auto rowsOf = [&](const std::string& name, DataType dtype, const std::vector<uint64_t>& rows) {
                const Expression in = Expression::input(name, dtype, dtype);
                return inputs.at(name).getDimensions() == rows ? in : in.reshape(rows);
            };
            const auto affine = [&](const std::string& name) {
                const std::vector<uint64_t> dims = inputs.at(name).getDimensions();
                return rowsOf(name, DataType::FP32, dims.size() == 1 ? std::vector<uint64_t>{hidden} : std::vector<uint64_t>{dims.at(0), hidden});
            };
            const ThorImplementation::Tensor& x = inputs.at("feature_input");
            const std::vector<uint64_t> dims = x.getDimensions(), rows = {x.getTotalNumElements() / hidden, hidden};
            Expression out = Expression::layerNorm(rowsOf("feature_input", x.getDataType(), rows), affine(scale), affine(bias), hidden, epsilon, DataType::FP32, x.getDataType());
            if (dims != rows) out = out.reshape(dims);
            return ThorImplementation::DynamicExpressionBuild{
                .equation = std::make_shared<ThorImplementation::FusedEquation>(ThorImplementation::FusedEquation::compile(
                    Expression::outputs({{"feature_output", out}}).physicalOutputs(), stream.getGpuNum())),
                .stamp_inputs = inputs,
                .tensor_scalar_inputs = {},
                .preallocated_outputs = outputs,
                .requested_output_shapes = {},
                .pre_forward_hook = {},
                .serialized_definition = nullptr,
            };
        });
}

}  // namespace Thor
