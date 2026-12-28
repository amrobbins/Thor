#include "DeepLearning/Api/Layers/Utility/FeatureExpression.h"

#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "Utilities/Expression/DynamicExpression.h"

#include <string>
#include <vector>

namespace Thor {

std::shared_ptr<ThorImplementation::Layer> stampFeatureExpression(const Layer& layer,
                                                                 const ThorImplementation::Expression& output,
                                                                 const ThorImplementation::TensorPlacement& placement,
                                                                 bool inferenceOnly) {
    using namespace ThorImplementation;
    const ExpressionDefinition definition = ExpressionDefinition::fromOutputs(Expression::outputs({{"feature_output", output}}));
    auto physicalLayer = std::make_shared<ThorImplementation::CustomLayer>(DynamicExpression::fromExpressionDefinition(definition),
                                                                           std::vector<std::string>{kFeatureInputName},
                                                                           std::vector<std::string>{"feature_output"},
                                                                           placement,
                                                                           std::vector<std::shared_ptr<PhysicalParameter>>{},
                                                                           inferenceOnly,
                                                                           layer.getId());
    physicalLayer->setLayerName(layer.getLayerType());
    return physicalLayer;
}

}  // namespace Thor
