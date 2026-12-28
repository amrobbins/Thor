#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose3d.h"

namespace Thor {

void ConvolutionTranspose3d::deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader, const nlohmann::json& j, Network* network) {
    ConvolutionTranspose3d layer;
    layer.deserializeFrom(3, archiveReader, j, network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("convolution_transpose_3d", &Thor::ConvolutionTranspose3d::deserialize);
    return true;
}();
}  // namespace
