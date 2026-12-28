#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose2d.h"

namespace Thor {

void ConvolutionTranspose2d::deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader, const nlohmann::json& j, Network* network) {
    ConvolutionTranspose2d layer;
    layer.deserializeFrom(2, archiveReader, j, network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("convolution_transpose_2d", &Thor::ConvolutionTranspose2d::deserialize);
    return true;
}();
}  // namespace
