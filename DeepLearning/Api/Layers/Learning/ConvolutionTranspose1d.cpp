#include "DeepLearning/Api/Layers/Learning/ConvolutionTranspose1d.h"

namespace Thor {

void ConvolutionTranspose1d::deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader, const nlohmann::json& j, Network* network) {
    ConvolutionTranspose1d layer;
    layer.deserializeFrom(1, archiveReader, j, network);
}

}  // namespace Thor

namespace {
static const bool registered = [] {
    Thor::TrainableLayer::register_layer("convolution_transpose_1d", &Thor::ConvolutionTranspose1d::deserialize);
    return true;
}();
}  // namespace
