// What fusing leaves apart in networks as models write them, and why (FusionCensus.h). Places networks, runs none. BF16,
// channels-last, small pieces of public models with what the block benchmarks do not have: poolings, upsamplings,
// concatenations, splits, gated units, dropout, embeddings, cross entropy.
//
//   unet         three levels of (3x3 conv, GroupNorm, Swish) twice, max pooling 2x2 down, nearest x2 up and the skip
//                concatenated
//   neck         a detector's: SPPF (1x1, three 5x5 max poolings in a row, the four concatenated, 1x1), then two times nearest x2,
//                a level concatenated, 3x3; every conv with BatchNorm and Swish
//   c2f          YOLOv8's block: 1x1, its channels split in two, two residual pairs of 3x3 on one half, the halves and both results
//                concatenated, 1x1; every conv with BatchNorm and Swish
//   classifier   VGG-like: twice 3x3 conv and ReLU, max pooling 2x2, three times; global average pooling, dropout, a
//                FullyConnected, sparse cross entropy
//   language     GPT-like: an embedding, two pre-norm blocks with dropout after the attention and the FFN, a LayerNorm, the
//                classes, sparse cross entropy
//   conformer    a Conformer's convolution module and its second feed-forward module: LayerNorm, a pointwise layer to twice the
//                channels, GLU, 31 taps depthwise, BatchNorm, Swish, a pointwise layer, dropout and the skip; LayerNorm, a
//                FullyConnected to four times the channels, Swish, dropout, a FullyConnected, dropout and the skip
//
// Usage: thor_fusion_census [--networks=unet,neck,c2f,classifier,language,conformer] [--csv=<file>]
// The residual blocks of ConvNets and transformers: thor_conv_block_benchmark --census, thor_transformer_block_benchmark --census.

#include "FusionCensus.h"

#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Glu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/Embedding.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/CategoricalCrossEntropy.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/Concatenate.h"
#include "DeepLearning/Api/Layers/Utility/DropOut.h"
#include "DeepLearning/Api/Layers/Utility/GroupNorm.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/Pooling.h"
#include "DeepLearning/Api/Layers/Utility/Split.h"
#include "DeepLearning/Api/Layers/Utility/Upsample.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Thor::Tensor;
using ThorImplementation::DataType;

// Layers of one network, each as its output.
class Layers {
   public:
    explicit Layers(Thor::Network& network) : network_(network) {}

    Tensor input(const std::string& name, const std::vector<uint64_t>& dims, DataType dtype = DataType::BF16) {
        return Thor::NetworkInput::Builder().network(network_).name(name).dimensions(dims).dataType(dtype).build().getFeatureOutput().value();
    }
    Tensor conv(Tensor in, uint32_t channels, uint32_t filter, bool bias) {
        return Thor::Convolution2d::Builder().network(network_).featureInput(in).numOutputChannels(channels).filterHeight(filter).filterWidth(filter).samePadding().hasBias(bias).noActivation().build().getFeatureOutput().value();
    }
    Tensor depthwise(Tensor in, uint32_t taps) {
        const uint32_t channels = static_cast<uint32_t>(in.getDimensions().back());
        return Thor::Convolution1d::Builder().network(network_).featureInput(in).numOutputChannels(channels).groups(channels).filterWidth(taps).samePadding().hasBias(false).noActivation().build().getFeatureOutput().value();
    }
    std::vector<Tensor> split(Tensor in, const std::vector<uint64_t>& sizes) {
        return Thor::Split::Builder().network(network_).featureInput(in).axis(static_cast<uint32_t>(in.getDimensions().size() - 1)).sizes(sizes).build().getFeatureOutputs();
    }
    Tensor glu(Tensor in) { return Thor::Glu::Builder().network(network_).featureInput(in).build()->getFeatureOutput().value(); }
    Tensor relu(Tensor in) { return Thor::Relu::Builder().network(network_).featureInput(in).build()->getFeatureOutput().value(); }
    Tensor swish(Tensor in) { return Thor::Swish::Builder().network(network_).featureInput(in).build()->getFeatureOutput().value(); }
    Tensor batchNorm(Tensor in) { return Thor::BatchNormalization::Builder().network(network_).featureInput(in).build().getFeatureOutput().value(); }
    Tensor groupNorm(Tensor in) { return Thor::GroupNorm::Builder().network(network_).featureInput(in).groups(32).build().getFeatureOutput().value(); }
    Tensor layerNorm(Tensor in) { return Thor::LayerNorm::Builder().network(network_).featureInput(in).build().getFeatureOutput().value(); }
    Tensor pool(Tensor in, Thor::Pooling::Type type, uint32_t window, uint32_t stride) {
        return Thor::Pooling::Builder().network(network_).featureInput(in).type(type).window({window, window}).stride({stride, stride}).padding({stride == 1 ? window / 2 : 0, stride == 1 ? window / 2 : 0}).build().getFeatureOutput().value();
    }
    Tensor upsample(Tensor in) { return Thor::Upsample::Builder().network(network_).featureInput(in).scale({2, 2}).build().getFeatureOutput().value(); }
    Tensor concatenate(const std::vector<Tensor>& in) {
        Thor::Concatenate::Builder builder;
        builder.network(network_).concatenationAxis(static_cast<uint32_t>(in.front().getDimensions().size() - 1));
        for (const Tensor& tensor : in) builder.featureInput(tensor);
        return builder.build().getFeatureOutput().value();
    }
    Tensor add(Tensor left, Tensor right) { return Thor::Add::Builder().network(network_).left(left).right(right).build().getFeatureOutput().value(); }
    Tensor dropout(Tensor in) { return Thor::DropOut::Builder().network(network_).featureInput(in).dropProportion(0.1f).build().getFeatureOutput().value(); }
    Tensor fullyConnected(Tensor in, uint32_t features, bool gelu, bool of_each) {
        Thor::FullyConnected::Builder builder;
        builder.network(network_).featureInput(in).numOutputFeatures(features).preserveInputPrefixDimensions(of_each).hasBias(true);
        if (gelu)
            builder.activation(Thor::Gelu::Builder().build());
        else
            builder.noActivation();
        return builder.build().getFeatureOutput().value();
    }
    Tensor embedding(Tensor tokens, uint64_t vocabulary, uint64_t features) {
        return Thor::Embedding::Builder().network(network_).featureInput(tokens).vocabularySize(vocabulary).embeddingDim(features).weightsDataType(DataType::BF16).build().getFeatureOutput().value();
    }
    Tensor attention(Tensor in, uint32_t heads) {
        return Thor::Attention::Builder().network(network_).queryInput(in).keyInput(in).valueInput(in).numHeads(heads).hasBias(true).causal().build().getFeatureOutput().value();
    }

    // The network's end: the loss, or in inference the output itself.
    void meanSquaredError(Tensor out, bool inference) {
        if (inference) return output("output", out, DataType::BF16);
        const Tensor labels = input("labels", out.getDimensions());
        output("loss", Thor::MSE::Builder().network(network_).predictions(out).labels(labels).build().getLoss(), DataType::FP32);
    }
    void crossEntropy(Tensor logits, uint32_t classes, bool inference) {
        if (inference) return output("output", logits, DataType::BF16);
        std::vector<uint64_t> dims = logits.getDimensions();
        dims.back() = 1;
        const Tensor labels = input("labels", dims, DataType::UINT32);
        output("loss", Thor::SparseCategoricalCrossEntropy::Builder().network(network_).predictions(logits).labels(labels).numClasses(classes).build().getLoss(), DataType::FP32);
    }

   private:
    void output(const std::string& name, Tensor tensor, DataType dtype) { Thor::NetworkOutput::Builder().network(network_).name(name).inputTensor(tensor).dataType(dtype).build(); }

    Thor::Network& network_;
};

void unet(Layers& l, bool inference) {
    const auto level = [&](Tensor x, uint32_t channels) {
        for (int i = 0; i < 2; ++i) x = l.swish(l.groupNorm(l.conv(x, channels, 3, true)));
        return x;
    };
    const Tensor one = level(l.input("x", {128, 128, 64}), 64);
    const Tensor two = level(l.pool(one, Thor::Pooling::Type::MAX, 2, 2), 128);
    const Tensor three = level(l.pool(two, Thor::Pooling::Type::MAX, 2, 2), 256);
    const Tensor up = level(l.concatenate({l.upsample(three), two}), 128);
    l.meanSquaredError(level(l.concatenate({l.upsample(up), one}), 64), inference);
}

void neck(Layers& l, bool inference) {
    const auto conv = [&](Tensor x, uint32_t channels, uint32_t filter) { return l.swish(l.batchNorm(l.conv(x, channels, filter, false))); };
    const Tensor fine = conv(l.input("p3", {80, 80, 128}), 128, 3), middle = conv(l.input("p4", {40, 40, 256}), 256, 3);
    const Tensor half = conv(l.input("p5", {20, 20, 512}), 256, 1);
    const Tensor a = l.pool(half, Thor::Pooling::Type::MAX, 5, 1), b = l.pool(a, Thor::Pooling::Type::MAX, 5, 1), c = l.pool(b, Thor::Pooling::Type::MAX, 5, 1);
    const Tensor coarse = conv(l.concatenate({half, a, b, c}), 256, 1);
    const Tensor joined = conv(l.concatenate({l.upsample(coarse), middle}), 128, 3);
    l.meanSquaredError(conv(l.concatenate({l.upsample(joined), fine}), 128, 3), inference);
}

void c2f(Layers& l, bool inference) {
    const auto conv = [&](Tensor x, uint32_t channels, uint32_t filter) { return l.swish(l.batchNorm(l.conv(x, channels, filter, false))); };
    std::vector<Tensor> parts = l.split(conv(l.input("x", {80, 80, 128}), 128, 1), {64, 64});
    for (int pair = 0; pair < 2; ++pair) parts.push_back(l.add(conv(conv(parts.back(), 64, 3), 64, 3), parts.back()));
    l.meanSquaredError(conv(l.concatenate(parts), 128, 1), inference);
}

void classifier(Layers& l, bool inference) {
    Tensor x = l.input("x", {112, 112, 32});
    for (const uint32_t channels : {64u, 128u, 256u}) {
        for (int i = 0; i < 2; ++i) x = l.relu(l.conv(x, channels, 3, true));
        x = l.pool(x, Thor::Pooling::Type::MAX, 2, 2);
    }
    x = l.dropout(l.pool(x, Thor::Pooling::Type::AVERAGE, 14, 14));
    l.crossEntropy(l.fullyConnected(x, 1000, false, false), 1000, inference);
}

void language(Layers& l, bool inference) {
    constexpr uint32_t kFeatures = 768, kVocabulary = 32768;
    Tensor x = l.dropout(l.embedding(l.input("tokens", {512}, DataType::UINT32), kVocabulary, kFeatures));
    for (int block = 0; block < 2; ++block) {
        x = l.add(l.dropout(l.attention(l.layerNorm(x), 12)), x);
        x = l.add(l.dropout(l.fullyConnected(l.fullyConnected(l.layerNorm(x), 4 * kFeatures, true, true), kFeatures, false, true)), x);
    }
    l.crossEntropy(l.fullyConnected(l.layerNorm(x), kVocabulary, false, true), kVocabulary, inference);
}

void conformer(Layers& l, bool inference) {
    constexpr uint32_t kFeatures = 512;
    const Tensor x = l.input("x", {1500, kFeatures});
    Tensor of_convolution = l.glu(l.fullyConnected(l.layerNorm(x), 2 * kFeatures, false, true));
    of_convolution = l.swish(l.batchNorm(l.depthwise(of_convolution, 31)));
    const Tensor y = l.add(l.dropout(l.fullyConnected(of_convolution, kFeatures, false, true)), x);
    const Tensor hidden = l.dropout(l.swish(l.fullyConnected(l.layerNorm(y), 4 * kFeatures, false, true)));
    l.meanSquaredError(l.add(l.dropout(l.fullyConnected(hidden, kFeatures, false, true)), y), inference);
}

struct Model {
    std::function<void(Layers&, bool inference)> build;
    uint32_t batch;
};

const std::map<std::string, Model>& models() {
    static const std::map<std::string, Model> all = {{"unet", {unet, 16}}, {"neck", {neck, 32}}, {"c2f", {c2f, 32}}, {"classifier", {classifier, 64}}, {"language", {language, 8}}, {"conformer", {conformer, 32}}};
    return all;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string names = "unet,neck,c2f,classifier,language,conformer", csv;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument.starts_with("--networks=")) {
                names = argument.substr(11);
            } else if (argument.starts_with("--csv=")) {
                csv = argument.substr(6);
            } else {
                throw std::invalid_argument("unknown argument '" + argument + "'");
            }
        }
        FusionCensus census(csv);
        bool placed_all = true;
        std::stringstream list(names);
        for (std::string name; std::getline(list, name, ',');) {
            const auto model = models().find(name);
            if (model == models().end()) throw std::invalid_argument("unknown network '" + name + "' (unet, neck, c2f, classifier, language, conformer)");
            for (const bool inference : {false, true}) {
                const std::string placement = name + (inference ? ", inference" : ", training");
                try {
                    Thor::Network network("census_" + name + (inference ? "_infer" : "_train"));
                    Layers layers(network);
                    model->second.build(layers, inference);
                    if (!inference) (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-20f).decay(0.0f).momentum(0.0f).build();
                    census.add(placement, network.place(model->second.batch, inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference), inference);
                } catch (const std::exception& error) {  // the other networks are still counted
                    std::fprintf(stderr, "thor_fusion_census: %s: %s\n", placement.c_str(), error.what());
                    placed_all = false;
                }
            }
        }
        census.printReasons();
        return placed_all ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "thor_fusion_census: %s\n", error.what());
        return 1;
    }
}
