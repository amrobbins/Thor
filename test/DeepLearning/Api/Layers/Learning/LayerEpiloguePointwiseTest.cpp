// Where a layer runs its epilogue, and what it accepts there (LayerEpilogue's note). FullyConnected, Attention and RMSNorm
// compute their output folded to [rows, features] and run a dense input's epilogue on the public shape, which it must
// keep. A ragged input's packed values have no dense public shape, so there these layers, and Transpose and Activation,
// accept only a pointwise epilogue. A reduction over the sequence axis, broadcast back, is the example: on the fold it
// would reduce over the features.
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Learning/LayerEpilogue.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/Transpose.h"
#include "DeepLearning/Api/Network/Network.h"
#include "Utilities/Expression/ExprOp.h"

#include "gtest/gtest.h"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Thor;
using Expression = ThorImplementation::Expression;
using ExprOp = ThorImplementation::ExprOp;

namespace {

void expectRefusal(const std::function<void()>& fn, const std::string& expectedMessage) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find(expectedMessage), std::string::npos) << message;
        return;
    }
    ADD_FAILURE() << "Expected std::invalid_argument containing: " << expectedMessage;
}

void expectNotPointwise(const std::function<void()>& fn, const std::string& layerType) {
    expectRefusal(fn, layerType + " epilogue must be pointwise on a ragged input");
}

void expectShapeNotKept(const std::function<void()>& fn, const std::string& layerType) {
    expectRefusal(fn, layerType + " epilogue must keep the output's shape");
}

// Shape-keeping, and not pointwise: the mean over axis 1, broadcast back.
Expression centeredOnAxis1(const Expression& x) { return x - x.reduce_mean({1}); }

// Not shape-keeping: the mean over axis 1, kept as a size-1 axis.
Expression meanOnAxis1(const Expression& x) { return x.reduce_mean({1}); }

Expression affine(const Expression& x) { return x * 2.0f + 1.0f; }

ThorImplementation::ExpressionDefinition fullyConnectedDefinition(const Expression& epilogue) {
    return FullyConnected::makeEpilogueDefinition(epilogue);
}

RaggedTensor raggedFp16Input(Network& network, const std::string& name) {
    return RaggedNetworkInput::Builder()
        .network(network)
        .name(name)
        .valuesDataType(DataType::FP16)
        .offsetsDataType(DataType::UINT32)
        .trailingDimensions({16})
        .maxValuesPerRow(4)
        .build();
}

}  // namespace

TEST(LayerEpiloguePointwise, PointwiseOpsAreTheElementwiseOnes) {
    for (ExprOp op : {ExprOp::INPUT, ExprOp::SCALAR_FP, ExprOp::ADD, ExprOp::EXP, ExprOp::CAST, ExprOp::WHERE,
                      ExprOp::MAX_GRAD_LEFT, ExprOp::DROPOUT, ExprOp::STOCHASTIC_ROUND_BF16}) {
        EXPECT_TRUE(ThorImplementation::isPointwiseOp(op)) << ThorImplementation::opName(op);
    }
    for (ExprOp op : {ExprOp::FILL, ExprOp::RESHAPE, ExprOp::TRANSPOSE, ExprOp::BROADCAST_TO, ExprOp::REDUCE_AVG,
                      ExprOp::SOFTMAX, ExprOp::TAKE_ALONG_AXIS, ExprOp::STRIDED_VIEW, ExprOp::MATMUL, ExprOp::ROPE}) {
        EXPECT_FALSE(ThorImplementation::isPointwiseOp(op)) << ThorImplementation::opName(op);
    }
}

TEST(LayerEpiloguePointwise, AnEpilogueOnThePublicShapeMustKeepIt) {
    const std::vector<uint64_t> dims = {2, 5, 8};
    EXPECT_NO_THROW(
        LayerEpilogue::validateShapePreserving(fullyConnectedDefinition(centeredOnAxis1(FullyConnected::epilogueInput())), dims, "FullyConnected"));
    EXPECT_NO_THROW(
        LayerEpilogue::validateShapePreserving(fullyConnectedDefinition(affine(FullyConnected::epilogueInput())), dims, "FullyConnected"));

    expectRefusal(
        [&] {
            LayerEpilogue::validateShapePreserving(fullyConnectedDefinition(meanOnAxis1(FullyConnected::epilogueInput())), dims, "FullyConnected");
        },
        "FullyConnected epilogue must keep the output's shape: it maps [2, 5, 8] to [2, 1, 8].");
    // Shapes the rules refuse outright.
    expectShapeNotKept(
        [&] {
            LayerEpilogue::validateShapePreserving(fullyConnectedDefinition(FullyConnected::epilogueInput().reshape({1})), dims, "FullyConnected");
        },
        "FullyConnected");
    expectShapeNotKept(
        [&] {
            LayerEpilogue::validateShapePreserving(
                fullyConnectedDefinition(FullyConnected::epilogueInput().broadcastTo({2, 3})), dims, "FullyConnected");
        },
        "FullyConnected");
}

// The check a folding layer makes when it is built and when it is deserialized.
TEST(LayerEpiloguePointwise, FoldingLayersTakeANonPointwiseEpilogueOnlyOnADenseInput) {
    const ThorImplementation::ExpressionDefinition centered = fullyConnectedDefinition(centeredOnAxis1(FullyConnected::epilogueInput()));
    EXPECT_NO_THROW(LayerEpilogue::validateForFoldingLayer(centered, /*raggedInput=*/false, {2, 5, 8}, "FullyConnected"));
    expectNotPointwise([&] { LayerEpilogue::validateForFoldingLayer(centered, /*raggedInput=*/true, {2, 5, 8}, "FullyConnected"); },
                       "FullyConnected");

    const ThorImplementation::ExpressionDefinition scaled = fullyConnectedDefinition(affine(FullyConnected::epilogueInput()));
    EXPECT_NO_THROW(LayerEpilogue::validateForFoldingLayer(scaled, /*raggedInput=*/true, {2, 5, 8}, "FullyConnected"));
}

TEST(LayerEpiloguePointwise, DenseFoldingLayersBuildWithAShapeKeepingEpilogue) {
    Network network("layerEpilogueDenseFoldingLayers");
    const Tensor fp16Input =
        NetworkInput::Builder().network(network).name("fp16_input").dimensions({5, 8}).dataType(DataType::FP16).build().getFeatureOutput().value();
    const Tensor fp32Input =
        NetworkInput::Builder().network(network).name("fp32_input").dimensions({5, 8}).dataType(DataType::FP32).build().getFeatureOutput().value();
    const Tensor bf16Input =
        NetworkInput::Builder().network(network).name("bf16_input").dimensions({5, 8}).dataType(DataType::BF16).build().getFeatureOutput().value();

    auto fullyConnected = [&](const Expression& epilogue) {
        (void)FullyConnected::Builder()
            .network(network)
            .featureInput(fp16Input)
            .numOutputFeatures(4)
            .preserveInputPrefixDimensions(true)
            .noActivation()
            .epilogue(epilogue)
            .build();
    };
    auto rmsNorm = [&](const Expression& epilogue) {
        (void)RMSNorm::Builder().network(network).featureInput(fp32Input).epilogue(epilogue).build();
    };
    auto attention = [&](const Expression& epilogue) {
        (void)Attention::Builder()
            .network(network)
            .queryInput(bf16Input)
            .keyInput(bf16Input)
            .valueInput(bf16Input)
            .numHeads(2)
            .headDim(4)
            .outputDataType(DataType::BF16)
            .epilogue(epilogue)
            .build();
    };

    EXPECT_NO_THROW(fullyConnected(centeredOnAxis1(FullyConnected::epilogueInput())));
    EXPECT_NO_THROW(rmsNorm(centeredOnAxis1(RMSNorm::epilogueInput())));
    EXPECT_NO_THROW(attention(centeredOnAxis1(Attention::epilogueInput())));

    expectShapeNotKept([&] { fullyConnected(meanOnAxis1(FullyConnected::epilogueInput())); }, "FullyConnected");
    expectShapeNotKept([&] { rmsNorm(meanOnAxis1(RMSNorm::epilogueInput())); }, "RMSNorm");
    expectShapeNotKept([&] { attention(meanOnAxis1(Attention::epilogueInput())); }, "Attention");
}

TEST(LayerEpiloguePointwise, RaggedFoldingLayersRefuseANonPointwiseEpilogue) {
    Network network("layerEpilogueRaggedFoldingLayers");
    const RaggedTensor ragged = raggedFp16Input(network, "ragged_input");

    expectNotPointwise(
        [&] {
            (void)FullyConnected::Builder()
                .network(network)
                .featureInput(ragged)
                .numOutputFeatures(16)
                .noActivation()
                .epilogue(centeredOnAxis1(FullyConnected::epilogueInput()))
                .build();
        },
        "FullyConnected");
    expectNotPointwise(
        [&] { (void)RMSNorm::Builder().network(network).featureInput(ragged).epilogue(centeredOnAxis1(RMSNorm::epilogueInput())).build(); },
        "RMSNorm");
    expectNotPointwise(
        [&] {
            (void)Attention::Builder()
                .network(network)
                .queryInput(ragged)
                .keyInput(ragged)
                .valueInput(ragged)
                .numHeads(1)
                .headDim(16)
                .epilogue(centeredOnAxis1(Attention::epilogueInput()))
                .build();
        },
        "Attention");
}

TEST(LayerEpiloguePointwise, TransposeRefusesANonPointwiseEpilogueOnlyOnARaggedInput) {
    Network network("layerEpiloguePointwiseTranspose");
    const RaggedTensor ragged = RaggedTensor::logical(Tensor(DataType::FP32, {8, 2, 3, 4}), Tensor(DataType::UINT64, {1}), 8);
    expectNotPointwise(
        [&] {
            (void)Transpose::Builder().network(network).featureInput(ragged).epilogue(centeredOnAxis1(Transpose::epilogueInput())).build();
        },
        "Transpose");

    // On a dense input it runs on the public shape.
    EXPECT_NO_THROW((void)Transpose::Builder()
                        .network(network)
                        .featureInput(Tensor(DataType::FP32, {4, 8}))
                        .epilogue(centeredOnAxis1(Transpose::epilogueInput()))
                        .build());
}

TEST(LayerEpiloguePointwise, ActivationRefusesANonPointwiseEpilogueOnlyOnARaggedInput) {
    Network network("layerEpiloguePointwiseActivation");
    const RaggedTensor ragged = RaggedTensor::logical(Tensor(DataType::FP32, {11, 3, 10}), Tensor(DataType::UINT32, {1}), 11);
    try {
        (void)Relu::Builder().network(network).featureInput(ragged).epilogue(centeredOnAxis1(Activation::epilogueInput())).build();
        ADD_FAILURE() << "Expected a ragged Relu to refuse a non-pointwise epilogue.";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("epilogue must be pointwise on a ragged input"), std::string::npos) << e.what();
    }

    // On a dense input it runs on the public shape.
    EXPECT_NO_THROW((void)Relu::Builder()
                        .network(network)
                        .featureInput(Tensor(DataType::FP32, {4, 8}))
                        .epilogue(centeredOnAxis1(Activation::epilogueInput()))
                        .build());
}
