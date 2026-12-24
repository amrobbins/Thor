// Every loss output is FP32 (plans/Thor_Loss_DType_And_Fused_Reduction_Log_2026-12-23.md): the raw loss and the
// reported loss, whatever the predictions' dtype or the dtype a custom loss expression computes in, and no loss_data_type
// in the serialized form.

#include "DeepLearning/Api/Layers/Loss/CustomLoss.h"
#include "DeepLearning/Api/Layers/Loss/HuberLoss.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/Expression.h"

#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <cmath>
#include <memory>
#include <vector>

using namespace std;

namespace Api = Thor;
namespace Impl = ThorImplementation;

namespace {

Api::Tensor networkInput(Api::Network& network, const char* name, Api::DataType dtype, uint64_t width) {
    return Api::NetworkInput::Builder().network(network).name(name).dimensions({width}).dataType(dtype).build().getFeatureOutput().value();
}

}  // namespace

TEST(LossFp32Output, EveryReportedShapeIsFp32ForEveryPredictionDType) {
    for (Api::DataType dtype :
         {Api::DataType::FP8_E4M3, Api::DataType::FP8_E5M2, Api::DataType::FP16, Api::DataType::BF16, Api::DataType::FP32}) {
        for (int shape = 0; shape < 4; ++shape) {
            SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(dtype) + " shape " + to_string(shape));
            Api::Network network("loss_fp32_output");
            Api::Tensor predictions = networkInput(network, "predictions", dtype, 3);
            Api::Tensor labels = networkInput(network, "labels", dtype, 3);
            Api::MSE::Builder builder;
            builder.network(network).predictions(predictions).labels(labels);
            if (shape == 0)
                builder.reportsBatchLoss();
            else if (shape == 1)
                builder.reportsPerExampleLoss();
            else if (shape == 2)
                builder.reportsPerOutputLoss();
            else
                builder.reportsRawLoss();
            Api::MSE loss = builder.build();
            EXPECT_EQ(loss.getLoss().getDataType(), Api::DataType::FP32);
            EXPECT_EQ(loss.getRawLoss().getDataType(), Api::DataType::FP32);
            EXPECT_FALSE(loss.architectureJson().contains("loss_data_type"));
        }
    }
}

TEST(LossFp32Output, ACustomLossExpressionComputedInFp16IsStoredInFp32) {
    Api::Network network("custom_loss_fp16_expression");
    Api::Tensor predictions = networkInput(network, "predictions", Api::DataType::FP16, 4);
    Api::Tensor labels = networkInput(network, "labels", Api::DataType::FP16, 4);
    const Impl::Expression p = Impl::Expression::input("predictions", Api::DataType::FP16, Api::DataType::FP16);
    const Impl::Expression y = Impl::Expression::input("labels", Api::DataType::FP16, Api::DataType::FP16);
    const Impl::Expression diff = p - y;
    Impl::DynamicExpression expression = Impl::DynamicExpression::fromExpressionDefinition(Impl::ExpressionDefinition::fromOutputs(
        Impl::Expression::outputs({{"loss", (diff * diff).withOutputDType(Api::DataType::FP16)}})));
    Api::CustomLoss loss =
        Api::CustomLoss::Builder().network(network).lossExpression(expression).predictions(predictions).labels(labels).reportsRawLoss().build();
    EXPECT_EQ(loss.getLoss().getDataType(), Api::DataType::FP32);
}

// A BATCH loss reports one value: its output has no batch-capacity axis, so the converter in front of an FP16
// NetworkOutput (a CustomLayer) takes the batch's 8 examples as cardinality, not as a bound on its input's batch axis
// of 1 (it was refused before: LossShaper did not say its output had no batch axis).
TEST(LossFp32Output, ABatchLossFeedsALayerAfterItForAFullBatch) {
    constexpr uint32_t batchSize = 8;
    constexpr uint32_t width = 3;
    for (bool huber : {false, true}) {
        SCOPED_TRACE(huber ? "HuberLoss" : "MSE");
        Api::Network network("batch_loss_converter");
        Api::NetworkInput predictionsInput =
            Api::NetworkInput::Builder().network(network).name("predictions").dimensions({width}).dataType(Api::DataType::FP32).build();
        Api::NetworkInput labelsInput =
            Api::NetworkInput::Builder().network(network).name("labels").dimensions({width}).dataType(Api::DataType::FP32).build();
        Api::Tensor reported;
        if (huber) {
            reported = Api::HuberLoss::Builder()
                           .network(network)
                           .predictions(predictionsInput.getFeatureOutput().value())
                           .labels(labelsInput.getFeatureOutput().value())
                           .delta(100.0f)
                           .reportsBatchLoss()
                           .build()
                           .getLoss();
        } else {
            reported = Api::MSE::Builder()
                           .network(network)
                           .predictions(predictionsInput.getFeatureOutput().value())
                           .labels(labelsInput.getFeatureOutput().value())
                           .reportsBatchLoss()
                           .build()
                           .getLoss();
        }
        Api::NetworkOutput::Builder().network(network).name("loss").inputTensor(reported).dataType(Api::DataType::FP16).build();

        shared_ptr<Api::PlacedNetwork> placed = network.place(batchSize, false, {0}, 1);
        ASSERT_NE(placed, nullptr);
        Impl::StampedNetwork& stamped = placed->getStampedNetwork(0);
        auto physicalPredictions = dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(predictionsInput.getId()));
        auto physicalLabels = dynamic_pointer_cast<Impl::NetworkInput>(stamped.getPhysicalLayerFromApiLayer(labelsInput.getId()));
        // The FP16 output is a converter and the output (a multi-layer API layer): the physical output by its name.
        shared_ptr<Impl::NetworkOutput> physicalOutput;
        for (const shared_ptr<Impl::NetworkOutput>& output : stamped.getOutputs())
            if (output->getName() == "loss")
                physicalOutput = output;
        ASSERT_NE(physicalPredictions, nullptr);
        ASSERT_NE(physicalLabels, nullptr);
        ASSERT_NE(physicalOutput, nullptr);

        const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
        const Impl::TensorDescriptor descriptor(Api::DataType::FP32, {batchSize, width});
        Impl::Tensor predictions(cpu, descriptor);
        Impl::Tensor labels(cpu, descriptor);
        double expected = 0.0;
        for (uint32_t i = 0; i < batchSize * width; ++i) {
            const float p = 0.25f * static_cast<float>(i % 7);
            const float y = 0.125f * static_cast<float>(i % 5);
            predictions.getMemPtr<float>()[i] = p;
            labels.getMemPtr<float>()[i] = y;
            const double d = static_cast<double>(p) - static_cast<double>(y);
            expected += huber ? 0.5 * d * d : d * d;
        }
        expected /= batchSize;

        ASSERT_NO_THROW(physicalPredictions->forward(predictions, false, batchSize));
        ASSERT_NO_THROW(physicalLabels->forward(labels, false, batchSize));
        Stream stream = physicalLabels->getStream();
        stream.waitEvent(physicalOutput->getOutputReadyEvent());
        stream.synchronize();

        Impl::Tensor out = physicalOutput->getFeatureOutput().value();
        ASSERT_EQ(out.getDataType(), Api::DataType::FP16);
        const float got = __half2float(out.getMemPtr<half>()[0]);
        EXPECT_NEAR(got, expected, std::abs(expected) * 2.0e-3 + 1.0e-3);
    }
}
