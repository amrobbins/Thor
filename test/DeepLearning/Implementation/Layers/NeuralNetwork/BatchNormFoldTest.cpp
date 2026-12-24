#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormFold.h"
#include "DeepLearning/Implementation/Layers/NeuralNetwork/BatchNormalization.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace ThorImplementation;

namespace {

const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);

// `value` as `dtype` holds it (to nearest).
float held(DataType dtype, float value) {
    if (dtype == DataType::BF16)
        return __bfloat162float(__float2bfloat16(value));
    if (dtype == DataType::FP16)
        return __half2float(__float2half(value));
    return value;
}

void write(Tensor device, const vector<float>& values, Stream& stream) {
    Tensor host = device.clone(cpu);
    ASSERT_EQ(host.getTotalNumElements(), values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        switch (host.getDataType()) {
            case DataType::BF16:
                host.getMemPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
                break;
            case DataType::FP16:
                host.getMemPtr<half>()[i] = __float2half(values[i]);
                break;
            default:
                host.getMemPtr<float>()[i] = values[i];
                break;
        }
    }
    device.copyFromAsync(host, stream);
    stream.synchronize();
}

vector<float> read(const Tensor& device, Stream& stream) {
    Tensor host = device.clone(cpu);
    host.copyFromAsync(device, stream);
    stream.synchronize();
    vector<float> values(host.getTotalNumElements());
    for (size_t i = 0; i < values.size(); ++i) {
        switch (host.getDataType()) {
            case DataType::BF16:
                values[i] = __bfloat162float(host.getMemPtr<__nv_bfloat16>()[i]);
                break;
            case DataType::FP16:
                values[i] = __half2float(host.getMemPtr<half>()[i]);
                break;
            default:
                values[i] = host.getMemPtr<float>()[i];
                break;
        }
    }
    return values;
}

vector<float> uniform(mt19937& generator, size_t count, float low, float high) {
    uniform_real_distribution<float> distribution(low, high);
    vector<float> values(count);
    for (float& value : values)
        value = distribution(generator);
    return values;
}

// A parameter with its storage on the GPU, holding `values` as its type holds them (which it returns).
shared_ptr<PhysicalParameter> parameter(const string& name, const vector<uint64_t>& shape, DataType dtype, vector<float>& values, Stream& stream) {
    auto made = make_shared<PhysicalParameter>(name, true, shape, dtype);
    made->compileStorage(Tensor(gpu, TensorDescriptor(DataType::FP32, {1})));
    for (float& value : values)
        value = held(dtype, value);
    write(made->getStorage().value(), values, stream);
    made->noteValuesChanged();
    return made;
}

// One step of `dtype`, relative: what rounding the FP32 fold once to the type may differ by from rounding the double one
// (a tie that falls the other way).
double step(DataType dtype) { return dtype == DataType::BF16 ? 1.0 / 128.0 : dtype == DataType::FP16 ? 1.0 / 1024.0 : 4.0e-6; }

struct Folded {
    vector<double> filter, bias;
    // The size of what each bias is the sum of: |s (b - mean)| + |shift| (the terms may cancel).
    vector<double> biasTerms;
};

// The definition, in double: W'[k, ...] = s[k] W[k, ...], b'[k] = s[k] (b[k] - mean[k]) + shift[k], s = scale / sqrt(variance + epsilon).
Folded reference(const vector<float>& filter,
                 const vector<float>& bias,
                 const vector<float>& scale,
                 const vector<float>& shift,
                 const vector<float>& mean,
                 const vector<float>& variance,
                 double epsilon) {
    const size_t channels = scale.size(), taps = filter.size() / channels;
    Folded folded;
    folded.filter.resize(filter.size());
    folded.bias.resize(channels);
    folded.biasTerms.resize(channels);
    for (size_t k = 0; k < channels; ++k) {
        const double s = static_cast<double>(scale[k]) / sqrt(static_cast<double>(variance[k]) + epsilon);
        for (size_t t = 0; t < taps; ++t)
            folded.filter[k * taps + t] = s * filter[k * taps + t];
        const double scaled = s * ((bias.empty() ? 0.0 : static_cast<double>(bias[k])) - mean[k]);
        folded.bias[k] = scaled + shift[k];
        folded.biasTerms[k] = fabs(scaled) + fabs(static_cast<double>(shift[k]));
    }
    return folded;
}

// Each within a step of the type at the size of `sizes` (the values' own where none are given).
void expectHeld(const vector<float>& actual, const vector<double>& expected, DataType dtype, const string& what, const vector<double>& sizes = {}) {
    ASSERT_EQ(actual.size(), expected.size());
    size_t worstAt = 0;
    double worst = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double size = (sizes.empty() ? fabs(expected[i]) : sizes[i]) + 1e-6;
        const double difference = fabs(static_cast<double>(actual[i]) - expected[i]) / size;
        if (difference > worst) {
            worst = difference;
            worstAt = i;
        }
    }
    EXPECT_LE(worst, step(dtype)) << what << " at " << worstAt << ": " << actual[worstAt] << " against " << expected[worstAt];
}

// The fold of a [K, R, S, C] filter of `dtype`, with a bias of its type or none: the tensors it gives the convolution,
// what it writes them with, when it writes them again, and that it leaves the six parameters as they were.
void foldsToTheDefinition(DataType dtype, bool withBias) {
    SCOPED_TRACE(string(dtype == DataType::BF16 ? "BF16" : dtype == DataType::FP16 ? "FP16" : "FP32") + (withBias ? " with a bias" : " without a bias"));
    constexpr uint64_t K = 24, R = 3, S = 2, C = 5;
    constexpr double epsilon = 1.0e-3;
    Stream stream = Stream::getNextUploadStream(0);
    mt19937 generator(dtype == DataType::BF16 ? 11 : dtype == DataType::FP16 ? 12 : 13);

    vector<float> w = uniform(generator, K * R * S * C, -1.0f, 1.0f), b = uniform(generator, K, -1.0f, 1.0f);
    // Scales of both signs, and variances down to where epsilon matters.
    vector<float> gamma = uniform(generator, K, -2.0f, 2.0f), beta = uniform(generator, K, -1.0f, 1.0f);
    vector<float> mu = uniform(generator, K, -1.0f, 1.0f), sigma2 = uniform(generator, K, 0.0f, 3.0f);
    sigma2[0] = 0.0f;
    const shared_ptr<PhysicalParameter> filter = parameter("weights", {K, R, S, C}, dtype, w, stream);
    const shared_ptr<PhysicalParameter> bias = withBias ? parameter("biases", {K}, dtype, b, stream) : nullptr;
    const shared_ptr<PhysicalParameter> scale = parameter("weights", {K}, DataType::FP32, gamma, stream);
    const shared_ptr<PhysicalParameter> shift = parameter("biases", {K}, DataType::FP32, beta, stream);
    const shared_ptr<PhysicalParameter> mean = parameter("running_mean", {K}, DataType::FP32, mu, stream);
    const shared_ptr<PhysicalParameter> variance = parameter("running_variance", {K}, DataType::FP32, sigma2, stream);
    if (!withBias)
        b.clear();

    BatchNormFold fold(filter, bias, "biases");
    EXPECT_FALSE(fold.hasNormalization());
    // The tensors are the fold's own: the filter's descriptor and [K] of its type, the same ones at every call.
    const PreparedDynamicExpression::TensorMap tensors = fold.tensors();
    ASSERT_EQ(tensors.size(), 2u);
    const Tensor foldedFilter = tensors.at("weights"), foldedBias = tensors.at("biases");
    EXPECT_EQ(foldedFilter.getDescriptor(), filter->getStorage()->getDescriptor());
    EXPECT_EQ(foldedBias.getDescriptor(), TensorDescriptor(dtype, {K}));
    EXPECT_NE(foldedFilter.getMemPtr<void>(), filter->getStorage()->getMemPtr<void>());
    EXPECT_EQ(fold.tensors().at("weights").getMemPtr<void>(), foldedFilter.getMemPtr<void>());
    EXPECT_EQ(fold.tensors().at("biases").getMemPtr<void>(), foldedBias.getMemPtr<void>());

    // The stream alone stamps nothing; the normalization's parameters do the rest.
    fold.compile(stream);
    EXPECT_FALSE(fold.stamped());
    EXPECT_THROW((void)fold.refresh(), std::runtime_error);
    fold.setNormalization(scale, shift, mean, variance, epsilon);
    EXPECT_THROW(fold.setNormalization(scale, shift, mean, variance, epsilon), std::runtime_error);
    fold.normalizationCompiled();
    ASSERT_TRUE(fold.stamped());
    EXPECT_EQ(fold.folds(), 0u);

    EXPECT_TRUE(fold.refresh());
    EXPECT_FALSE(fold.refresh()) << "nothing changed";
    EXPECT_EQ(fold.folds(), 1u);
    Folded expected = reference(w, b, gamma, beta, mu, sigma2, epsilon);
    expectHeld(read(foldedFilter, stream), expected.filter, dtype, "the folded filter");
    expectHeld(read(foldedBias, stream), expected.bias, dtype, "the folded bias", expected.biasTerms);

    // A change of any of the six folds again: the variance, then the filter.
    sigma2 = uniform(generator, K, 0.5f, 2.0f);
    write(variance->getStorage().value(), sigma2, stream);
    variance->noteValuesChanged();
    EXPECT_TRUE(fold.refresh());
    expected = reference(w, b, gamma, beta, mu, sigma2, epsilon);
    expectHeld(read(foldedFilter, stream), expected.filter, dtype, "the folded filter after the variance changed");
    expectHeld(read(foldedBias, stream), expected.bias, dtype, "the folded bias after the variance changed", expected.biasTerms);
    vector<float> again = uniform(generator, K * R * S * C, -1.0f, 1.0f);
    for (float& value : again)
        value = held(dtype, value);
    write(filter->getStorage().value(), again, stream);
    filter->noteValuesChanged();
    EXPECT_TRUE(fold.refresh());
    EXPECT_FALSE(fold.refresh());
    EXPECT_EQ(fold.folds(), 3u);
    expected = reference(again, b, gamma, beta, mu, sigma2, epsilon);
    expectHeld(read(foldedFilter, stream), expected.filter, dtype, "the folded filter after the filter changed");

    // The parameters are what was written to them.
    EXPECT_EQ(read(filter->getStorage().value(), stream), again);
    EXPECT_EQ(read(scale->getStorage().value(), stream), gamma);
    EXPECT_EQ(read(variance->getStorage().value(), stream), sigma2);
    if (withBias) {
        EXPECT_EQ(read(bias->getStorage().value(), stream), b);
    }
}

}  // namespace

TEST(BatchNormFold, TheFoldedFilterAndBiasAreTheDefinitions) {
    for (const DataType dtype : {DataType::FP32, DataType::BF16, DataType::FP16}) {
        foldsToTheDefinition(dtype, false);
        foldsToTheDefinition(dtype, true);
    }
}

// What cannot fold says so: a layer that trains, a normalization whose channels are not the filter's, a bias under
// another name.
TEST(BatchNormFold, RefusesWhatDoesNotFold) {
    Stream stream = Stream::getNextUploadStream(0);
    vector<float> w(8 * 3 * 3 * 4, 0.5f), ones(8, 1.0f), six(6, 1.0f);
    const shared_ptr<PhysicalParameter> filter = parameter("weights", {8, 3, 3, 4}, DataType::FP32, w, stream);
    const shared_ptr<PhysicalParameter> other = parameter("offsets", {8}, DataType::FP32, ones, stream);
    EXPECT_ANY_THROW(BatchNormFold(nullptr, nullptr, "biases"));
    EXPECT_ANY_THROW(BatchNormFold(filter, other, "biases"));
    EXPECT_ANY_THROW(BatchNormFold(filter, nullptr, "weights"));

    // Six channels behind a filter of eight.
    BatchNormFold fold(filter, nullptr, "biases");
    fold.setNormalization(parameter("weights", {6}, DataType::FP32, six, stream), parameter("biases", {6}, DataType::FP32, six, stream),
                          parameter("running_mean", {6}, DataType::FP32, six, stream),
                          parameter("running_variance", {6}, DataType::FP32, six, stream), 1.0e-3);
    EXPECT_THROW(fold.compile(stream), std::runtime_error);

    // A normalization that trains normalizes by its batch's statistics.
    BatchNormalization training(gpu, /*inferenceOnly=*/false, 0);
    EXPECT_THROW(training.foldInto(make_shared<BatchNormFold>(filter, nullptr, "biases")), std::runtime_error);
    BatchNormalization inference(gpu, /*inferenceOnly=*/true, 0);
    EXPECT_FALSE(inference.isFolded());
    EXPECT_FALSE(inference.handsFeatureInputOn());
    const auto taken = make_shared<BatchNormFold>(filter, nullptr, "biases");
    inference.foldInto(taken);
    EXPECT_TRUE(inference.isFolded());
    EXPECT_TRUE(inference.handsFeatureInputOn());
    EXPECT_TRUE(taken->hasNormalization());
    EXPECT_THROW(inference.foldInto(make_shared<BatchNormFold>(filter, nullptr, "biases")), std::runtime_error);
}
