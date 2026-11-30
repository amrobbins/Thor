#include "DeepLearning/Api/Initializers/Glorot.h"
#include "DeepLearning/Api/Parameter/ParameterConstraint.h"
#include "DeepLearning/Api/Parameter/ParameterSpecification.h"
#include "DeepLearning/Implementation/Layers/Optimizers/Optimizer.h"
#include "DeepLearning/Implementation/Parameter/ParameterConstraint.h"
#include "DeepLearning/Implementation/Parameter/PhysicalParameter.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include "gtest/gtest.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace Api = Thor;
namespace Impl = ThorImplementation;
using namespace std;

namespace {

class NoOpOptimizer final : public Impl::Optimizer {
   public:
    NoOpOptimizer() : Impl::Optimizer(0xC01157) {}

    void compile(const Impl::Tensor& weights, Stream& gradientUpdateStream, bool materializeDenseGradient = true) override {
        (void)materializeDenseGradient;
        this->weights = weights;
        this->gradientUpdateStream = gradientUpdateStream;
        compiled = true;
    }

    void updateWeights(uint32_t batchSize) override { (void)batchSize; }

    std::unordered_map<std::string, float> updateHyperParameters(uint64_t epoch, uint64_t batch, uint64_t batchesPerEpoch) override {
        (void)epoch;
        (void)batch;
        (void)batchesPerEpoch;
        return {};
    }

    std::unordered_map<std::string, float> getAllHyperParameters() override { return {}; }

    std::shared_ptr<Impl::Optimizer> clone() const override { return std::make_shared<NoOpOptimizer>(); }
};

Impl::Tensor makeCpuFp32Tensor(const std::vector<float>& values) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::TensorDescriptor descriptor(Impl::DataType::FP32, {static_cast<uint64_t>(values.size())});
    Impl::Tensor tensor(cpu, descriptor);
    std::copy(values.begin(), values.end(), tensor.getMemPtr<float>());
    return tensor;
}

std::vector<float> copyGpuFp32TensorToVector(const Impl::Tensor& gpuTensor, Stream& stream) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor host(cpu, gpuTensor.getDescriptor());
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    const float* begin = host.getMemPtr<float>();
    return std::vector<float>(begin, begin + host.getTotalNumElements());
}

template <typename StorageT>
Impl::Tensor makeCpuFloatingTensor(Impl::DataType dataType, const std::vector<float>& values) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::TensorDescriptor descriptor(dataType, {static_cast<uint64_t>(values.size())});
    Impl::Tensor tensor(cpu, descriptor);
    StorageT* ptr = tensor.getMemPtr<StorageT>();
    for (size_t i = 0; i < values.size(); ++i) {
        ptr[i] = StorageT(values[i]);
    }
    return tensor;
}

template <typename StorageT>
std::vector<float> copyGpuFloatingTensorToFloatVector(const Impl::Tensor& gpuTensor, Stream& stream) {
    Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Impl::Tensor host(cpu, gpuTensor.getDescriptor());
    host.copyFromAsync(gpuTensor, stream);
    stream.synchronize();
    const StorageT* begin = host.getMemPtr<StorageT>();
    std::vector<float> result;
    result.reserve(host.getTotalNumElements());
    for (uint64_t i = 0; i < host.getTotalNumElements(); ++i) {
        result.push_back(static_cast<float>(begin[i]));
    }
    return result;
}


void expectConstraintProjectsFp32(std::shared_ptr<Impl::ParameterConstraint> constraint,
                                  const std::vector<float>& inputValues,
                                  const std::vector<float>& expectedValues) {
    Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
    Impl::TensorDescriptor inputDescriptor(Impl::DataType::FP32, {1});
    Impl::Tensor input(gpu, inputDescriptor);
    Stream stream(0);

    Impl::PhysicalParameter parameter("weights", true, {inputValues.size()}, Impl::DataType::FP32);
    parameter.compileStorage(input);
    parameter.setOptimizer(std::make_shared<NoOpOptimizer>());
    parameter.addConstraint(constraint);
    parameter.compileOptimizer(stream, /*inferenceOnly=*/false);

    Impl::Tensor hostValues = makeCpuFp32Tensor(inputValues);
    Impl::Tensor storage = parameter.getStorage().value();
    storage.copyFromAsync(hostValues, stream);
    stream.synchronize();

    ASSERT_TRUE(parameter.applyGradient(/*batchSize=*/1));
    std::vector<float> constrained = copyGpuFp32TensorToVector(storage, stream);

    ASSERT_EQ(constrained.size(), expectedValues.size());
    for (size_t i = 0; i < expectedValues.size(); ++i) {
        EXPECT_FLOAT_EQ(constrained[i], expectedValues[i]) << "index " << i;
    }
}

}  // namespace

TEST(ParameterConstraint, NonNegativeArchitectureJsonRoundTrips) {
    Api::NonNegativeParameterConstraint constraint;
    nlohmann::json j = constraint.architectureJson();

    EXPECT_EQ(j.at("version").get<std::string>(), Api::ParameterConstraint::getVersion());
    EXPECT_EQ(j.at("constraint_type").get<std::string>(), "non_negative");

    std::shared_ptr<Api::ParameterConstraint> roundTrip = Api::ParameterConstraint::deserialize(j);
    ASSERT_NE(roundTrip, nullptr);
    EXPECT_EQ(roundTrip->getConstraintType(), "non_negative");
}

TEST(ParameterConstraint, ParameterSpecificationCarriesAndSerializesConstraints) {
    auto initializer = Api::Glorot::Builder().build();
    auto nonNegative = std::make_shared<Api::NonNegativeParameterConstraint>();

    Api::ParameterSpecification parameter = Api::ParameterSpecification::Builder()
                                               .name("weights")
                                               .shape({4, 7})
                                               .dtype(Api::DataType::FP32)
                                               .initializer(initializer)
                                               .trainable(true)
                                               .constraint(nonNegative)
                                               .build();

    EXPECT_TRUE(parameter.hasConstraints());
    ASSERT_EQ(parameter.getConstraints().size(), 1);
    EXPECT_EQ(parameter.getConstraints()[0]->getConstraintType(), "non_negative");

    nlohmann::json j = parameter.architectureJson();
    ASSERT_TRUE(j.contains("constraints"));
    ASSERT_EQ(j.at("constraints").size(), 1);
    EXPECT_EQ(j.at("constraints")[0].at("constraint_type").get<std::string>(), "non_negative");

    std::shared_ptr<Impl::PhysicalParameter> physical = parameter.stamp();
    ASSERT_NE(physical, nullptr);
    EXPECT_TRUE(physical->hasConstraints());
    ASSERT_EQ(physical->getConstraints().size(), 1);
    EXPECT_EQ(physical->getConstraints()[0]->getConstraintType(), "non_negative");
}

TEST(ParameterConstraint, NonNegativeAppliesAfterPhysicalParameterGradientUpdate) {
    Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
    Impl::TensorDescriptor inputDescriptor(Impl::DataType::FP32, {1});
    Impl::Tensor input(gpu, inputDescriptor);
    Stream stream(0);

    Impl::PhysicalParameter parameter("weights", true, {6}, Impl::DataType::FP32);
    parameter.compileStorage(input);
    parameter.setOptimizer(std::make_shared<NoOpOptimizer>());
    parameter.addConstraint(std::make_shared<Impl::NonNegativeParameterConstraint>());
    parameter.compileOptimizer(stream, /*inferenceOnly=*/false);

    Impl::Tensor hostValues = makeCpuFp32Tensor({-3.0f, -0.25f, 0.0f, 0.5f, 4.0f, -9.0f});
    Impl::Tensor storage = parameter.getStorage().value();
    storage.copyFromAsync(hostValues, stream);
    stream.synchronize();

    ASSERT_TRUE(parameter.applyGradient(/*batchSize=*/1));
    std::vector<float> constrained = copyGpuFp32TensorToVector(storage, stream);

    const std::vector<float> expected = {0.0f, 0.0f, 0.0f, 0.5f, 4.0f, 0.0f};
    ASSERT_EQ(constrained.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(constrained[i], expected[i]) << "index " << i;
    }
}

TEST(ParameterConstraint, NonNegativeSupportsFp8E4M3) {
    Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
    Impl::TensorDescriptor inputDescriptor(Impl::DataType::FP32, {1});
    Impl::Tensor input(gpu, inputDescriptor);
    Stream stream(0);

    Impl::PhysicalParameter parameter("weights", true, {6}, Impl::DataType::FP8_E4M3);
    parameter.compileStorage(input);
    parameter.setOptimizer(std::make_shared<NoOpOptimizer>());
    parameter.addConstraint(std::make_shared<Impl::NonNegativeParameterConstraint>());
    parameter.compileOptimizer(stream, /*inferenceOnly=*/false);

    Impl::Tensor hostValues = makeCpuFloatingTensor<__nv_fp8_e4m3>(Impl::DataType::FP8_E4M3,
                                                                   {-3.0f, -0.25f, 0.0f, 0.5f, 4.0f, -9.0f});
    Impl::Tensor storage = parameter.getStorage().value();
    storage.copyFromAsync(hostValues, stream);
    stream.synchronize();

    ASSERT_TRUE(parameter.applyGradient(/*batchSize=*/1));
    std::vector<float> constrained = copyGpuFloatingTensorToFloatVector<__nv_fp8_e4m3>(storage, stream);

    const std::vector<float> expected = {0.0f, 0.0f, 0.0f, 0.5f, 4.0f, 0.0f};
    ASSERT_EQ(constrained.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(constrained[i], expected[i]) << "index " << i;
    }
}

TEST(ParameterConstraint, NonNegativeSupportsFp8E5M2) {
    Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
    Impl::TensorDescriptor inputDescriptor(Impl::DataType::FP32, {1});
    Impl::Tensor input(gpu, inputDescriptor);
    Stream stream(0);

    Impl::PhysicalParameter parameter("weights", true, {6}, Impl::DataType::FP8_E5M2);
    parameter.compileStorage(input);
    parameter.setOptimizer(std::make_shared<NoOpOptimizer>());
    parameter.addConstraint(std::make_shared<Impl::NonNegativeParameterConstraint>());
    parameter.compileOptimizer(stream, /*inferenceOnly=*/false);

    Impl::Tensor hostValues = makeCpuFloatingTensor<__nv_fp8_e5m2>(Impl::DataType::FP8_E5M2,
                                                                   {-3.0f, -0.25f, 0.0f, 0.5f, 4.0f, -9.0f});
    Impl::Tensor storage = parameter.getStorage().value();
    storage.copyFromAsync(hostValues, stream);
    stream.synchronize();

    ASSERT_TRUE(parameter.applyGradient(/*batchSize=*/1));
    std::vector<float> constrained = copyGpuFloatingTensorToFloatVector<__nv_fp8_e5m2>(storage, stream);

    const std::vector<float> expected = {0.0f, 0.0f, 0.0f, 0.5f, 4.0f, 0.0f};
    ASSERT_EQ(constrained.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(constrained[i], expected[i]) << "index " << i;
    }
}


TEST(ParameterConstraint, AdditionalScalarBoundConstraintArchitectureJsonRoundTrips) {
    const std::vector<std::shared_ptr<Api::ParameterConstraint>> constraints = {
        std::make_shared<Api::NonPositiveParameterConstraint>(),
        std::make_shared<Api::MinParameterConstraint>(-0.25),
        std::make_shared<Api::MaxParameterConstraint>(0.75),
        std::make_shared<Api::MinMaxParameterConstraint>(-0.5, 0.5),
    };
    const std::vector<std::string> expectedTypes = {"non_positive", "min", "max", "min_max"};

    for (size_t i = 0; i < constraints.size(); ++i) {
        nlohmann::json j = constraints[i]->architectureJson();
        EXPECT_EQ(j.at("version").get<std::string>(), Api::ParameterConstraint::getVersion());
        EXPECT_EQ(j.at("constraint_type").get<std::string>(), expectedTypes[i]);

        if (expectedTypes[i] == "min") {
            EXPECT_DOUBLE_EQ(j.at("min_value").get<double>(), -0.25);
        } else if (expectedTypes[i] == "max") {
            EXPECT_DOUBLE_EQ(j.at("max_value").get<double>(), 0.75);
        } else if (expectedTypes[i] == "min_max") {
            EXPECT_DOUBLE_EQ(j.at("min_value").get<double>(), -0.5);
            EXPECT_DOUBLE_EQ(j.at("max_value").get<double>(), 0.5);
        }

        std::shared_ptr<Api::ParameterConstraint> roundTrip = Api::ParameterConstraint::deserialize(j);
        ASSERT_NE(roundTrip, nullptr);
        EXPECT_EQ(roundTrip->getConstraintType(), expectedTypes[i]);
    }
}

TEST(ParameterConstraint, MinMaxRejectsReversedBounds) {
    EXPECT_THROW(Api::MinMaxParameterConstraint(2.0, -1.0), std::runtime_error);
    EXPECT_THROW(Impl::MinMaxParameterConstraint(2.0, -1.0), std::runtime_error);
}

TEST(ParameterConstraint, AdditionalScalarBoundConstraintsApplyAfterPhysicalParameterGradientUpdate) {
    const std::vector<float> input = {-2.0f, -0.25f, 0.0f, 0.5f, 2.0f};

    expectConstraintProjectsFp32(std::make_shared<Impl::NonPositiveParameterConstraint>(),
                                 input,
                                 std::vector<float>({-2.0f, -0.25f, 0.0f, 0.0f, 0.0f}));
    expectConstraintProjectsFp32(std::make_shared<Impl::MinParameterConstraint>(-0.5),
                                 input,
                                 std::vector<float>({-0.5f, -0.25f, 0.0f, 0.5f, 2.0f}));
    expectConstraintProjectsFp32(std::make_shared<Impl::MaxParameterConstraint>(0.75),
                                 input,
                                 std::vector<float>({-2.0f, -0.25f, 0.0f, 0.5f, 0.75f}));
    expectConstraintProjectsFp32(std::make_shared<Impl::MinMaxParameterConstraint>(-0.5, 0.75),
                                 input,
                                 std::vector<float>({-0.5f, -0.25f, 0.0f, 0.5f, 0.75f}));
}

TEST(ParameterConstraint, AdditionalScalarBoundConstraintsSupportDenseExpressionFusion) {
    EXPECT_TRUE(Impl::NonPositiveParameterConstraint().supportsDenseExpressionFusion());
    EXPECT_TRUE(Impl::MinParameterConstraint(-1.0).supportsDenseExpressionFusion());
    EXPECT_TRUE(Impl::MaxParameterConstraint(1.0).supportsDenseExpressionFusion());
    EXPECT_TRUE(Impl::MinMaxParameterConstraint(-1.0, 1.0).supportsDenseExpressionFusion());
}

namespace {

// The clamp rule, on the host: a non-NaN value below the minimum takes the minimum's stored bits, one above the
// maximum takes the maximum's, and everything else keeps its bits.
double storedValue(Impl::DataType dataType, uint64_t bits) {
    switch (dataType) {
        case Impl::DataType::FP16: {
            half value;
            std::memcpy(&value, &bits, 2);
            return static_cast<float>(value);
        }
        case Impl::DataType::BF16: {
            __nv_bfloat16 value;
            std::memcpy(&value, &bits, 2);
            return static_cast<float>(value);
        }
        case Impl::DataType::FP8_E4M3: {
            __nv_fp8_e4m3 value;
            value.__x = static_cast<__nv_fp8_storage_t>(bits);
            return static_cast<float>(value);
        }
        case Impl::DataType::FP8_E5M2: {
            __nv_fp8_e5m2 value;
            value.__x = static_cast<__nv_fp8_storage_t>(bits);
            return static_cast<float>(value);
        }
        case Impl::DataType::FP32: {
            float value;
            std::memcpy(&value, &bits, 4);
            return value;
        }
        default: {
            double value;
            std::memcpy(&value, &bits, 8);
            return value;
        }
    }
}

// The rule with the bounds' stored bits given (minBits / maxBits: storageBitsOf the bound).
uint64_t clampedBitsWith(Impl::DataType dataType, uint64_t bits, bool hasMin, double minValue, uint64_t minBits, bool hasMax,
                         double maxValue, uint64_t maxBits) {
    const double value = storedValue(dataType, bits);
    if (std::isnan(value)) {
        return bits;
    }
    if (hasMin && value < minValue) {
        return minBits;
    }
    if (hasMax && value > maxValue) {
        return maxBits;
    }
    return bits;
}

uint64_t clampedBits(Impl::DataType dataType, uint64_t bits, bool hasMin, double minValue, bool hasMax, double maxValue) {
    const uint64_t minBits = hasMin && !std::isnan(minValue) ? Impl::Tensor::storageBitsOf(dataType, minValue) : 0;
    const uint64_t maxBits = hasMax && !std::isnan(maxValue) ? Impl::Tensor::storageBitsOf(dataType, maxValue) : 0;
    return clampedBitsWith(dataType, bits, hasMin, minValue, minBits, hasMax, maxValue, maxBits);
}

uint64_t elementAt(const std::vector<uint8_t>& bytes, uint64_t i, uint64_t elementBytes) {
    uint64_t bits = 0;
    std::memcpy(&bits, bytes.data() + i * elementBytes, elementBytes);
    return bits;
}

Impl::Tensor uploadBytes(Impl::DataType dataType, const std::vector<uint8_t>& bytes, Stream& stream) {
    const uint64_t elements = bytes.size() / static_cast<uint64_t>(Impl::TensorDescriptor::getElementSizeInBytes(dataType));
    Impl::TensorDescriptor descriptor(dataType, {elements});
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), descriptor);
    std::memcpy(host.getMemPtr(), bytes.data(), bytes.size());
    Impl::Tensor device(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), descriptor);
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

void uploadInto(Impl::Tensor& device, const std::vector<uint8_t>& bytes, Stream& stream) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), device.getDescriptor());
    std::memcpy(host.getMemPtr(), bytes.data(), bytes.size());
    device.copyFromAsync(host, stream);
    stream.synchronize();
}

std::vector<uint8_t> downloadBytes(const Impl::Tensor& device, Stream& stream) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    const uint8_t* p = static_cast<const uint8_t*>(host.getMemPtr());
    return std::vector<uint8_t>(p, p + host.getArraySizeInBytes());
}

uint64_t nextRandom(uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state >> 11;
}

// Bounds that land on, next to and between stored values of the dtype, and ones beyond its range.
std::vector<double> boundsAround(Impl::DataType dataType, const std::vector<uint64_t>& patterns, uint64_t stride) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> bounds = {0.0,   -0.0,  1e-300, -1e-300, 1e-45,  1e-30,   -1e-30, 3e-8,   -3e-8,    0.3,  -0.3,  1.0,
                                  -1.0,  448.0, 449.0,  -449.0,  480.0,  57344.0, 61440.0, 65504.0, 65520.0, -7e4, 1e30, -1e30,
                                  3.5e38, -3.5e38, 1e300, kInf,   -kInf, std::numeric_limits<double>::quiet_NaN()};
    std::vector<double> values;
    for (const uint64_t bits : patterns) {
        const double value = storedValue(dataType, bits);
        if (std::isfinite(value)) {
            values.push_back(value);
        }
    }
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    for (uint64_t i = 0; i < values.size(); i += stride) {
        bounds.push_back(values[i]);
        bounds.push_back(std::nextafter(values[i], kInf));
        bounds.push_back(std::nextafter(values[i], -kInf));
        if (i + 1 < values.size()) {
            bounds.push_back((values[i] + values[i + 1]) / 2.0);
        }
    }
    return bounds;
}

void expectClampsLikeTheRule(Impl::DataType dataType, const std::vector<uint8_t>& input, const std::vector<double>& bounds, Stream& stream) {
    const uint64_t elementBytes = static_cast<uint64_t>(Impl::TensorDescriptor::getElementSizeInBytes(dataType));
    const uint64_t elements = input.size() / elementBytes;
    Impl::Tensor device = uploadBytes(dataType, input, stream);
    uint64_t failures = 0;
    auto check = [&](const Impl::ParameterConstraint& constraint, bool hasMin, double minValue, bool hasMax, double maxValue) {
        uploadInto(device, input, stream);
        constraint.apply(device, stream);
        const std::vector<uint8_t> got = downloadBytes(device, stream);
        // The bounds converted once, not once per clamped element. Single-threaded: the parallel runner already
        // keeps every core busy, and thousands of short threaded loops oversubscribed it (1760: 0.9 -> 20 s).
        const uint64_t minBits = hasMin && !std::isnan(minValue) ? Impl::Tensor::storageBitsOf(dataType, minValue) : 0;
        const uint64_t maxBits = hasMax && !std::isnan(maxValue) ? Impl::Tensor::storageBitsOf(dataType, maxValue) : 0;
        for (uint64_t i = 0; i < elements; ++i) {
            const uint64_t in = elementAt(input, i, elementBytes);
            const uint64_t want = clampedBitsWith(dataType, in, hasMin, minValue, minBits, hasMax, maxValue, maxBits);
            const uint64_t have = elementAt(got, i, elementBytes);
            if (have != want && failures++ < 10) {
                ADD_FAILURE() << constraint.getConstraintType() << " min " << minValue << " max " << maxValue << " element " << i << " in 0x"
                              << std::hex << in << " got 0x" << have << " want 0x" << want << std::dec;
            }
        }
    };
    for (const double bound : bounds) {
        check(Impl::MinParameterConstraint(bound), true, bound, false, 0.0);
        check(Impl::MaxParameterConstraint(bound), false, 0.0, true, bound);
    }
    uint64_t state = 0x5EED;
    for (int pair = 0; pair < 200; ++pair) {
        double low = bounds[nextRandom(state) % bounds.size()];
        double high = bounds[nextRandom(state) % bounds.size()];
        if (std::isnan(low) || std::isnan(high)) {
            continue;
        }
        if (low > high) {
            std::swap(low, high);
        }
        check(Impl::MinMaxParameterConstraint(low, high), true, low, true, high);
    }
    check(Impl::NonNegativeParameterConstraint(), true, 0.0, false, 0.0);
    check(Impl::NonPositiveParameterConstraint(), false, 0.0, true, 0.0);
    EXPECT_EQ(failures, 0u);
}

std::vector<uint8_t> bytesOfPatterns(const std::vector<uint64_t>& patterns, uint64_t elementBytes, uint64_t copies) {
    std::vector<uint8_t> bytes;
    for (uint64_t copy = 0; copy < copies; ++copy) {
        for (uint64_t i = 0; i < patterns.size(); ++i) {
            const uint64_t bits = patterns[(i + copy) % patterns.size()];
            bytes.insert(bytes.end(), reinterpret_cast<const uint8_t*>(&bits), reinterpret_cast<const uint8_t*>(&bits) + elementBytes);
        }
    }
    return bytes;
}

std::vector<uint64_t> widePatterns(Impl::DataType dataType) {
    const uint64_t elementBytes = static_cast<uint64_t>(Impl::TensorDescriptor::getElementSizeInBytes(dataType));
    std::vector<double> special = {0.0,  -0.0, 1.0, -1.0, std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                                   1e-45, -1e-45, 1e-40, 1.17549435e-38, 3.4028235e38, -3.4028235e38, 1e-310, 0.3, -0.3};
    std::vector<uint64_t> patterns;
    for (const double value : special) {
        patterns.push_back(Impl::Tensor::storageBitsOf(dataType, value));
    }
    patterns.push_back(elementBytes == 4 ? 0x7FC00001ULL : 0x7FF8000000000001ULL);  // NaNs with payloads
    patterns.push_back(elementBytes == 4 ? 0xFFC00000ULL : 0xFFF8000000000000ULL);
    uint64_t state = 0xF1F2;
    for (int i = 0; i < 4000; ++i) {
        const uint64_t bits = nextRandom(state) ^ (nextRandom(state) << 32);
        patterns.push_back(elementBytes == 4 ? (bits & 0xFFFFFFFFULL) : bits);
        const double value = std::ldexp(static_cast<double>(nextRandom(state) % 2000001) - 1e6, static_cast<int>(nextRandom(state) % 60) - 40);
        patterns.push_back(Impl::Tensor::storageBitsOf(dataType, value));
    }
    return patterns;
}

}  // namespace

// Every FP8, FP16 and BF16 bit pattern against bounds on, next to and between stored values, and beyond the range:
// the clamp compares at the element's width, and must agree with the comparison against the double bound everywhere.
TEST(ParameterConstraint, ScalarBoundsMatchTheRuleForEveryNarrowBitPattern) {
    Stream stream(0);
    for (const Impl::DataType dataType :
         {Impl::DataType::FP8_E4M3, Impl::DataType::FP8_E5M2, Impl::DataType::FP16, Impl::DataType::BF16}) {
        SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(dataType));
        const uint64_t elementBytes = static_cast<uint64_t>(Impl::TensorDescriptor::getElementSizeInBytes(dataType));
        std::vector<uint64_t> patterns(elementBytes == 1 ? 256 : 65536);
        for (uint64_t i = 0; i < patterns.size(); ++i) {
            patterns[i] = i;
        }
        // FP8: each byte in several lanes of a word (three rotated copies).
        const std::vector<uint8_t> input = bytesOfPatterns(patterns, elementBytes, elementBytes == 1 ? 3 : 1);
        expectClampsLikeTheRule(dataType, input, boundsAround(dataType, patterns, elementBytes == 1 ? 1 : 211), stream);
    }
}

TEST(ParameterConstraint, ScalarBoundsMatchTheRuleForFp32AndFp64) {
    Stream stream(0);
    for (const Impl::DataType dataType : {Impl::DataType::FP32, Impl::DataType::FP64}) {
        SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(dataType));
        const std::vector<uint64_t> patterns = widePatterns(dataType);
        const std::vector<uint8_t> input = bytesOfPatterns(patterns, static_cast<uint64_t>(Impl::TensorDescriptor::getElementSizeInBytes(dataType)), 1);
        expectClampsLikeTheRule(dataType, input, boundsAround(dataType, patterns, 41), stream);
    }
}

// Spans that start and end inside 16-byte packets (the head and tail elements go one at a time), spans shorter than a
// packet, and a span longer than one block: only the span changes.
TEST(ParameterConstraint, ClampChangesOnlyTheSpanAtAnyAlignment) {
    Stream stream(0);
    for (const Impl::DataType dataType : {Impl::DataType::FP8_E4M3, Impl::DataType::FP8_E5M2, Impl::DataType::FP16, Impl::DataType::BF16,
                                          Impl::DataType::FP32, Impl::DataType::FP64}) {
        SCOPED_TRACE(Impl::TensorDescriptor::getElementTypeName(dataType));
        const uint64_t elementBytes = static_cast<uint64_t>(Impl::TensorDescriptor::getElementSizeInBytes(dataType));
        const uint64_t elements = (1ULL << 20) / elementBytes + 37;
        std::vector<uint8_t> input(elements * elementBytes);
        uint64_t state = 0xA11C;
        for (uint64_t i = 0; i < elements; ++i) {
            const double value = (static_cast<double>(nextRandom(state) % 2001) - 1000.0) / 500.0;
            const uint64_t bits = Impl::Tensor::storageBitsOf(dataType, value);
            std::memcpy(input.data() + i * elementBytes, &bits, elementBytes);
        }
        Impl::Tensor device = uploadBytes(dataType, input, stream);
        const uint64_t packetElements = 16 / elementBytes;
        std::vector<std::pair<uint64_t, uint64_t>> spans;  // (first element, count)
        for (uint64_t first = 0; first <= packetElements; ++first) {
            for (const uint64_t count : {0ULL, 1ULL, 2ULL, 3ULL, 7ULL, 15ULL, 16ULL, 17ULL, 33ULL, 100ULL}) {
                spans.emplace_back(first, count);
            }
        }
        spans.emplace_back(1, elements - 2);
        spans.emplace_back(0, elements);
        uint64_t failures = 0;
        for (const auto& [first, count] : spans) {
            uploadInto(device, input, stream);
            Impl::launchClampParameter(static_cast<uint8_t*>(device.getMemPtr()) + first * elementBytes, dataType, count, true, -0.5, true,
                                       0.75, 0, stream);
            const std::vector<uint8_t> got = downloadBytes(device, stream);
            for (uint64_t i = 0; i < elements; ++i) {
                const uint64_t in = elementAt(input, i, elementBytes);
                const bool inside = i >= first && i < first + count;
                const uint64_t want = inside ? clampedBits(dataType, in, true, -0.5, true, 0.75) : in;
                if (elementAt(got, i, elementBytes) != want && failures++ < 10) {
                    ADD_FAILURE() << "span " << first << "+" << count << " element " << i;
                }
            }
        }
        EXPECT_EQ(failures, 0u);
    }
}
