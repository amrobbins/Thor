#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/Pooling.h"
#include "DeepLearning/Api/Network/Network.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/Expression.h"
#include "test/DeepLearning/Api/Helpers/FeatureLayerTest.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// The Pooling layer: one class that takes its rank (1 to 3 spatial axes) from its input, on Thor's pooling kernels as
// an expression. Built, recorded and loaded at each rank, and trained against the definition: a maximum is of the input
// positions inside a window, an average divides by how many are inside, and of equal maxima the first in row order
// takes the gradient. The kernels' own tests are PoolingKernelsTest.cpp; the expression's, PoolingExpressionTest.cpp.

using namespace std;
namespace Api = Thor;
namespace Impl = ThorImplementation;
using DataType = Impl::DataType;
using json = nlohmann::json;
namespace FeatureLayerTest = Thor::FeatureLayerTest;
using FeatureLayerTest::eighths;
using FeatureLayerTest::toleranceOf;

namespace {

// A pooling of a [spatial..., C] input over `batch` examples.
struct Geometry {
    const char* name;
    Api::Pooling::Type type;
    uint64_t batch;
    vector<uint64_t> input;  // [spatial..., C]
    vector<uint32_t> window, stride, before, after;

    size_t rank() const { return window.size(); }
    uint64_t channels() const { return input.back(); }
    bool average() const { return type == Api::Pooling::Type::AVERAGE; }
    vector<uint64_t> output() const {
        vector<uint64_t> dims = input;
        for (size_t a = 0; a < rank(); ++a)
            dims[a] = 1 + (input[a] + before[a] + after[a] - window[a]) / stride[a];
        return dims;
    }
    static uint64_t count(const vector<uint64_t>& dims) {
        uint64_t n = 1;
        for (const uint64_t d : dims)
            n *= d;
        return n;
    }
    uint64_t inputCount() const { return batch * count(input); }
    uint64_t outputCount() const { return batch * count(output()); }

    // The three axes of the loops below: a rank under 3 has axes of 1 before its own.
    struct Axes {
        int64_t in[3] = {1, 1, 1}, out[3] = {1, 1, 1}, window[3] = {1, 1, 1}, stride[3] = {1, 1, 1}, before[3] = {0, 0, 0};
    };
    Axes axes() const {
        Axes axes;
        const vector<uint64_t> outputDims = output();
        const size_t lead = 3 - rank();
        for (size_t a = 0; a < rank(); ++a) {
            axes.in[lead + a] = static_cast<int64_t>(input[a]);
            axes.out[lead + a] = static_cast<int64_t>(outputDims[a]);
            axes.window[lead + a] = window[a];
            axes.stride[lead + a] = stride[a];
            axes.before[lead + a] = before[a];
        }
        return axes;
    }

    // y of x, and dx of dy, in double precision. Each output's window is walked in row order.
    void reference(const vector<float>& x, const vector<float>& dy, vector<float>& y, vector<float>& dx) const {
        const Axes s = axes();
        const int64_t C = static_cast<int64_t>(channels());
        y.assign(outputCount(), 0.0f);
        vector<double> gradient(inputCount(), 0.0);
        auto inAt = [&](int64_t n, int64_t i0, int64_t i1, int64_t i2, int64_t c) {
            return static_cast<size_t>((((n * s.in[0] + i0) * s.in[1] + i1) * s.in[2] + i2) * C + c);
        };
        size_t o = 0;
        for (int64_t n = 0; n < static_cast<int64_t>(batch); ++n) {
            for (int64_t o0 = 0; o0 < s.out[0]; ++o0) {
                for (int64_t o1 = 0; o1 < s.out[1]; ++o1) {
                    for (int64_t o2 = 0; o2 < s.out[2]; ++o2) {
                        for (int64_t c = 0; c < C; ++c, ++o) {
                            double sum = 0.0, best = 0.0;
                            int64_t inside = 0;
                            size_t bestAt = 0;
                            for (int64_t w0 = 0; w0 < s.window[0]; ++w0) {
                                for (int64_t w1 = 0; w1 < s.window[1]; ++w1) {
                                    for (int64_t w2 = 0; w2 < s.window[2]; ++w2) {
                                        const int64_t i0 = o0 * s.stride[0] - s.before[0] + w0;
                                        const int64_t i1 = o1 * s.stride[1] - s.before[1] + w1;
                                        const int64_t i2 = o2 * s.stride[2] - s.before[2] + w2;
                                        if (i0 < 0 || i0 >= s.in[0] || i1 < 0 || i1 >= s.in[1] || i2 < 0 || i2 >= s.in[2])
                                            continue;
                                        const size_t at = inAt(n, i0, i1, i2, c);
                                        if (inside == 0 || x[at] > best) {
                                            best = x[at];
                                            bestAt = at;
                                        }
                                        sum += x[at];
                                        ++inside;
                                    }
                                }
                            }
                            ASSERT_GT(inside, 0) << name;
                            if (!average()) {
                                y[o] = static_cast<float>(best);
                                gradient[bestAt] += dy[o];
                                continue;
                            }
                            y[o] = static_cast<float>(sum / static_cast<double>(inside));
                            for (int64_t w0 = 0; w0 < s.window[0]; ++w0) {
                                for (int64_t w1 = 0; w1 < s.window[1]; ++w1) {
                                    for (int64_t w2 = 0; w2 < s.window[2]; ++w2) {
                                        const int64_t i0 = o0 * s.stride[0] - s.before[0] + w0;
                                        const int64_t i1 = o1 * s.stride[1] - s.before[1] + w1;
                                        const int64_t i2 = o2 * s.stride[2] - s.before[2] + w2;
                                        if (i0 < 0 || i0 >= s.in[0] || i1 < 0 || i1 >= s.in[1] || i2 < 0 || i2 >= s.in[2])
                                            continue;
                                        gradient[inAt(n, i0, i1, i2, c)] += static_cast<double>(dy[o]) / static_cast<double>(inside);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        dx.assign(gradient.begin(), gradient.end());
    }

    Api::Pooling build(Api::Network& network, Api::Tensor tensor) const {
        return Api::Pooling::Builder().network(network).featureInput(tensor).type(type).window(window).stride(stride).padding(before, after).build();
    }
};

FeatureLayerTest::Case caseOf(const Geometry& g) {
    return {g.name, g.batch, g.input, g.output(), [g](Api::Network& network, Api::Tensor tensor) {
                const Api::Pooling layer = g.build(network, tensor);
                return FeatureLayerTest::Built{layer.getId(), layer.getFeatureOutput().value()};
            }};
}

FeatureLayerTest::Expected expectedOf(const Geometry& g, DataType dataType, uint64_t seed) {
    FeatureLayerTest::Expected expected{.x = eighths(g.inputCount(), seed), .dy = eighths(g.outputCount(), seed + 38), .y = {}, .dx = {}};
    g.reference(expected.x, expected.dy, expected.y, expected.dx);
    // A maximum is one of its inputs: the same bits.
    expected.forwardTolerance = g.average() ? toleranceOf(dataType) : 0.0f;
    expected.backwardTolerance = toleranceOf(dataType);
    return expected;
}

// The layer of `g` placed for training: its forward, then a backward pass's input gradient, against the definition.
void trainsAgainstTheDefinition(const Geometry& g, DataType dataType) { FeatureLayerTest::expectTrains(caseOf(g), dataType, expectedOf(g, dataType, 3)); }

// The same layer placed for inference: its forward is the definition's.
void infersTheDefinition(const Geometry& g, DataType dataType) { FeatureLayerTest::expectInfers(caseOf(g), dataType, expectedOf(g, dataType, 7)); }

const Api::Pooling::Type kMax = Api::Pooling::Type::MAX;
const Api::Pooling::Type kAverage = Api::Pooling::Type::AVERAGE;

// What the public's models pool with, and the cases the layer treats apart, at each rank.
const vector<Geometry>& geometries() {
    static const vector<Geometry> all = {
        // Two spatial axes.
        {"max 3x3 /2 pad 1 (a stem's)", kMax, 2, {9, 8, 16}, {3, 3}, {2, 2}, {1, 1}, {1, 1}},
        {"max 2x2 /2 (windows apart)", kMax, 2, {8, 6, 16}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"max 3x3 /1 pad 1", kMax, 2, {6, 5, 8}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"max 2x3 /3,2 uneven padding", kMax, 2, {7, 9, 5}, {2, 3}, {3, 2}, {1, 0}, {0, 2}},
        {"max 16x17 /1 (272 positions a window)", kMax, 1, {20, 21, 16}, {16, 17}, {1, 1}, {0, 0}, {0, 0}},
        {"max of the whole 4x4 at stride 1", kMax, 2, {4, 4, 16}, {4, 4}, {1, 1}, {0, 0}, {0, 0}},
        {"max 5x3 /1 (one output down)", kMax, 2, {5, 9, 8}, {5, 3}, {1, 1}, {0, 0}, {0, 0}},
        {"avg 3x3 /1 pad 1 (an Inception branch's)", kAverage, 2, {6, 5, 16}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"avg 2x2 /2 (a transition's)", kAverage, 2, {8, 6, 16}, {2, 2}, {2, 2}, {0, 0}, {0, 0}},
        {"avg of the whole 7x7 (a head's)", kAverage, 3, {7, 7, 32}, {7, 7}, {1, 1}, {0, 0}, {0, 0}},
        {"avg of the whole 5x4, padded", kAverage, 2, {5, 4, 8}, {7, 6}, {1, 1}, {1, 1}, {1, 1}},
        {"avg 5x5 /3 pad 2", kAverage, 2, {11, 10, 3}, {5, 5}, {3, 3}, {2, 2}, {2, 2}},
        // One.
        {"max 3 /2 pad 1, rank 1", kMax, 2, {19, 8}, {3}, {2}, {1}, {1}},
        {"max 2 /2, rank 1", kMax, 3, {18, 16}, {2}, {2}, {0}, {0}},
        {"avg 4 /2 pad 1 and 2, rank 1", kAverage, 2, {17, 5}, {4}, {2}, {1}, {2}},
        {"avg of the whole axis, rank 1", kAverage, 2, {13, 16}, {13}, {1}, {0}, {0}},
        // Three.
        {"max 3x3x3 /2 pad 1, rank 3", kMax, 2, {5, 7, 6, 8}, {3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}},
        {"max 1x2x2 /1,2,2 (a video stem's), rank 3", kMax, 1, {4, 6, 8, 16}, {1, 2, 2}, {1, 2, 2}, {0, 0, 0}, {0, 0, 0}},
        {"max 7x7x7 /1 pad 3 (343 positions a window), rank 3", kMax, 1, {4, 5, 5, 8}, {7, 7, 7}, {1, 1, 1}, {3, 3, 3}, {3, 3, 3}},
        {"avg 3x3x3 /1 pad 1, rank 3", kAverage, 2, {4, 5, 5, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}},
        {"avg of the whole 2x7x7, rank 3", kAverage, 2, {2, 7, 7, 16}, {2, 7, 7}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0}},
    };
    return all;
}

}  // namespace

TEST(UtilityApiLayers, PoolingNoPaddingBuilds) {
    Api::Network network("testNetwork");
    const vector<uint64_t> dimensions = {37, 53, 11};
    Api::Tensor featureInput(DataType::FP16, dimensions);
    Api::Pooling pooling = Api::Pooling::Builder()
                               .network(network)
                               .featureInput(featureInput)
                               .type(Api::Pooling::Type::AVERAGE)
                               .window({5, 4})
                               .stride({3, 2})
                               .noPadding()
                               .build();
    ASSERT_TRUE(pooling.isInitialized());

    std::optional<Api::Tensor> actualInput = pooling.getFeatureInput();
    ASSERT_TRUE(actualInput.has_value());
    ASSERT_EQ(actualInput.value().getDataType(), DataType::FP16);
    ASSERT_EQ(actualInput.value().getDimensions(), dimensions);

    // (37 - 5) / 3 + 1 = 11, (53 - 4) / 2 + 1 = 25.
    const vector<uint64_t> outputDimensions = {11, 25, 11};
    EXPECT_EQ(Api::Pooling::computeOutputDimension(37, 3, 5, 0, 0), 11u);
    EXPECT_EQ(Api::Pooling::computeOutputDimension(53, 2, 4, 0, 0), 25u);
    std::optional<Api::Tensor> actualOutput = pooling.getFeatureOutput();
    ASSERT_TRUE(actualOutput.has_value());
    ASSERT_EQ(actualOutput.value().getDataType(), DataType::FP16);
    ASSERT_EQ(actualOutput.value().getDimensions(), outputDimensions);
    ASSERT_EQ(pooling.getOutputDimensions(), outputDimensions);

    ASSERT_EQ(pooling.getPoolingType(), Api::Pooling::Type::AVERAGE);
    ASSERT_EQ(pooling.getSpatialRank(), 2u);
    ASSERT_EQ(pooling.getWindow(), (vector<uint32_t>{5, 4}));
    ASSERT_EQ(pooling.getStride(), (vector<uint32_t>{3, 2}));
    ASSERT_EQ(pooling.getPaddingBefore(), (vector<uint32_t>{0, 0}));
    ASSERT_EQ(pooling.getPaddingAfter(), (vector<uint32_t>{0, 0}));

    shared_ptr<Api::Layer> cloneLayer = pooling.clone();
    Api::Pooling* clone = dynamic_cast<Api::Pooling*>(cloneLayer.get());
    ASSERT_NE(clone, nullptr);
    ASSERT_TRUE(clone->isInitialized());
    ASSERT_EQ(clone->getFeatureInput().value().getDimensions(), dimensions);
    ASSERT_EQ(clone->getFeatureOutput().value().getDimensions(), outputDimensions);
    ASSERT_EQ(clone->getWindow(), pooling.getWindow());
    ASSERT_EQ(clone->getStride(), pooling.getStride());
    ASSERT_EQ(clone->getPaddingBefore(), pooling.getPaddingBefore());
    ASSERT_EQ(clone->getPaddingAfter(), pooling.getPaddingAfter());
    ASSERT_EQ(clone->getPoolingType(), pooling.getPoolingType());

    ASSERT_EQ(pooling.getId(), clone->getId());
    ASSERT_GT(pooling.getId(), 1u);
    ASSERT_TRUE(pooling == *clone);
    ASSERT_FALSE(pooling != *clone);
    ASSERT_FALSE(pooling > *clone);
    ASSERT_FALSE(pooling < *clone);
}

TEST(UtilityApiLayers, PoolingDefaultPaddingBuilds) {
    // Neither a stride nor a padding given: strides of 1, no padding.
    Api::Network network("testNetwork");
    Api::Tensor featureInput(DataType::FP32, {12, 10, 3});
    Api::Pooling pooling =
        Api::Pooling::Builder().network(network).featureInput(featureInput).type(Api::Pooling::Type::MAX).window({3, 2}).build();
    ASSERT_EQ(pooling.getStride(), (vector<uint32_t>{1, 1}));
    ASSERT_EQ(pooling.getPaddingBefore(), (vector<uint32_t>{0, 0}));
    ASSERT_EQ(pooling.getPaddingAfter(), (vector<uint32_t>{0, 0}));
    ASSERT_EQ(pooling.getOutputDimensions(), (vector<uint64_t>{10, 9, 3}));
    ASSERT_EQ(pooling.getFeatureOutput().value().getDataType(), DataType::FP32);
}

TEST(UtilityApiLayers, PoolingSpecifiedPaddingBuilds) {
    Api::Network network("testNetwork");
    Api::Tensor featureInput(DataType::BF16, {12, 10, 3});
    Api::Pooling pooling = Api::Pooling::Builder()
                               .network(network)
                               .featureInput(featureInput)
                               .type(Api::Pooling::Type::MAX)
                               .window({5, 3})
                               .stride({2, 3})
                               .padding({2, 1})
                               .build();
    ASSERT_EQ(pooling.getPaddingBefore(), (vector<uint32_t>{2, 1}));
    ASSERT_EQ(pooling.getPaddingAfter(), (vector<uint32_t>{2, 1}));
    // (12 + 4 - 5) / 2 + 1 = 6, (10 + 2 - 3) / 3 + 1 = 4.
    ASSERT_EQ(pooling.getOutputDimensions(), (vector<uint64_t>{6, 4, 3}));
    EXPECT_EQ(Api::Pooling::computeOutputDimension(12, 2, 5, 2, 2), 6u);
    EXPECT_EQ(Api::Pooling::computeOutputDimension(12, 2, 5, 2, 1), 6u);
    EXPECT_EQ(Api::Pooling::computeOutputDimension(12, 2, 5, 2, 3), 7u);
}

TEST(UtilityApiLayers, PoolingTakesItsRankFromItsInput) {
    Api::Network network("testNetwork");
    // One spatial axis: [W, C].
    Api::Pooling sequence = Api::Pooling::Builder()
                                .network(network)
                                .featureInput(Api::Tensor(DataType::FP32, {19, 8}))
                                .type(Api::Pooling::Type::MAX)
                                .window({3})
                                .stride({2})
                                .padding({1})
                                .build();
    EXPECT_EQ(sequence.getSpatialRank(), 1u);
    EXPECT_EQ(sequence.getOutputDimensions(), (vector<uint64_t>{10, 8}));
    EXPECT_EQ(sequence.getPaddingBefore(), (vector<uint32_t>{1}));
    EXPECT_EQ(sequence.getPaddingAfter(), (vector<uint32_t>{1}));

    // Two: [H, W, C], a padding of its own on each side.
    Api::Pooling image = Api::Pooling::Builder()
                             .network(network)
                             .featureInput(Api::Tensor(DataType::FP16, {9, 8, 16}))
                             .type(Api::Pooling::Type::MAX)
                             .window({3, 2})
                             .stride({2, 1})
                             .padding({1, 0}, {0, 1})
                             .build();
    EXPECT_EQ(image.getSpatialRank(), 2u);
    EXPECT_EQ(image.getWindow(), (vector<uint32_t>{3, 2}));
    EXPECT_EQ(image.getStride(), (vector<uint32_t>{2, 1}));
    EXPECT_EQ(image.getPaddingBefore(), (vector<uint32_t>{1, 0}));
    EXPECT_EQ(image.getPaddingAfter(), (vector<uint32_t>{0, 1}));
    EXPECT_EQ(image.getOutputDimensions(), (vector<uint64_t>{4, 8, 16}));

    // Three: [D, H, W, C].
    Api::Pooling volume = Api::Pooling::Builder()
                              .network(network)
                              .featureInput(Api::Tensor(DataType::BF16, {8, 14, 14, 32}))
                              .type(Api::Pooling::Type::AVERAGE)
                              .window({2, 3, 3})
                              .stride({2, 2, 2})
                              .padding({0, 1, 1})
                              .build();
    EXPECT_EQ(volume.getSpatialRank(), 3u);
    EXPECT_EQ(volume.getWindow(), (vector<uint32_t>{2, 3, 3}));
    EXPECT_EQ(volume.getOutputDimensions(), (vector<uint64_t>{4, 7, 7, 32}));
}

TEST(UtilityApiLayers, PoolingSamePaddingGivesTheCeilingOfInputOverStride) {
    // The paddings' sum split in two, the odd one after.
    uint32_t before = 99, after = 99;
    Api::Pooling::computeSamePadding(10, 1, 3, before, after);
    EXPECT_EQ(before, 1u);
    EXPECT_EQ(after, 1u);
    Api::Pooling::computeSamePadding(10, 1, 4, before, after);
    EXPECT_EQ(before, 1u);
    EXPECT_EQ(after, 2u);
    Api::Pooling::computeSamePadding(10, 2, 3, before, after);  // 5 outputs: the last window starts at 8.
    EXPECT_EQ(before, 0u);
    EXPECT_EQ(after, 1u);
    Api::Pooling::computeSamePadding(112, 2, 3, before, after);  // 56 outputs.
    EXPECT_EQ(before, 0u);
    EXPECT_EQ(after, 1u);
    Api::Pooling::computeSamePadding(9, 2, 2, before, after);  // 5 outputs: 8 + 2 - 9.
    EXPECT_EQ(before, 0u);
    EXPECT_EQ(after, 1u);
    Api::Pooling::computeSamePadding(8, 4, 2, before, after);  // The windows already cover it.
    EXPECT_EQ(before, 0u);
    EXPECT_EQ(after, 0u);
    for (uint32_t input = 1; input <= 40; ++input) {
        for (uint32_t stride = 1; stride <= 5; ++stride) {
            for (uint32_t window = stride; window <= 7; ++window) {
                Api::Pooling::computeSamePadding(input, stride, window, before, after);
                EXPECT_EQ(Api::Pooling::computeOutputDimension(input, stride, window, before, after), (input + stride - 1) / stride)
                    << input << " /" << stride << " window " << window;
                EXPECT_LE(before, after);
                EXPECT_LE(after - before, 1u);
            }
        }
    }

    Api::Network network("testNetwork");
    Api::Pooling every = Api::Pooling::Builder()
                             .network(network)
                             .featureInput(Api::Tensor(DataType::FP32, {7, 10, 9, 4}))
                             .type(Api::Pooling::Type::MAX)
                             .window({3, 3, 2})
                             .stride({2, 1, 2})
                             .samePadding()
                             .build();
    EXPECT_EQ(every.getOutputDimensions(), (vector<uint64_t>{4, 10, 5, 4}));
    EXPECT_EQ(every.getPaddingBefore(), (vector<uint32_t>{1, 1, 0}));
    EXPECT_EQ(every.getPaddingAfter(), (vector<uint32_t>{1, 1, 1}));
    // An even window at stride 1: the odd position after.
    Api::Pooling even = Api::Pooling::Builder()
                            .network(network)
                            .featureInput(Api::Tensor(DataType::FP32, {10, 9, 4}))
                            .type(Api::Pooling::Type::AVERAGE)
                            .window({4, 3})
                            .samePadding()
                            .build();
    EXPECT_EQ(even.getOutputDimensions(), (vector<uint64_t>{10, 9, 4}));
    EXPECT_EQ(even.getPaddingBefore(), (vector<uint32_t>{1, 1}));
    EXPECT_EQ(even.getPaddingAfter(), (vector<uint32_t>{2, 1}));
}

TEST(UtilityApiLayers, PoolingRefusesWhatIsNotAPooling) {
    Api::Network network("testNetwork");
    const Api::Tensor image(DataType::FP32, {8, 8, 4});
    auto builder = [&]() { return Api::Pooling::Builder().network(network).featureInput(image).type(Api::Pooling::Type::MAX); };
    // A window for each spatial axis of the input, and no more.
    EXPECT_ANY_THROW(builder().window({2}).build());
    EXPECT_ANY_THROW(builder().window({2, 2, 2}).build());
    EXPECT_ANY_THROW(builder().window({2, 2}).stride({2}).build());
    EXPECT_ANY_THROW(builder().window({2, 2}).padding({1}).build());
    EXPECT_ANY_THROW(builder().window({2, 2}).padding({1, 1}, {1}).build());
    EXPECT_ANY_THROW(builder().build());
    // No window or stride of 0, no window past the padded input, no window of padding alone.
    EXPECT_ANY_THROW(builder().window({0, 2}).build());
    EXPECT_ANY_THROW(builder().window({2, 2}).stride({1, 0}).build());
    EXPECT_ANY_THROW(builder().window({9, 2}).build());
    EXPECT_NO_THROW(builder().window({9, 2}).padding({1, 0}).build());
    EXPECT_ANY_THROW(builder().window({2, 2}).padding({2, 0}).build());
    EXPECT_ANY_THROW(builder().window({2, 2}).stride({4, 4}).padding({0, 0}, {6, 0}).build());
    // The window, the stride and the padding are each given once.
    EXPECT_ANY_THROW(builder().window({2, 2}).window({2, 2}));
    EXPECT_ANY_THROW(builder().stride({2, 2}).stride({2, 2}));
    EXPECT_ANY_THROW(builder().padding({1, 1}).padding({1, 1}, {0, 0}));
    EXPECT_ANY_THROW(builder().padding({1, 1}).samePadding());
    EXPECT_ANY_THROW(builder().samePadding().noPadding());
    EXPECT_ANY_THROW(builder().noPadding().padding({1, 1}));
    // A window of one spatial axis is not of a [H, W, C] input's two; a batch of scalars or five axes are no pooling's
    // input.
    EXPECT_ANY_THROW(Api::Pooling::Builder()
                         .network(network)
                         .featureInput(Api::Tensor(DataType::FP32, {8, 4}))
                         .type(Api::Pooling::Type::MAX)
                         .window({2, 2})
                         .build());
    for (const vector<uint64_t>& dims : vector<vector<uint64_t>>{{8}, {4, 4, 4, 4, 4}}) {
        const vector<uint32_t> window(dims.size() - 1, 1);
        EXPECT_ANY_THROW(Api::Pooling::Builder()
                             .network(network)
                             .featureInput(Api::Tensor(DataType::FP32, dims))
                             .type(Api::Pooling::Type::MAX)
                             .window(window)
                             .build());
    }
    // Values are pooled, not counts.
    EXPECT_ANY_THROW(Api::Pooling::Builder()
                         .network(network)
                         .featureInput(Api::Tensor(DataType::INT32, {8, 8, 4}))
                         .type(Api::Pooling::Type::MAX)
                         .window({2, 2})
                         .build());
}

TEST(UtilityApiLayers, PoolingIsAPoolingOfItsWindowsWithAStrideOfTheWindowOnAnAxisOfOneOutput) {
    for (const Geometry& g : geometries()) {
        SCOPED_TRACE(g.name);
        Api::Network network("testNetwork");
        const Api::Pooling layer = g.build(network, Api::Tensor(DataType::BF16, g.input));
        const vector<uint64_t> outputDims = g.output();
        ASSERT_EQ(layer.getFeatureOutput().value().getDimensions(), outputDims);
        const Impl::PhysicalOutputs outputs = Impl::Expression::outputs({{"feature_output", layer.outputExpression()}}).physicalOutputs();

        // The expression's dims of the placed input are the layer's, behind the batch.
        vector<uint64_t> placedInput = {g.batch}, placedOutput = {g.batch};
        placedInput.insert(placedInput.end(), g.input.begin(), g.input.end());
        placedOutput.insert(placedOutput.end(), outputDims.begin(), outputDims.end());
        const vector<vector<uint64_t>> inferred = Impl::inferOutputDims(outputs, {{"feature_input", placedInput}});
        ASSERT_EQ(inferred.size(), 1u);
        EXPECT_EQ(inferred[0], placedOutput);

        bool overlap = false;
        for (size_t a = 0; a < g.rank(); ++a)
            overlap = overlap || (g.stride[a] < g.window[a] && outputDims[a] > 1);
        uint32_t pools = 0;
        for (const Impl::ExprNode& node : outputs.expr->nodes) {
            if (node.op != Impl::ExprOp::POOL)
                continue;
            ++pools;
            EXPECT_EQ(node.pool_average, g.average());
            EXPECT_EQ(node.pool_window, vector<uint64_t>(g.window.begin(), g.window.end()));
            EXPECT_EQ(node.pool_padding_before, vector<uint64_t>(g.before.begin(), g.before.end()));
            EXPECT_EQ(node.pool_padding_after, vector<uint64_t>(g.after.begin(), g.after.end()));
            // An axis of one output has its window's stride: only windows that step onto each other overlap.
            for (size_t a = 0; a < g.rank(); ++a)
                EXPECT_EQ(node.pool_stride[a], outputDims[a] == 1 ? std::max<uint64_t>(g.stride[a], g.window[a]) : g.stride[a]) << "axis " << a;
            EXPECT_EQ(Impl::poolKeepsPlaces(node), !g.average() && overlap);
        }
        EXPECT_EQ(pools, 1u);
    }
}

TEST(UtilityApiLayers, PoolingRecordsAWindowAStrideAndAPaddingForEachAxis) {
    Api::Network network("testNetwork");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({5, 7, 6, 8}).dataType(DataType::BF16).build();
    Api::Pooling pooling = Api::Pooling::Builder()
                               .network(network)
                               .featureInput(input.getFeatureOutput().value())
                               .type(Api::Pooling::Type::MAX)
                               .window({3, 3, 2})
                               .stride({2, 2, 1})
                               .padding({1, 1, 0}, {1, 0, 1})
                               .build();
    const json j = pooling.architectureJson();
    EXPECT_EQ(j.at("factory"), Api::Layer::Factory::Layer.value());
    EXPECT_EQ(j.at("version"), "1.0.0");
    EXPECT_EQ(j.at("layer_type"), "pooling");
    EXPECT_EQ(j.at("type"), "max");
    EXPECT_EQ(j.at("window").get<vector<uint32_t>>(), (vector<uint32_t>{3, 3, 2}));
    EXPECT_EQ(j.at("stride").get<vector<uint32_t>>(), (vector<uint32_t>{2, 2, 1}));
    EXPECT_EQ(j.at("padding").get<vector<vector<uint32_t>>>(), (vector<vector<uint32_t>>{{1, 1}, {1, 0}, {0, 1}}));
    EXPECT_EQ(j.at("feature_input").at("dimensions").get<vector<uint64_t>>(), (vector<uint64_t>{5, 7, 6, 8}));
    EXPECT_EQ(j.at("feature_input").at("data_type").get<string>(), "bf16");
    // (5 + 2 - 3) / 2 + 1 = 3, (7 + 1 - 3) / 2 + 1 = 3, 6 + 1 - 2 + 1 = 6.
    EXPECT_EQ(j.at("feature_output").at("dimensions").get<vector<uint64_t>>(), (vector<uint64_t>{3, 3, 6, 8}));
    EXPECT_EQ(j.at("feature_output").at("data_type").get<string>(), "bf16");
    // An axis's fields are the lists' entries: there are none by an axis's name.
    for (const char* key : {"window_height", "window_width", "vertical_stride", "horizontal_stride", "vertical_padding", "horizontal_padding"})
        EXPECT_FALSE(j.contains(key)) << key;
}

TEST(UtilityApiLayers, PoolingSerializeDeserialize) {
    // Each rank saved, loaded and run: the loaded layer's record is the saved one's and its forward the definition's.
    const vector<Geometry> saved = {
        {"max 3 /2 pad 1 and 0, rank 1", kMax, 3, {19, 8}, {3}, {2}, {1}, {0}},
        {"max 5x4 /2,3 pad 2,1 and 1,3", kMax, 2, {11, 10, 16}, {5, 4}, {2, 3}, {2, 1}, {1, 3}},
        {"avg 3x3 /1 pad 1", kAverage, 2, {6, 5, 16}, {3, 3}, {1, 1}, {1, 1}, {1, 1}},
        {"avg of the whole 7x7", kAverage, 2, {7, 7, 16}, {7, 7}, {1, 1}, {0, 0}, {0, 0}},
        {"max 2x3x3 /2 pad 0,1,1, rank 3", kMax, 2, {4, 7, 6, 8}, {2, 3, 3}, {2, 2, 2}, {0, 1, 1}, {0, 1, 1}},
    };
    for (const Geometry& g : saved) {
        const DataType dataType = g.rank() == 2 ? DataType::FP16 : DataType::FP32;
        FeatureLayerTest::expectLoads<Api::Pooling>(caseOf(g), dataType, expectedOf(g, dataType, 6), [&](const Api::Pooling& loaded, const json& record) {
            const json j = loaded.architectureJson();
            for (const char* key : {"layer_type", "version", "type", "window", "stride", "padding"})
                EXPECT_EQ(j.at(key), record.at(key)) << key;
            EXPECT_EQ(loaded.getPoolingType(), g.type);
            EXPECT_EQ(loaded.getWindow(), g.window);
            EXPECT_EQ(loaded.getStride(), g.stride);
            EXPECT_EQ(loaded.getPaddingBefore(), g.before);
            EXPECT_EQ(loaded.getPaddingAfter(), g.after);
        });
    }
}

TEST(UtilityApiLayers, PoolingRefusesARecordWhoseOutputIsNotItsPoolings) {
    Api::Network network("testNetwork");
    Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions({8, 6, 16}).dataType(DataType::FP32).build();
    const Api::Pooling pooling = Api::Pooling::Builder()
                                     .network(network)
                                     .featureInput(input.getFeatureOutput().value())
                                     .type(Api::Pooling::Type::MAX)
                                     .window({2, 2})
                                     .stride({2, 2})
                                     .build();
    const json record = pooling.architectureJson();
    // The record as written loads beside its input.
    EXPECT_NO_THROW(Api::Pooling::deserialize(record, &network));
    json wider = record;
    wider["window"] = {3, 2};  // 3 outputs down, not the recorded 4.
    EXPECT_ANY_THROW(Api::Pooling::deserialize(wider, &network));
    json unpaired = record;
    unpaired["padding"] = {0, 0};
    EXPECT_ANY_THROW(Api::Pooling::deserialize(unpaired, &network));
    json shorter = record;
    shorter["stride"] = {2};
    EXPECT_ANY_THROW(Api::Pooling::deserialize(shorter, &network));
    json other = record;
    other["layer_type"] = "pooling_2d";
    EXPECT_ANY_THROW(Api::Pooling::deserialize(other, &network));
}

TEST(UtilityApiLayers, PoolingTrainsAgainstTheDefinitionAtEveryRank) {
    for (const Geometry& g : geometries()) {
        trainsAgainstTheDefinition(g, DataType::FP32);
        trainsAgainstTheDefinition(g, DataType::BF16);
    }
    // FP16 where a thread has a packet of channels and where it has an element.
    for (const size_t i : {size_t{0}, size_t{3}, size_t{7}, size_t{9}, size_t{14}, size_t{16}})
        trainsAgainstTheDefinition(geometries().at(i), DataType::FP16);
}

TEST(UtilityApiLayers, PoolingInfersTheDefinitionAtEveryRank) {
    for (const Geometry& g : geometries())
        infersTheDefinition(g, g.rank() == 2 ? DataType::BF16 : DataType::FP32);
}

TEST(UtilityApiLayers, PoolingsFirstInstanceMemoryIsItsOutputAndAnOverlappingMaximumsPlaces) {
    Api::Network network("testNetwork");
    auto bytesOf = [&](Api::Pooling::Type type, vector<uint32_t> window, vector<uint32_t> stride) {
        const Api::Pooling pooling = Api::Pooling::Builder()
                                         .network(network)
                                         .featureInput(Api::Tensor(DataType::FP16, {32, 32, 16}))
                                         .type(type)
                                         .window(window)
                                         .stride(stride)
                                         .build();
        const shared_ptr<Api::Layer> layer = pooling.clone();
        return layer->getFirstInstanceMemRequirementInBytes(4, Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0));
    };
    // 16 x 16 x 16 FP16 outputs an example.
    const uint64_t output = 4ull * 16 * 16 * 16 * 2;
    EXPECT_EQ(bytesOf(Api::Pooling::Type::MAX, {2, 2}, {2, 2}), output);
    EXPECT_EQ(bytesOf(Api::Pooling::Type::AVERAGE, {3, 3}, {2, 2}), 4ull * 15 * 15 * 16 * 2);
    // An overlapping maximum keeps a place an output: a byte, or four where a window has more than 255 positions.
    EXPECT_EQ(bytesOf(Api::Pooling::Type::MAX, {3, 3}, {2, 2}), 4ull * 15 * 15 * 16 * (2 + 1));
    EXPECT_EQ(bytesOf(Api::Pooling::Type::MAX, {16, 16}, {1, 1}), 4ull * 17 * 17 * 16 * (2 + 4));
    EXPECT_EQ(bytesOf(Api::Pooling::Type::MAX, {15, 17}, {1, 1}), 4ull * 18 * 16 * 16 * (2 + 1));
    // A maximum of the whole of every axis has one window: none overlap.
    EXPECT_EQ(bytesOf(Api::Pooling::Type::MAX, {32, 32}, {1, 1}), 4ull * 16 * 2);
}
