#include "Utilities/Expression/RaggedMixConv1dDirect.h"

#include "Utilities/Expression/DirectConvNdSource.h"

#include "gtest/gtest.h"

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;
using DirectConv1d::Epilogue;

// What a ragged mixing stage runs on (RaggedMixConv1dDirect.h), without a device: the setting and what the N-d
// family's ragged kernels take. The engines on a device, against the reference, are
// DirectConv1dExpression's mixing tests.

namespace {

RaggedMixConv1dSpec mixing(uint64_t groups, uint64_t cg, uint64_t m, uint32_t taps, uint32_t dilation = 1, DataType dtype = DataType::BF16) {
    RaggedMixConv1dSpec spec;
    spec.dtype = spec.output_dtype = dtype;
    spec.capacity = 1024;
    spec.input_channels = groups * cg;
    spec.output_channels = groups * m;
    spec.groups = static_cast<uint32_t>(groups);
    spec.kernel_width = taps;
    spec.dilation = dilation;
    spec.pre_padding = dilation * (taps - 1) / 2;
    spec.epilogue = Epilogue::biasRelu(dtype);
    return spec;
}

// An epilogue whose result does not give its derivative, as an activation's expression writes one: (z + b) * s(z + b),
// Swish. Nothing in the kernels knows it by name.
Epilogue biasSwish(DataType dtype) {
    Epilogue epilogue{{dtype},
                      {"const float sz{j} = {acc} + {e0};", "const float ss{j} = 1.0f / (1.0f + expf(-sz{j}));"},
                      "(sz{j} * ss{j})",
                      "(ss{j} * (1.0f + sz{j} * (1.0f - ss{j})))",
                      0};
    epilogue.derivative_statements = epilogue.statements;
    return epilogue;
}

RaggedMixConv1dBackward::Gradients atThePreactivation(bool input = true, bool filter = true, bool bias = true) {
    RaggedMixConv1dBackward::Gradients gradients;
    gradients.input = input;
    gradients.filter = filter;
    gradients.bias = bias;
    gradients.derivative_from = DirectConv1d::DerivativeFrom::PREACTIVATION;
    return gradients;
}

const RaggedMixConv1dBackward::Gradients kEveryGradient{};

bool forwardOnKernels(const RaggedMixConv1dSpec& spec, bool keep_preactivation = false) {
    return raggedMixConv1dForwardOnDirectKernels(spec, keep_preactivation);
}
// filter_held: a stage holds the filter where it holds dX; without it the backward is dW's alone.
bool backwardOnKernels(const RaggedMixConv1dSpec& spec,
                       const RaggedMixConv1dBackward::Gradients& gradients = kEveryGradient,
                       bool filter_held = true) {
    return raggedMixConv1dBackwardOnDirectKernels(spec, gradients, filter_held);
}
bool readsTheStoredValue(const RaggedMixConv1dSpec& spec,
                         const RaggedMixConv1dBackward::Gradients& gradients = kEveryGradient,
                         bool filter_held = true) {
    return raggedMixConv1dBackwardReadsTheStoredValue(spec, gradients, filter_held);
}

}  // namespace

TEST(RaggedMixConv1dDirect, TheSettingIsRuleOrGemm) {
    EXPECT_EQ(parseRaggedMixKernels(nullptr), RaggedMixKernels::RULE);
    EXPECT_EQ(parseRaggedMixKernels(""), RaggedMixKernels::RULE);
    EXPECT_EQ(parseRaggedMixKernels("rule"), RaggedMixKernels::RULE);
    EXPECT_EQ(parseRaggedMixKernels("gemm"), RaggedMixKernels::GEMM);
    EXPECT_THROW((void)parseRaggedMixKernels("direct"), std::invalid_argument);
    EXPECT_THROW((void)parseRaggedMixKernels("kernels"), std::invalid_argument);
    {
        const ScopedRaggedMixKernelsForTests scoped(RaggedMixKernels::GEMM);
        EXPECT_EQ(raggedMixKernels(), RaggedMixKernels::GEMM);
        {
            const ScopedRaggedMixKernelsForTests inner(RaggedMixKernels::RULE);
            EXPECT_EQ(raggedMixKernels(), RaggedMixKernels::RULE);
        }
    }
}

// The kernels' spec of a mixing convolution: a sequence of groups on packed rows, the filter as the GEMM reads it.
TEST(RaggedMixConv1dDirect, AMixingConvolutionIsASequenceOfGroupsOnRaggedRows) {
    RaggedMixConv1dSpec spec = mixing(32, 16, 8, 7, 2);
    spec.pre_padding = 12;  // causal
    spec.offsets_dtype = DataType::UINT64;
    const DirectConvNd::ForwardSpec forward = raggedMixConv1dDirectSpec(spec);
    EXPECT_EQ(forward.channels, 256U);
    EXPECT_EQ(forward.channels_per_group, 16U);
    EXPECT_EQ(forward.outputs_per_group, 8U);
    EXPECT_EQ(DirectConvNd::inputChannels(forward), 512U);
    EXPECT_EQ(forward.kernel, (std::vector<uint32_t>{7, 1}));
    EXPECT_EQ(forward.stride, (std::vector<uint32_t>{1, 1}));
    EXPECT_EQ(forward.dilation, (std::vector<uint32_t>{2, 1}));
    EXPECT_EQ(forward.pre_padding, (std::vector<uint32_t>{12, 0}));
    EXPECT_TRUE(forward.filter_transposed);
    ASSERT_TRUE(forward.ragged.has_value());
    EXPECT_EQ(forward.ragged->offsets_dtype, DataType::UINT64);
    EXPECT_EQ(DirectConvNd::filterElements(forward), 512U * 7U * 8U);  // [C_in, R * m]
    EXPECT_NO_THROW(DirectConvNd::validate(forward));
    EXPECT_EQ(DirectConvNd::loadAhead(forward), 2U);

    RaggedMixConv1dSpec bad = mixing(3, 4, 4, 3);
    bad.input_channels = 13;
    EXPECT_THROW((void)raggedMixConv1dDirectSpec(bad), std::invalid_argument);
    bad = mixing(2, 4, 4, 3);
    bad.kernel_width = 0;
    EXPECT_THROW((void)raggedMixConv1dDirectSpec(bad), std::invalid_argument);
}

// The rule gives the kernels every convolution they take, whatever its filter's width; the setting gives them none.
TEST(RaggedMixConv1dDirect, TheRuleTakesTheKernelsWhereverTheyTakeTheConvolution) {
    const ScopedRaggedMixKernelsForTests by_the_rule(RaggedMixKernels::RULE);
    // The measured cases (512 channels at 4 and 16 a group, 8 a group at 3 taps; 3, 7, 15 and 31 taps; dilation 8),
    // BF16 and FP32.
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const RaggedMixConv1dSpec& spec :
             {mixing(128, 4, 4, 3, 1, dtype), mixing(64, 8, 8, 3, 1, dtype), mixing(32, 16, 16, 3, 1, dtype), mixing(128, 4, 4, 7, 1, dtype),
              mixing(32, 16, 16, 7, 1, dtype), mixing(128, 4, 4, 3, 8, dtype), mixing(128, 4, 4, 15, 1, dtype), mixing(32, 16, 16, 15, 1, dtype),
              mixing(128, 4, 4, 31, 1, dtype), mixing(32, 16, 16, 31, 1, dtype)}) {
            EXPECT_TRUE(forwardOnKernels(spec));
            EXPECT_TRUE(backwardOnKernels(spec));
        }
    }
    // Other counts a group, one input channel a group, one group.
    for (const RaggedMixConv1dSpec& spec :
         {mixing(2, 6, 8, 4), mixing(4, 3, 5, 3, 2), mixing(4, 2, 2, 3), mixing(1, 4, 6, 3), mixing(1, 6, 10, 3, 2, DataType::FP32),
          mixing(8, 1, 4, 5), mixing(3, 8, 8, 9), mixing(4, 2, 4, 15), mixing(2, 12, 16, 5, 2), mixing(2, 16, 16, 3, 8), mixing(8, 2, 16, 9),
          mixing(8, 16, 2, 9)}) {
        EXPECT_TRUE(forwardOnKernels(spec));
        EXPECT_TRUE(backwardOnKernels(spec));
    }
    // Filters of many kernels a direction: the wide mixing test's (70, 96 at dilation 2 and 129 taps).
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (RaggedMixConv1dSpec spec : {mixing(1, 5, 4, 70, 1, dtype), mixing(2, 3, 4, 70, 1, dtype), mixing(1, 5, 4, 96, 2, dtype),
                                         mixing(2, 3, 4, 96, 2, dtype), mixing(1, 5, 4, 129, 1, dtype), mixing(2, 3, 4, 129, 1, dtype)}) {
            if (spec.kernel_width == 70) spec.pre_padding = 69;  // causal
            if (spec.kernel_width == 96) spec.pre_padding = 95;
            EXPECT_TRUE(forwardOnKernels(spec)) << spec.kernel_width;
            EXPECT_TRUE(backwardOnKernels(spec)) << spec.kernel_width;
            EXPECT_GT(DirectConvNd::forwardParts(raggedMixConv1dDirectSpec(spec)).size(), 1U);
        }
    }
    // More taps than the kernels' filters have: the GEMMs'.
    EXPECT_FALSE(forwardOnKernels(mixing(4, 2, 2, DirectConvNd::kMaxTaps + 1)));
    EXPECT_FALSE(backwardOnKernels(mixing(4, 2, 2, DirectConvNd::kMaxTaps + 1)));
    // Not the kernels': more than 16 channels a group either way, no gradient.
    {
        EXPECT_FALSE(forwardOnKernels(mixing(4, 17, 4, 3)));
        EXPECT_FALSE(backwardOnKernels(mixing(4, 17, 4, 3)));
        EXPECT_FALSE(backwardOnKernels(mixing(4, 4, 17, 3)));
        EXPECT_FALSE(forwardOnKernels(mixing(1, 48, 40, 3)));
        EXPECT_FALSE(forwardOnKernels(mixing(1, 48, 40, 3), true));
        EXPECT_FALSE(backwardOnKernels(mixing(4, 17, 4, 3), atThePreactivation()));
        RaggedMixConv1dBackward::Gradients nothing;
        nothing.input = nothing.filter = nothing.bias = false;
        EXPECT_FALSE(backwardOnKernels(mixing(128, 4, 4, 3), nothing));
        RaggedMixConv1dSpec bad = mixing(3, 4, 4, 3);
        bad.input_channels = 13;
        EXPECT_FALSE(forwardOnKernels(bad));
        EXPECT_FALSE(backwardOnKernels(bad));
    }
    // The GEMMs' by setting, whatever the kernels take.
    {
        const ScopedRaggedMixKernelsForTests gemm(RaggedMixKernels::GEMM);
        EXPECT_FALSE(forwardOnKernels(mixing(128, 4, 4, 3)));
        EXPECT_FALSE(backwardOnKernels(mixing(128, 4, 4, 3)));
    }
    // Each gradient asked for alone, and without an activation.
    for (const bool relu : {true, false}) {
        RaggedMixConv1dSpec spec = mixing(32, 16, 16, 7);
        if (!relu) spec.epilogue = Epilogue::bias(DataType::BF16);
        for (int asked = 1; asked < 8; ++asked) {
            RaggedMixConv1dBackward::Gradients gradients;
            gradients.input = (asked & 1) != 0;
            gradients.filter = (asked & 2) != 0;
            gradients.bias = (asked & 4) != 0;
            EXPECT_TRUE(backwardOnKernels(spec, gradients)) << "gradients " << asked;
        }
    }
}

// An epilogue whose derivative is taken at the pre-activation (GELU, Swish and their kind: by what the expression's
// derivative needs, not by its name) trains on the kernels. The forward keeps the sums beside y, as the plan asks of
// either engine; the backward sums Z again and takes the epilogue's own derivative there.
TEST(RaggedMixConv1dDirect, AnEpilogueWhoseDerivativeNeedsZTrainsOnTheKernels) {
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        // One kernel a direction, and filters of several.
        const std::vector<std::array<uint32_t, 4>> shapes = {{128, 4, 4, 3}, {64, 8, 8, 3}, {32, 16, 16, 7}, {32, 16, 16, 31}, {1, 5, 4, 129}};
        for (const auto& [groups, cg, m, taps] : shapes) {
            RaggedMixConv1dSpec spec = mixing(groups, cg, m, taps, 1, dtype);
            spec.epilogue = biasSwish(dtype);
            SCOPED_TRACE(std::to_string(groups) + " groups of " + std::to_string(cg) + " to " + std::to_string(m) + ", " + std::to_string(taps) +
                         " taps");
            EXPECT_TRUE(forwardOnKernels(spec, true));
            EXPECT_TRUE(forwardOnKernels(spec, false));  // inference
            for (int asked = 1; asked < 8; ++asked) {
                const RaggedMixConv1dBackward::Gradients gradients = atThePreactivation((asked & 1) != 0, (asked & 2) != 0, (asked & 4) != 0);
                EXPECT_TRUE(backwardOnKernels(spec, gradients)) << "gradients " << asked;
            }

            // The forward's kernels: the one that stores y stores the sums after it, and no other takes them.
            DirectConvNd::ForwardSpec forward = raggedMixConv1dDirectSpec(spec);
            EXPECT_FALSE(forward.kept_sums.has_value());
            forward.kept_sums = spec.output_dtype;
            const std::vector<DirectConvNd::ForwardSpec> parts = DirectConvNd::forwardParts(forward);
            for (size_t i = 0; i < parts.size(); ++i) {
                const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(parts[i]);
                const bool last = i + 1 == parts.size();
                EXPECT_EQ(source.keeps_sums, last) << "part " << i << " of " << parts.size();
                EXPECT_EQ(source.writes_partial, !last);
                EXPECT_EQ(source.source.find("* kept_sums,") != std::string::npos, last);
                // Stored at every launch, with no test of the pointer: a forward whose sums nothing reads runs the
                // kernel of the spec without them.
                EXPECT_EQ(source.source.find("kept_sums != nullptr"), std::string::npos);
                EXPECT_EQ(source.kept_sums_packet_bytes, last ? (dtype == DataType::FP32 ? 4U : 2U) : 0U);
            }
            // The gradient of x's kernels are forwards of their own that keep nothing.
            for (const DirectConvNd::ForwardSpec& dx : DirectConvNd::inputGradientSpecs(forward)) EXPECT_FALSE(dx.kept_sums.has_value());

            // The epilogue as it is has no derivative of a result: its kernels take the derivative at the Z they sum,
            // and none reads a stored value (those that read the kept sums: the test below).
            DirectConvNd::GradientSpec gradient;
            gradient.forward = raggedMixConv1dDirectSpec(spec);
            gradient.filter_gradient = true;
            gradient.filter_gradient_dtype = dtype;
            gradient.store_dz = true;
            EXPECT_FALSE(DirectConvNd::derivativeFromResultByRule(gradient));
            bool sums_z = false;
            for (const DirectConvNd::GradientSpec& part : DirectConvNd::gradientParts(gradient)) {
                const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(part);
                EXPECT_FALSE(source.reads_result);
                sums_z = sums_z || source.sums_z || source.reads_partial;
            }
            EXPECT_TRUE(sums_z);
        }
    }
    // By setting, the GEMMs'.
    {
        const ScopedRaggedMixKernelsForTests gemm(RaggedMixKernels::GEMM);
        RaggedMixConv1dSpec spec = mixing(128, 4, 4, 3);
        spec.epilogue = biasSwish(DataType::BF16);
        EXPECT_FALSE(forwardOnKernels(spec, true));
        EXPECT_FALSE(backwardOnKernels(spec, atThePreactivation()));
    }
    // An epilogue the result does give the derivative of, asked for at the pre-activation: the kernels', by its own
    // derivative there.
    EXPECT_TRUE(forwardOnKernels(mixing(128, 4, 4, 3), true));
    EXPECT_TRUE(backwardOnKernels(mixing(128, 4, 4, 3), atThePreactivation()));

    // The kept sums are a forward's, ragged or dense (a DIRECT_CONVND stage's: DirectConvNdTest's
    // ADenseForwardKeepsItsSumsInTheKernelThatStoresY): not a gradient's forward's, and of a value dtype.
    DirectConvNd::ForwardSpec kept = raggedMixConv1dDirectSpec(mixing(128, 4, 4, 3));
    kept.kept_sums = DataType::BF16;
    EXPECT_NO_THROW(DirectConvNd::validate(kept));
    DirectConvNd::GradientSpec of_kept;
    of_kept.forward = kept;
    of_kept.filter_gradient = true;
    of_kept.filter_gradient_dtype = DataType::BF16;
    EXPECT_THROW(DirectConvNd::validate(of_kept), std::invalid_argument);
    DirectConvNd::ForwardSpec bad_dtype = kept;
    bad_dtype.kept_sums = DataType::UINT32;
    EXPECT_THROW(DirectConvNd::validate(bad_dtype), std::invalid_argument);
    DirectConvNd::ForwardSpec dense = kept;
    dense.ragged.reset();
    dense.input_size = {64, 1};
    dense.output_size = {64, 1};
    dense.filter_transposed = false;
    dense.kept_sums.reset();
    EXPECT_NO_THROW(DirectConvNd::validate(dense));
    dense.kept_sums = DataType::BF16;
    EXPECT_NO_THROW(DirectConvNd::validate(dense));

    // The ragged branch's other checks hold with the kept sums as without them: a ragged filter is cut on the walk
    // alone. (Patch 2296 put the dense branch's check in front of this one, behind its throw, where it never ran.)
    for (const std::optional<DataType> sums : {std::optional<DataType>(), std::optional<DataType>(DataType::BF16)}) {
        DirectConvNd::ForwardSpec cut = raggedMixConv1dDirectSpec(mixing(128, 4, 4, 3));
        cut.kept_sums = sums;
        cut.cut_axis = 0U;
        EXPECT_NO_THROW(DirectConvNd::validate(cut));
        cut.cut_axis = 1U;
        EXPECT_THROW(DirectConvNd::validate(cut), std::invalid_argument);
    }
}

// A forward that keeps its pre-activation compiles nothing when it is built (no device here): which of its two kernels
// it runs is its plans' to say, and the one that keeps the sums is not the inference kernel even at a launch without a
// tensor for them (RaggedMixConv1dDirect.h). Its scratch is known all the same: the partial sums of a filter in parts,
// which the kept sums do not change, as the launcher's own count says of either spec without its kernels.
TEST(RaggedMixConv1dDirect, AForwardThatKeepsItsPreActivationCompilesNothingWhenItIsBuilt) {
    const ScopedRaggedMixKernelsForTests rule(RaggedMixKernels::RULE);
    struct Case {
        uint64_t groups, cg, m;
        uint32_t taps;
    };
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        for (const Case& c : {Case{128, 4, 4, 3}, Case{64, 8, 8, 3}, Case{32, 16, 16, 7}, Case{32, 16, 16, 15}}) {
            SCOPED_TRACE(std::to_string(c.taps) + " taps, " + std::to_string(c.cg) + " a group, " +
                         (dtype == DataType::FP32 ? "fp32" : "bf16"));
            const RaggedMixConv1dSpec spec = mixing(c.groups, c.cg, c.m, c.taps, 1, dtype);
            ASSERT_TRUE(forwardOnKernels(spec, true));
            const RaggedMixConv1dDirectForward keeping(spec, true, 0);
            EXPECT_FALSE(keeping.prepared(false));
            EXPECT_FALSE(keeping.prepared(true));
            EXPECT_EQ(keeping.kernelFunction(false), 0U);
            EXPECT_EQ(keeping.kernelFunction(true), 0U);

            // The scratch: a float for every element of y at capacity where the filter is taken in parts and y is not
            // FP32, by the sources of the parts, with the kept sums and without.
            DirectConvNd::ForwardSpec plain = raggedMixConv1dDirectSpec(spec);
            DirectConvNd::ForwardSpec kept = plain;
            kept.kept_sums = spec.output_dtype;
            for (const DirectConvNd::ForwardSpec& forward : {plain, kept}) {
                const std::vector<DirectConvNd::ForwardSpec> parts = DirectConvNd::forwardParts(forward);
                const DirectConvNd::ForwardSource last = DirectConvNd::emitForward(parts.back());
                const bool partial = (last.reads_partial || last.writes_partial) && dtype != DataType::FP32;
                EXPECT_EQ(partial, parts.size() > 1 && dtype != DataType::FP32);
                EXPECT_EQ(DirectConvNdForward::partialElementsOf(forward, spec.capacity),
                          partial ? spec.capacity * spec.output_channels : 0U);
                for (const DirectConvNd::ForwardSpec& part : parts) {
                    const DirectConvNd::ForwardSource source = DirectConvNd::emitForward(part);
                    EXPECT_EQ(DirectConvNd::holdsPartialSums(part), source.reads_partial || source.writes_partial);
                }
            }
            EXPECT_EQ(keeping.scratchBytes(), DirectConvNdForward::partialElementsOf(plain, spec.capacity) * sizeof(float));
        }
    }
    // A filter taken in parts is among them, and one that is not.
    EXPECT_GT(DirectConvNd::forwardParts(raggedMixConv1dDirectSpec(mixing(32, 16, 16, 15))).size(), 1U);
    EXPECT_EQ(DirectConvNd::forwardParts(raggedMixConv1dDirectSpec(mixing(128, 4, 4, 3))).size(), 1U);
}

// A backward given the sums the forward kept reads them where a stored value is read: by the kernels' rule (a
// gradient of several kernels at Z), and wherever the stage does not hold the filter (dW alone, a first layer's).
TEST(RaggedMixConv1dDirect, TheKeptSumsAreReadWhereAStoredValueIs) {
    RaggedMixConv1dBackward::Gradients first_layer = atThePreactivation(false, true, true);
    for (const DataType dtype : {DataType::BF16, DataType::FP32}) {
        struct Shape {
            uint32_t groups, cg, m, taps;
            bool several_at_z;  // the gradient at Z is several kernels: the rule reads a stored value
        };
        const std::vector<Shape> shapes = {{128, 4, 4, 3, false}, {64, 8, 8, 3, false}, {32, 16, 16, 7, true}, {32, 16, 16, 31, true}};
        for (const Shape& shape : shapes) {
            RaggedMixConv1dSpec spec = mixing(shape.groups, shape.cg, shape.m, shape.taps, 1, dtype);
            spec.epilogue = biasSwish(dtype);
            SCOPED_TRACE(std::to_string(shape.groups) + " groups of " + std::to_string(shape.cg) + ", " + std::to_string(shape.taps) + " taps, " +
                         (dtype == DataType::BF16 ? "bf16" : "fp32"));
            // With the filter, by the rule.
            EXPECT_TRUE(backwardOnKernels(spec, atThePreactivation()));
            EXPECT_EQ(readsTheStoredValue(spec, atThePreactivation()), shape.several_at_z);
            // Without it, the stored value whatever the rule; dX reads the filter.
            EXPECT_TRUE(backwardOnKernels(spec, first_layer, false));
            EXPECT_TRUE(readsTheStoredValue(spec, first_layer, false));
            EXPECT_FALSE(backwardOnKernels(spec, atThePreactivation(), false));
            EXPECT_FALSE(backwardOnKernels(spec, atThePreactivation(true, false, false), false));
            EXPECT_FALSE(readsTheStoredValue(spec, atThePreactivation(), false));

            // The kernels: the epilogue's own derivative of the value they load beside dY; no Z, no part of Z.
            DirectConvNd::GradientSpec gradient;
            gradient.forward = raggedMixConv1dDirectSpec(spec);
            gradient.forward.epilogue = DirectConvNd::derivativeAtTheKeptSums(gradient.forward.epilogue);
            gradient.filter_gradient = true;
            gradient.filter_gradient_dtype = dtype;
            gradient.store_dz = true;
            EXPECT_EQ(DirectConvNd::derivativeFromResultByRule(gradient), shape.several_at_z);
            gradient.derivative_from_result = true;
            EXPECT_TRUE(DirectConvNd::gradientZParts(gradient).empty());
            const std::vector<DirectConvNd::GradientSpec> parts = DirectConvNd::gradientParts(gradient);
            EXPECT_EQ(parts.size() > 1, shape.several_at_z);
            for (size_t i = 0; i < parts.size(); ++i) {
                const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(parts[i]);
                EXPECT_FALSE(source.sums_z);
                EXPECT_FALSE(source.reads_partial);
                // The first takes dZ from dY and the stored value and stores it; those after it sum from that.
                EXPECT_EQ(source.reads_result, i == 0);
                EXPECT_EQ(source.stores_dz, i == 0);
                EXPECT_EQ(source.source.find("const float sz_o0 = yr_0 + e0_0;") != std::string::npos, i == 0);
                EXPECT_EQ(source.source.find("* result,") != std::string::npos, i == 0);
            }
        }
    }
    // The epilogue's derivative at Z is as it was, and what the kernels take of a stored value is the same text at it.
    const Epilogue swish = biasSwish(DataType::BF16);
    const Epilogue at_kept = DirectConvNd::derivativeAtTheKeptSums(swish);
    EXPECT_EQ(at_kept.derivative, swish.derivative);
    EXPECT_EQ(at_kept.derivative_statements, swish.derivative_statements);
    EXPECT_EQ(at_kept.result_derivative, swish.derivative);
    ASSERT_EQ(at_kept.result_derivative_statements.size(), 2U);
    EXPECT_EQ(at_kept.result_derivative_statements[0], "const float sz{j} = {y} + {e0};");
    EXPECT_EQ(at_kept.result_derivative_statements[1], swish.derivative_statements[1]);
    EXPECT_TRUE(DirectConvNd::derivativeAtTheKeptSums(Epilogue::bias(DataType::BF16)).result_derivative.empty());

    // Sums kept in a dtype narrower than what Z is summed from are not read (the owner's rule for a stored value
    // against a recompute): Z again with the filter, and without it the GEMMs'. Kept wider, they are read.
    RaggedMixConv1dSpec narrower = mixing(32, 16, 16, 7, 1, DataType::FP32);
    narrower.epilogue = biasSwish(DataType::FP32);
    narrower.output_dtype = DataType::BF16;
    EXPECT_TRUE(backwardOnKernels(narrower, atThePreactivation()));
    EXPECT_FALSE(readsTheStoredValue(narrower, atThePreactivation()));
    EXPECT_FALSE(backwardOnKernels(narrower, first_layer, false));
    RaggedMixConv1dSpec wider = mixing(32, 16, 16, 7, 1, DataType::BF16);
    wider.epilogue = biasSwish(DataType::BF16);
    wider.output_dtype = DataType::FP32;
    EXPECT_TRUE(readsTheStoredValue(wider, atThePreactivation()));
    EXPECT_TRUE(readsTheStoredValue(wider, first_layer, false));

    // The result's kind: with the filter as it was (one kernel at Z sums the result again); without it the stored
    // result whatever the rule. An epilogue without a derivative reads no filter for dW.
    RaggedMixConv1dBackward::Gradients of_result_first_layer;
    of_result_first_layer.input = false;
    for (const uint32_t taps : {3U, 7U}) {
        const RaggedMixConv1dSpec relu = taps == 3 ? mixing(128, 4, 4, 3) : mixing(32, 16, 16, 7);
        EXPECT_EQ(readsTheStoredValue(relu), taps == 7);
        EXPECT_TRUE(backwardOnKernels(relu, of_result_first_layer, false));
        EXPECT_TRUE(readsTheStoredValue(relu, of_result_first_layer, false));
        EXPECT_FALSE(backwardOnKernels(relu, kEveryGradient, false));
        RaggedMixConv1dSpec none = relu;
        none.epilogue = Epilogue::bias(DataType::BF16);
        EXPECT_TRUE(backwardOnKernels(none, of_result_first_layer, false));
        EXPECT_FALSE(readsTheStoredValue(none, of_result_first_layer, false));
    }
    // By setting, the GEMMs'.
    const ScopedRaggedMixKernelsForTests gemm(RaggedMixKernels::GEMM);
    RaggedMixConv1dSpec spec = mixing(32, 16, 16, 7);
    spec.epilogue = biasSwish(DataType::BF16);
    EXPECT_FALSE(backwardOnKernels(spec, first_layer, false));
    EXPECT_FALSE(readsTheStoredValue(spec, atThePreactivation()));
}

// A mixing stage's derivative is its result's: the kernels that sum the result again take the same one of it, which
// for max(z, 0) is 0 at a tie (DirectConvNd::derivativeAtZAsTheResults).
TEST(RaggedMixConv1dDirect, TheDerivativeAtZIsTheResultsOfTheResultSummedAgain) {
    const Epilogue relu = DirectConvNd::derivativeAtZAsTheResults(Epilogue::biasRelu(DataType::BF16));
    ASSERT_EQ(relu.derivative_statements.size(), 1U);
    EXPECT_EQ(relu.derivative_statements.front(), "const float dcny{j} = fmaxf({acc} + {e0}, 0.0f);");
    EXPECT_EQ(relu.derivative, "(dcny{j} > 0.0f ? 1.0f : 0.0f)");
    EXPECT_EQ(relu.result, Epilogue::biasRelu(DataType::BF16).result);
    EXPECT_EQ(relu.result_derivative, Epilogue::biasRelu(DataType::BF16).result_derivative);
    EXPECT_EQ(relu.bias_operand, 0);
    // Without a derivative, or without a result's: as it was.
    EXPECT_TRUE(DirectConvNd::derivativeAtZAsTheResults(Epilogue::bias(DataType::BF16)).derivative.empty());
    Epilogue at_z_only = Epilogue::biasRelu(DataType::BF16);
    at_z_only.result_derivative.clear();
    EXPECT_EQ(DirectConvNd::derivativeAtZAsTheResults(at_z_only).derivative, at_z_only.derivative);

    // In a ragged gradient kernel's text: the result under the site's name, then its derivative.
    DirectConvNd::GradientSpec gradient;
    gradient.forward = raggedMixConv1dDirectSpec(mixing(16, 4, 4, 3));
    gradient.forward.epilogue = relu;
    gradient.filter_gradient = true;
    gradient.filter_gradient_dtype = DataType::BF16;
    gradient.store_dz = true;
    const DirectConvNd::GradientSource source = DirectConvNd::emitGradient(gradient);
    EXPECT_NE(source.source.find("const float dcny_o0 = fmaxf("), std::string::npos);
    EXPECT_NE(source.source.find("(dcny_o0 > 0.0f ? 1.0f : 0.0f)"), std::string::npos);
}
