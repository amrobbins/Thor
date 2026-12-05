#pragma once

#include <cuda.h>
#include <cstdio>
#include <cstdlib>

#include <nvJitLink.h>
#include <nvrtc.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/InPlaceRopeKernel.h"
#include "Utilities/Expression/StampedEquation.h"

namespace ThorImplementation {

struct PhysicalExecutionStage {
    enum class Kind {
        FusedKernel,
        CudaKernel,
        Reduction,
        ArgMinMax,
        SegmentedReduction,
        SegmentedBroadcast,
        RaggedConv1dCausal,
        RaggedConv1dCausalBackwardData,
        Scan,
        Softmax,
        RmsNorm,
        LayerNorm,
        LayerNormBackward,
        RmsNormBackward,
        EmbeddingLookup,
        Matmul,
        InPlaceRope,
        Attention,
        AttentionBackward,
        Convolution,
        ConvolutionBackward,
        ReduceMinMaxBackward,
        ScanMinMaxBackward,
        RaggedConv1dCausalBackwardFilter,
        DirectConv1d,
        DirectConv1dBackward
    };

    Kind kind;
    PhysicalExpression expr;
    std::vector<uint32_t> input_value_ids;
    std::vector<CompiledStageOutput> outputs;

    // For fused stages, one entry per post-CSE stage node describing how many
    // distinct authored logical nodes that physical node represents. Shared
    // authored DAG ancestry contributes once; stage-local implementation CSE
    // may increase a node's multiplicity above one. Empty for non-fused stages.
    // This metadata is telemetry-only and does not participate in codegen.
    std::vector<uint32_t> logical_node_multiplicities;

    std::vector<ParameterFanOverride> parameter_fan_overrides;
};

class EquationCompiler {
   public:
    static std::shared_ptr<CompiledOutputs> compile(const PhysicalOutputs& outputs, const EquationSignature& sig, bool broadcast_support);
    static std::vector<char> compileToLtoIr(const std::string& src, const std::string& kernel_name, const EquationSignature& sig);
    static std::vector<char> linkToCubin(const std::vector<char>& ltoir, const EquationSignature& sig);
    static std::shared_ptr<CompiledEquation> loadCubin(const EquationCacheKey& key,
                                                       const std::vector<char>& cubin,
                                                       const std::string& kernel_name,
                                                       const std::vector<NamedInput::Kind>& input_kinds,
                                                       const std::vector<DataType>& input_dtypes,
                                                       const std::vector<DataType>& output_dtypes,
                                                       int device_num);

    static std::shared_ptr<CompiledEquation> compileFusedStage(const PhysicalExecutionStage& stage,
                                                               const EquationSignature& sig,
                                                               bool use_uint32_index_math = true);
    static std::shared_ptr<CompiledEquation> compilePaddedRaggedPointwiseStage(
        const PhysicalExecutionStage& stage,
        const EquationSignature& sig,
        const std::vector<PaddedRaggedPointwiseInputAccess>& input_access,
        uint64_t batch_size,
        uint64_t channels);
    // Placement/runtime diagnostics. These are read-only process-global
    // counters for proving that stamped retained-width execution performs no
    // fused-kernel compilation or cache population at runtime.
    [[nodiscard]] static size_t compiledEquationCacheEntryCountForTests();
    [[nodiscard]] static uint64_t compiledEquationBuildCountForTests();
    static std::vector<PhysicalExecutionStage> splitAtReductionBoundaries(const PhysicalOutputs& outputs);

    static std::shared_ptr<CompiledReduction> compileReduction(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledArgMinMax> compileArgMinMax(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledSegmentedReduction> compileSegmentedReduction(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledSegmentedBroadcast> compileSegmentedBroadcast(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledRaggedConv1dCausal> compileRaggedConv1dCausal(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledRaggedConv1dCausalBackwardData> compileRaggedConv1dCausalBackwardData(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledRaggedConv1dCausalBackwardFilter>
    compileRaggedConv1dCausalBackwardFilter(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledScan> compileScan(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledSoftmax> compileSoftmax(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledRmsNorm> compileRmsNorm(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledLayerNorm> compileLayerNorm(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledRmsNormBackward> compileRmsNormBackward(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledLayerNormBackward> compileLayerNormBackward(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledEmbeddingLookup> compileEmbeddingLookup(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledMatmul> compileMatmul(const PhysicalExpression& expr, const std::vector<CompiledStageOutput>& outputs = {});
    static std::shared_ptr<CompiledInPlaceRope> compileInPlaceRope(const PhysicalExpression& expr, const std::vector<CompiledStageOutput>& outputs = {});
    static std::shared_ptr<CompiledAttention> compileAttention(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledAttentionBackward> compileAttentionBackward(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledConvolution> compileConvolution(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledConvolutionBackward> compileConvolutionBackward(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledReduceMinMaxBackward> compileReduceMinMaxBackward(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledScanMinMaxBackward> compileScanMinMaxBackward(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledEquation> compileSpecializedBroadcastStage(const CompiledExecutionStage& stage,
                                                                              const EquationSignature& sig,
                                                                              const std::vector<SpecializedBroadcastGroup>& groups);
    static std::string getCudaIncludeDir();
    static std::vector<std::string> getCudaIncludeDirs();
    static std::string getNvrtcBundledHeadersDir();
};

}  // namespace ThorImplementation
