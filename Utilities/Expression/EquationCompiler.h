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
#include "Utilities/Expression/ExecutionStageKind.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/InPlaceRopeStage.h"
#include "Utilities/Expression/StampedEquation.h"

namespace ThorImplementation {

struct PhysicalExecutionStage {
    using Kind = ExecutionStageKind;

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
    // max_registers: the most registers a thread of the linked code may hold (nvJitLink's -maxrregcount: the compiler
    // keeps what does not fit elsewhere); 0 sets none. Throws where the link fails.
    static std::vector<char> linkToCubin(const std::vector<char>& ltoir, const EquationSignature& sig, uint32_t max_registers = 0);
    // The kernel kernel_name in cuda_src, compiled and loaded on sig's device, from the fused-kernel cache when the
    // same source was already compiled for the same arch, device and flags.
    static std::shared_ptr<const FusedKernelBinary> loadFusedKernel(const std::string& cuda_src,
                                                                    const std::string& kernel_name,
                                                                    const EquationSignature& sig);

    static std::shared_ptr<CompiledEquation> compileFusedStage(const PhysicalExecutionStage& stage,
                                                               const EquationSignature& sig,
                                                               bool use_uint32_index_math = true);
    static std::vector<PhysicalExecutionStage> splitAtReductionBoundaries(const PhysicalOutputs& outputs);

    static std::shared_ptr<CompiledReduction> compileReduction(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledArgMinMax> compileArgMinMax(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledSegmentedReduction> compileSegmentedReduction(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledSegmentedBroadcast> compileSegmentedBroadcast(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledScan> compileScan(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledSoftmax> compileSoftmax(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledRmsNorm> compileRmsNorm(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledLayerNorm> compileLayerNorm(const PhysicalExpression& expr);
    // A stage's: its outputs say whether it writes its rows as an FP8 copy along rows (NormFp8Rows).
    static std::shared_ptr<CompiledRmsNorm> compileRmsNorm(const PhysicalExpression& expr, const std::vector<CompiledStageOutput>& outputs);
    static std::shared_ptr<CompiledLayerNorm> compileLayerNorm(const PhysicalExpression& expr, const std::vector<CompiledStageOutput>& outputs);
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
    static std::shared_ptr<CompiledTakeAlongAxisBackward> compileTakeAlongAxisBackward(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledPooling> compilePooling(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledUpsampling> compileUpsampling(const PhysicalExpression& expr);
    static std::shared_ptr<CompiledFp8BlockStore> compileFp8BlockStore(const PhysicalExpression& expr,
                                                                       const std::vector<CompiledStageOutput>& outputs);
    static std::shared_ptr<CompiledEquation> compileSpecializedBroadcastStage(const CompiledExecutionStage& stage,
                                                                              const EquationSignature& sig,
                                                                              const std::vector<SpecializedBroadcastGroup>& groups);
    static std::string getCudaIncludeDir();
    static std::vector<std::string> getCudaIncludeDirs();
    static std::string getNvrtcBundledHeadersDir();
};

}  // namespace ThorImplementation
