#pragma once

#include <string>

namespace ThorImplementation {

// The kinds of execution stage that the planner makes and the compiler compiles (PhysicalExecutionStage::Kind and
// CompiledExecutionStage::Kind are this list). The stamped stages are StampedStageKind: these and the kinds that exist
// only once stamped.
enum class ExecutionStageKind {
    FusedKernel,
    CudaKernel,
    Reduction,
    ArgMinMax,
    SegmentedReduction,
    SegmentedBroadcast,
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
    DirectConv1d,
    DirectConv1dBackward,
    TakeAlongAxisBackward,
    Pooling,
    Upsampling,
    DirectConvNd,
    DirectConvNdBackward,
    Fp8BlockStore,
    Einsum,
    EinsumBackward
};

[[nodiscard]] inline std::string executionStageKindName(const ExecutionStageKind kind) {
    switch (kind) {
        case ExecutionStageKind::FusedKernel:
            return "FusedKernel";
        case ExecutionStageKind::CudaKernel:
            return "CudaKernel";
        case ExecutionStageKind::Reduction:
            return "Reduction";
        case ExecutionStageKind::ArgMinMax:
            return "ArgMinMax";
        case ExecutionStageKind::SegmentedReduction:
            return "SegmentedReduction";
        case ExecutionStageKind::SegmentedBroadcast:
            return "SegmentedBroadcast";
        case ExecutionStageKind::Scan:
            return "Scan";
        case ExecutionStageKind::Softmax:
            return "Softmax";
        case ExecutionStageKind::RmsNorm:
            return "RmsNorm";
        case ExecutionStageKind::LayerNorm:
            return "LayerNorm";
        case ExecutionStageKind::LayerNormBackward:
            return "LayerNormBackward";
        case ExecutionStageKind::RmsNormBackward:
            return "RmsNormBackward";
        case ExecutionStageKind::EmbeddingLookup:
            return "EmbeddingLookup";
        case ExecutionStageKind::Matmul:
            return "Matmul";
        case ExecutionStageKind::InPlaceRope:
            return "InPlaceRope";
        case ExecutionStageKind::Attention:
            return "Attention";
        case ExecutionStageKind::AttentionBackward:
            return "AttentionBackward";
        case ExecutionStageKind::Convolution:
            return "Convolution";
        case ExecutionStageKind::ConvolutionBackward:
            return "ConvolutionBackward";
        case ExecutionStageKind::ReduceMinMaxBackward:
            return "ReduceMinMaxBackward";
        case ExecutionStageKind::ScanMinMaxBackward:
            return "ScanMinMaxBackward";
        case ExecutionStageKind::DirectConv1d:
            return "DirectConv1d";
        case ExecutionStageKind::DirectConv1dBackward:
            return "DirectConv1dBackward";
        case ExecutionStageKind::DirectConvNd:
            return "DirectConvNd";
        case ExecutionStageKind::DirectConvNdBackward:
            return "DirectConvNdBackward";
        case ExecutionStageKind::TakeAlongAxisBackward:
            return "TakeAlongAxisBackward";
        case ExecutionStageKind::Pooling:
            return "Pooling";
        case ExecutionStageKind::Upsampling:
            return "Upsampling";
        case ExecutionStageKind::Fp8BlockStore:
            return "Fp8BlockStore";
        case ExecutionStageKind::Einsum:
            return "Einsum";
        case ExecutionStageKind::EinsumBackward:
            return "EinsumBackward";
    }
    return "<unknown>";
}

}  // namespace ThorImplementation
