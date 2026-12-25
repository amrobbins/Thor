#pragma once

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"

#include <stdexcept>
#include <string>

// The dtype rule every loss shares (plans/Thor_Loss_DType_And_Fused_Reduction_Log_2026-12-23.md): a floating input of a
// loss (its predictions, float labels, example weights, a distribution's parameters, scores, embeddings) may be FP8 E4M3,
// FP8 E5M2, FP16, BF16 or FP32; the loss reads it in FP32 and stores the loss in FP32. Integer and bool labels keep each
// loss's own set (a class index, a binary target); masks keep theirs.
namespace ThorImplementation::LossDType {

inline bool isFloatingDType(DataType dtype) {
    switch (dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

// The floating dtypes, for messages: "fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32".
inline const char* floatingDTypeNames() { return "fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32"; }

inline bool isPredictionDType(DataType dtype) { return isFloatingDType(dtype); }

inline bool isFp8DType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }

// The dtype of a loss's probabilities output (softmax of its logits): the logits', FP16 for FP8 logits (a probability
// in FP8 would keep 2 or 3 bits; FP16 holds what the cross-entropy kernels compute from FP8 logits to about 3 digits).
inline DataType probabilitiesDTypeOf(DataType logitsDType) { return isFp8DType(logitsDType) ? DataType::FP16 : logitsDType; }

// Throws "Unsupported <lossName> <what> dtype: <dtype>. ..." unless the dtype is one of the floating dtypes.
inline void validateFloatingDType(const std::string& lossName, const std::string& what, DataType dtype) {
    if (!isFloatingDType(dtype)) {
        throw std::runtime_error("Unsupported " + lossName + " " + what + " dtype: " + TensorDescriptor::getElementTypeName(dtype) +
                                 ". Supported: " + floatingDTypeNames() + ".");
    }
}

inline bool isLabelDType(DataType dtype) {
    if (isPredictionDType(dtype))
        return true;

    switch (dtype) {
        case DataType::BOOLEAN:
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
        case DataType::INT64:
        case DataType::UINT8:
        case DataType::UINT16:
        case DataType::UINT32:
        case DataType::UINT64:
            return true;
        default:
            return false;
    }
}

inline bool isExampleWeightDType(DataType dtype) { return isPredictionDType(dtype); }

inline void validatePredictionsDType(const std::string& lossName, DataType dtype) {
    if (!isPredictionDType(dtype)) {
        throw std::runtime_error("Unsupported " + lossName + " predictions dtype: " +
                                 TensorDescriptor::getElementTypeName(dtype) +
                                 ". Supported prediction dtypes are fp8_e4m3, fp8_e5m2, fp16, bf16, and fp32.");
    }
}

inline void validateLabelsDType(const std::string& lossName, DataType dtype) {
    if (!isLabelDType(dtype)) {
        throw std::runtime_error("Unsupported " + lossName + " label dtype: " + TensorDescriptor::getElementTypeName(dtype) +
                                 ". Labels may use any Thor integer dtype, bool, fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32.");
    }
}

inline void validateExampleWeightDType(const std::string& lossName, DataType dtype) {
    if (!isExampleWeightDType(dtype)) {
        throw std::runtime_error("Unsupported " + lossName + " example_weights dtype: " +
                                 TensorDescriptor::getElementTypeName(dtype) +
                                 ". Supported example_weights dtypes are fp8_e4m3, fp8_e5m2, fp16, bf16, and fp32.");
    }
}

}  // namespace ThorImplementation::LossDType
