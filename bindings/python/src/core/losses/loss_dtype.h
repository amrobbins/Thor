#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include <optional>
#include <string>

#include "DeepLearning/Api/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Layers/Loss/LossDType.h"

namespace ThorPython::LossDType {

namespace nb = nanobind;
using DataType = ThorImplementation::DataType;

inline void validatePredictions(const std::string& lossName, const Thor::Tensor& predictions) {
    if (!ThorImplementation::LossDType::isPredictionDType(predictions.getDataType())) {
        throw nb::value_error((lossName +
                               ": predictions must use fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32 dtype.")
                                  .c_str());
    }
}

inline void validateLabels(const std::string& lossName, const Thor::Tensor& labels) {
    if (!ThorImplementation::LossDType::isLabelDType(labels.getDataType())) {
        throw nb::value_error((lossName +
                               ": labels must use a Thor integer dtype, bool, fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32.")
                                  .c_str());
    }
}

inline void validateExampleWeights(const std::string& lossName, const Thor::Tensor& exampleWeights) {
    if (!ThorImplementation::LossDType::isExampleWeightDType(exampleWeights.getDataType())) {
        throw nb::value_error((lossName +
                               ": example_weights must use fp8_e4m3, fp8_e5m2, fp16, bf16, or fp32 dtype.")
                                  .c_str());
    }
}

}  // namespace ThorPython::LossDType
