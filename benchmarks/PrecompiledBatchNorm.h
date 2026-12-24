#pragma once

#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include <optional>

// The batch, instance and group normalization kernels as they were compiled with the library, until 2457: the reference the
// JIT kernels (BatchNormKernels.cuh, the same text) are timed against, and nothing else. A launch takes the library's plan,
// so both sides run the same blocks. thor_norm_sweep_benchmark --precompiled.
namespace PrecompiledBatchNorm {

using ThorImplementation::BatchNormKernelPlan;
using ThorImplementation::Tensor;

// As launchBatchNormForwardTraining, launchBatchNormForwardInference, launchInstanceNormForward and launchBatchNormBackward.
void launchPrecompiledForwardTraining(const BatchNormKernelPlan& plan,
                                      const Tensor& x,
                                      Tensor& y,
                                      const Tensor& gamma,
                                      const Tensor& beta,
                                      Tensor& runningMean,
                                      Tensor& runningVariance,
                                      Tensor& saveMean,
                                      Tensor& saveInvStd,
                                      double exponentialAverageFactor,
                                      double epsilon,
                                      const Tensor& workspace,
                                      Stream stream);

void launchPrecompiledForwardInference(const BatchNormKernelPlan& plan,
                                       const Tensor& x,
                                       Tensor& y,
                                       const Tensor& gamma,
                                       const Tensor& beta,
                                       const Tensor& runningMean,
                                       const Tensor& runningVariance,
                                       double epsilon,
                                       const Tensor& workspace,
                                       Stream stream);

void launchPrecompiledInstanceNormForward(const BatchNormKernelPlan& plan,
                                          const Tensor& x,
                                          Tensor& y,
                                          const Tensor& gamma,
                                          const Tensor& beta,
                                          Tensor& saveMean,
                                          Tensor& saveInvStd,
                                          double epsilon,
                                          const Tensor& workspace,
                                          Stream stream);

void launchPrecompiledBackward(const BatchNormKernelPlan& plan,
                               const Tensor& x,
                               const Tensor& dy,
                               std::optional<Tensor> dx,
                               const Tensor& gamma,
                               const Tensor& beta,
                               const Tensor& saveMean,
                               const Tensor& saveInvStd,
                               Tensor& dGamma,
                               Tensor& dBeta,
                               const Tensor& workspace,
                               Stream stream);

}  // namespace PrecompiledBatchNorm
