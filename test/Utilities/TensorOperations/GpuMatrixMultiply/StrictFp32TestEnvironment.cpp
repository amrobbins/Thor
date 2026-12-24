#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"

#include "gtest/gtest.h"

using ThorImplementation::CublasMatrixMultiply;

namespace {

// Thor's FP32 GEMMs run TF32 unless strict FP32 is set (CublasMatrixMultiply::setStrictFp32). The suite's FP32 tests
// hold GEMMs to FP32 CPU references, so the suite runs strict; the TF32 default has its own tests, which set the
// switch for themselves (CublasMatrixMultiplyTest's ScopedStrictFp32).
class StrictFp32TestEnvironment : public ::testing::Environment {
   public:
    void SetUp() override { CublasMatrixMultiply::setStrictFp32(true); }
};

[[maybe_unused]] ::testing::Environment *const strictFp32TestEnvironment =
    ::testing::AddGlobalTestEnvironment(new StrictFp32TestEnvironment);

}  // namespace
