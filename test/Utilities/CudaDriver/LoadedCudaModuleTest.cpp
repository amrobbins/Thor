#include "Utilities/CudaDriver/LoadedCudaModule.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquation.h"

#include "gtest/gtest.h"

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

const char* kLoadedModuleTestKernel = R"CUDA(
extern "C" __global__ void loaded_module_test_kernel(float* out) {
    out[0] = 1.0f;
}
)CUDA";

std::vector<char> compileTestCubin(int deviceNum) {
    ScopedGpu scoped(deviceNum);
    CUDA_CHECK(cudaFree(nullptr));
    EquationSignature signature = FusedEquation::buildSignature(0, deviceNum, false);
    std::vector<char> lto = EquationCompiler::compileToLtoIr(kLoadedModuleTestKernel, "loaded_module_test_kernel", signature);
    return EquationCompiler::linkToCubin(lto, signature);
}

int deviceCount() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess)
        return 0;
    return count;
}

int currentDevice() {
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

}  // namespace

TEST(LoadedCudaModule, OwnsItsModuleAcrossMovesAndUnloadsItOnce) {
    if (deviceCount() < 1)
        GTEST_SKIP() << "Needs a CUDA device.";

    LoadedCudaModule loaded = LoadedCudaModule::load(compileTestCubin(0), 0);
    ASSERT_TRUE(static_cast<bool>(loaded));
    EXPECT_NE(loaded.function("loaded_module_test_kernel"), nullptr);
    EXPECT_THROW((void)loaded.function("no_such_kernel"), std::runtime_error);

    // A move leaves the source owning nothing, so only one owner unloads the module.
    const CUmodule module = loaded.get();
    LoadedCudaModule moved(std::move(loaded));
    EXPECT_FALSE(static_cast<bool>(loaded));
    EXPECT_EQ(moved.get(), module);
    LoadedCudaModule assigned;
    assigned = std::move(moved);
    EXPECT_FALSE(static_cast<bool>(moved));
    EXPECT_EQ(assigned.get(), module);

    testing::internal::CaptureStderr();
    assigned.reset();
    loaded.reset();  // Owns nothing: a no-op.
    const std::string reported = testing::internal::GetCapturedStderr();
    EXPECT_FALSE(static_cast<bool>(assigned));
    EXPECT_EQ(reported.find("cleanup failure"), std::string::npos) << reported;
}

TEST(LoadedCudaModule, UnloadsOnItsOwnDeviceAndRestoresTheCurrentOne) {
    if (deviceCount() < 2)
        GTEST_SKIP() << "Needs two CUDA devices.";

    LoadedCudaModule loaded = LoadedCudaModule::load(compileTestCubin(1), 1);
    ScopedGpu onDevice0(0);
    ASSERT_EQ(currentDevice(), 0);

    testing::internal::CaptureStderr();
    loaded.reset();
    const std::string reported = testing::internal::GetCapturedStderr();
    EXPECT_EQ(reported.find("cleanup failure"), std::string::npos) << reported;
    EXPECT_EQ(currentDevice(), 0);
}
