#include "Utilities/Expression/ConvolutionWorkspacePolicy.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t MiB = 1ULL << 20;
constexpr uint64_t GiB = 1ULL << 30;
constexpr float kInf = std::numeric_limits<float>::infinity();

class ScopedWorkspaceLimitEnv {
   public:
    explicit ScopedWorkspaceLimitEnv(const char* value) {
        if (const char* old = std::getenv(kName); old != nullptr) {
            previous = old;
        }
        if (value == nullptr) {
            unsetenv(kName);
        } else {
            setenv(kName, value, 1);
        }
    }
    ~ScopedWorkspaceLimitEnv() {
        if (previous.has_value()) {
            setenv(kName, previous->c_str(), 1);
        } else {
            unsetenv(kName);
        }
    }

   private:
    static constexpr const char* kName = "THOR_CONVOLUTION_WORKSPACE_LIMIT_MIB";
    std::optional<std::string> previous;
};

}  // namespace

TEST(ConvolutionWorkspacePolicy, LimitIsAnEighthOfFreeMemoryRoundedDownToAPowerOfTwoWithA256MiBFloor) {
    ScopedWorkspaceLimitEnv env(nullptr);
    EXPECT_EQ(convolutionWorkspaceLimits(30 * GiB).limit_bytes, 2 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimits(16 * GiB).limit_bytes, 2 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimits(16 * GiB - 1).limit_bytes, 1 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimits(79 * GiB).limit_bytes, 8 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimits(1 * GiB).limit_bytes, 256 * MiB);
    EXPECT_EQ(convolutionWorkspaceLimits(0).limit_bytes, 256 * MiB);
}

TEST(ConvolutionWorkspacePolicy, TheCeilingIsHalfOfFreeMemoryRoundedDownToAPowerOfTwoAndAtLeastTheLimit) {
    ScopedWorkspaceLimitEnv env(nullptr);
    EXPECT_EQ(convolutionWorkspaceLimits(30 * GiB).ceiling_bytes, 8 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimits(16 * GiB - 1).ceiling_bytes, 4 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimits(1 * GiB).ceiling_bytes, 512 * MiB);
    EXPECT_EQ(convolutionWorkspaceLimits(300 * MiB).ceiling_bytes, 256 * MiB);
    EXPECT_EQ(convolutionWorkspaceLimits(0).ceiling_bytes, 256 * MiB);
}

TEST(ConvolutionWorkspacePolicy, AWorkspaceOverTheLimitHasToHalveTheTime) {
    // The filter's gradient of a 3x3x3 of 64 channels to 32 at 128^3 in FP32: cuDNN's reference engine needs none.
    EXPECT_EQ(chooseConvolutionContestant({{9142.7f, 0, 5}, {17.4f, 1537 * MiB, 1}, {23.5f, 1537 * MiB, 2}}, GiB), 1u);
    EXPECT_EQ(chooseConvolutionContestant({{10.0f, 0, 0}, {5.1f, 1537 * MiB, 1}}, GiB), 0u);
    EXPECT_EQ(chooseConvolutionContestant({{10.0f, 0, 0}, {4.9f, 1537 * MiB, 1}}, GiB), 1u);
    // Within the limit it need not, and with nothing within it there is nothing to halve.
    EXPECT_EQ(chooseConvolutionContestant({{10.0f, 0, 0}, {5.1f, GiB, 1}}, GiB), 1u);
    EXPECT_EQ(chooseConvolutionContestant({{kInf, 0, 0}, {5.1f, 1537 * MiB, 1}}, GiB), 1u);
    // The next to try once the faster one was wrong.
    EXPECT_EQ(chooseConvolutionContestant({{9142.7f, 0, 5}, {kInf, 1537 * MiB, 1}, {23.5f, 1537 * MiB, 2}}, GiB), 2u);
}

TEST(ConvolutionWorkspacePolicy, EnvironmentOverridesTheLimit) {
    {
        ScopedWorkspaceLimitEnv env("100");
        EXPECT_EQ(convolutionWorkspaceLimits(30 * GiB).limit_bytes, 100 * MiB);
    }
    {
        ScopedWorkspaceLimitEnv env("0");
        EXPECT_EQ(convolutionWorkspaceLimits(30 * GiB).limit_bytes, 0u);
        EXPECT_EQ(convolutionWorkspaceLimits(30 * GiB).ceiling_bytes, 0u);
    }
    {
        ScopedWorkspaceLimitEnv env("lots");
        EXPECT_THROW((void)convolutionWorkspaceLimits(30 * GiB), std::runtime_error);
    }
}

TEST(ConvolutionWorkspacePolicy, NoEligibleContestantChoosesNothing) {
    EXPECT_FALSE(chooseConvolutionContestant({}, GiB).has_value());
    EXPECT_FALSE(chooseConvolutionContestant({{kInf, 0, 0}, {kInf, MiB, 1}}, GiB).has_value());
}

TEST(ConvolutionWorkspacePolicy, FastestWinsWithoutANearTie) {
    // The second is 3% slower: outside the band, however small its workspace.
    EXPECT_EQ(chooseConvolutionContestant({{1.00f, 900 * MiB, 0}, {1.03f, 0, 1}}, GiB), 0u);
    EXPECT_EQ(chooseConvolutionContestant({{1.03f, 0, 0}, {1.00f, 900 * MiB, 1}}, GiB), 1u);
}

TEST(ConvolutionWorkspacePolicy, ANearTieWithAMuchSmallerWorkspaceWins) {
    EXPECT_EQ(chooseConvolutionContestant({{1.000f, 900 * MiB, 0}, {1.015f, 200 * MiB, 1}, {1.019f, 300 * MiB, 2}}, GiB), 1u);
}

TEST(ConvolutionWorkspacePolicy, ASmallSavingDoesNotBuySpeed) {
    // Saves 20 MiB: under 32 MiB.
    EXPECT_EQ(chooseConvolutionContestant({{1.00f, 60 * MiB, 0}, {1.01f, 40 * MiB, 1}}, GiB), 0u);
    // Saves 40 MiB of 1000: under a quarter.
    EXPECT_EQ(chooseConvolutionContestant({{1.00f, 1000 * MiB, 0}, {1.01f, 960 * MiB, 1}}, GiB), 0u);
}

TEST(ConvolutionWorkspacePolicy, TiedScoresGoToCudnnsHeuristicOrder) {
    EXPECT_EQ(chooseConvolutionContestant({{1.0005f, 0, 3}, {1.0000f, 0, 5}}, GiB), 0u);
    EXPECT_EQ(chooseConvolutionContestant({{1.0000f, 0, 5}, {1.0100f, 0, 3}}, GiB), 0u);
}

TEST(ConvolutionWorkspacePolicy, IneligibleContestantsAreIgnoredEvenWithSmallWorkspaces) {
    EXPECT_EQ(chooseConvolutionContestant({{kInf, 0, 0}, {1.00f, 900 * MiB, 1}, {1.01f, 600 * MiB, 2}}, GiB), 2u);
    EXPECT_EQ(chooseConvolutionContestant({{kInf, 0, 0}, {1.00f, 900 * MiB, 1}}, GiB), 1u);
}
