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
    EXPECT_EQ(convolutionWorkspaceLimitBytes(30 * GiB), 2 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimitBytes(16 * GiB), 2 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimitBytes(16 * GiB - 1), 1 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimitBytes(79 * GiB), 8 * GiB);
    EXPECT_EQ(convolutionWorkspaceLimitBytes(1 * GiB), 256 * MiB);
    EXPECT_EQ(convolutionWorkspaceLimitBytes(0), 256 * MiB);
}

TEST(ConvolutionWorkspacePolicy, EnvironmentOverridesTheLimit) {
    {
        ScopedWorkspaceLimitEnv env("100");
        EXPECT_EQ(convolutionWorkspaceLimitBytes(30 * GiB), 100 * MiB);
    }
    {
        ScopedWorkspaceLimitEnv env("0");
        EXPECT_EQ(convolutionWorkspaceLimitBytes(30 * GiB), 0u);
    }
    {
        ScopedWorkspaceLimitEnv env("lots");
        EXPECT_THROW((void)convolutionWorkspaceLimitBytes(30 * GiB), std::runtime_error);
    }
}

TEST(ConvolutionWorkspacePolicy, NoEligibleContestantChoosesNothing) {
    EXPECT_FALSE(chooseConvolutionContestant({}).has_value());
    EXPECT_FALSE(chooseConvolutionContestant({{kInf, 0, 0}, {kInf, MiB, 1}}).has_value());
}

TEST(ConvolutionWorkspacePolicy, FastestWinsWithoutANearTie) {
    // The second is 3% slower: outside the band, however small its workspace.
    EXPECT_EQ(chooseConvolutionContestant({{1.00f, 900 * MiB, 0}, {1.03f, 0, 1}}), 0u);
    EXPECT_EQ(chooseConvolutionContestant({{1.03f, 0, 0}, {1.00f, 900 * MiB, 1}}), 1u);
}

TEST(ConvolutionWorkspacePolicy, ANearTieWithAMuchSmallerWorkspaceWins) {
    EXPECT_EQ(chooseConvolutionContestant({{1.000f, 900 * MiB, 0}, {1.015f, 200 * MiB, 1}, {1.019f, 300 * MiB, 2}}), 1u);
}

TEST(ConvolutionWorkspacePolicy, ASmallSavingDoesNotBuySpeed) {
    // Saves 20 MiB: under 32 MiB.
    EXPECT_EQ(chooseConvolutionContestant({{1.00f, 60 * MiB, 0}, {1.01f, 40 * MiB, 1}}), 0u);
    // Saves 40 MiB of 1000: under a quarter.
    EXPECT_EQ(chooseConvolutionContestant({{1.00f, 1000 * MiB, 0}, {1.01f, 960 * MiB, 1}}), 0u);
}

TEST(ConvolutionWorkspacePolicy, TiedScoresGoToCudnnsHeuristicOrder) {
    EXPECT_EQ(chooseConvolutionContestant({{1.0005f, 0, 3}, {1.0000f, 0, 5}}), 0u);
    EXPECT_EQ(chooseConvolutionContestant({{1.0000f, 0, 5}, {1.0100f, 0, 3}}), 0u);
}

TEST(ConvolutionWorkspacePolicy, IneligibleContestantsAreIgnoredEvenWithSmallWorkspaces) {
    EXPECT_EQ(chooseConvolutionContestant({{kInf, 0, 0}, {1.00f, 900 * MiB, 1}, {1.01f, 600 * MiB, 2}}), 2u);
    EXPECT_EQ(chooseConvolutionContestant({{kInf, 0, 0}, {1.00f, 900 * MiB, 1}}), 1u);
}
