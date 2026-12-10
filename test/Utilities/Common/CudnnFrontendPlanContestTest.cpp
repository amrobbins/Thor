#include "Utilities/Common/CudnnFrontendPlanContest.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t MiB = 1ULL << 20;
constexpr float kInf = std::numeric_limits<float>::infinity();

CudnnFrontendContestCandidate scored(int64_t plan_index, float score_ms, bool failed = false) {
    CudnnFrontendContestCandidate candidate;
    candidate.plan_index = plan_index;
    candidate.score_ms = score_ms;
    candidate.failed = failed;
    return candidate;
}

std::vector<CudnnFrontendContestCandidate*> pointers(std::vector<CudnnFrontendContestCandidate>& candidates) {
    std::vector<CudnnFrontendContestCandidate*> result;
    for (CudnnFrontendContestCandidate& candidate : candidates) {
        result.push_back(&candidate);
    }
    return result;
}

}  // namespace

TEST(CudnnFrontendPlanContest, ScoresWithinTheTieToleranceGoToTheEarlierPlan) {
    // 0.1%: 10.005 against 10.0 is a tie, so the lower plan index wins either way round.
    EXPECT_TRUE(cudnnFrontendContestScoreBeats(10.005f, 1, 10.0f, 4));
    EXPECT_FALSE(cudnnFrontendContestScoreBeats(10.0f, 4, 10.005f, 1));
    // Beyond it, the faster wins whatever its rank.
    EXPECT_TRUE(cudnnFrontendContestScoreBeats(9.9f, 7, 10.0f, 0));
    EXPECT_FALSE(cudnnFrontendContestScoreBeats(10.0f, 0, 9.9f, 7));
}

TEST(CudnnFrontendPlanContest, FastestSkipsFailedAndUntimedCandidates) {
    std::vector<CudnnFrontendContestCandidate> candidates = {
        scored(0, 5.0f, /*failed=*/true),
        scored(1, kInf),
        scored(2, 7.0f),
        scored(3, 6.0f),
        scored(5, 6.003f),
    };
    const std::optional<size_t> fastest = fastestCudnnFrontendContestCandidate(pointers(candidates));
    ASSERT_TRUE(fastest.has_value());
    EXPECT_EQ(candidates[fastest.value()].plan_index, 3);

    std::vector<CudnnFrontendContestCandidate> none = {scored(0, kInf), scored(1, 1.0f, /*failed=*/true)};
    EXPECT_FALSE(fastestCudnnFrontendContestCandidate(pointers(none)).has_value());
}

TEST(CudnnFrontendPlanContest, HostTimeIsTheMedianOfTheSamples) {
    EXPECT_EQ(medianCudnnFrontendContestHostMicroseconds({}), std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(medianCudnnFrontendContestHostMicroseconds({40.0}), 40.0);
    EXPECT_DOUBLE_EQ(medianCudnnFrontendContestHostMicroseconds({300.0, 30.0, 35.0}), 35.0);
    EXPECT_DOUBLE_EQ(medianCudnnFrontendContestHostMicroseconds({40.0, 10.0, 30.0, 20.0}), 25.0);
}

TEST(CudnnFrontendPlanContest, ScreeningDropsCandidatesOverTwiceTheFastestPlus20Microseconds) {
    // 1 ms fastest: the line is 2.02 ms.
    EXPECT_TRUE(cudnnFrontendContestScreenedOut(2.03f, 1.0f));
    EXPECT_FALSE(cudnnFrontendContestScreenedOut(2.01f, 1.0f));
    EXPECT_FALSE(cudnnFrontendContestScreenedOut(1.0f, 1.0f));
    // 4 us fastest: the slack dominates, the line is 28 us.
    EXPECT_FALSE(cudnnFrontendContestScreenedOut(0.027f, 0.004f));
    EXPECT_TRUE(cudnnFrontendContestScreenedOut(0.029f, 0.004f));
    // Untimed values screen nothing.
    EXPECT_FALSE(cudnnFrontendContestScreenedOut(kInf, 1.0f));
    EXPECT_FALSE(cudnnFrontendContestScreenedOut(5.0f, kInf));
}

TEST(CudnnFrontendPlanContest, RotationSlotsCoverAbout512MiBAndAtMostTwelve) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(0, cpu, 0, 4), 1);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(1 * MiB, cpu, 0, 4), kCudnnFrontendContestMaxRotationSlots);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(64 * MiB, cpu, 0, 4), 8);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(100 * MiB, cpu, 0, 4), 6);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(1024 * MiB, cpu, 0, 4), 1);
}

TEST(CudnnFrontendPlanContest, ALoneCandidateGetsOneRotationSlot) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(1 * MiB, cpu, 0, 1), 1);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(1 * MiB, cpu, 0, 0), 1);
    EXPECT_EQ(cudnnFrontendContestRotationSlots(1 * MiB, cpu, 0, 2), kCudnnFrontendContestMaxRotationSlots);
}
