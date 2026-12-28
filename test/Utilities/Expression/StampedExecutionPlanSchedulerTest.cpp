#include "Utilities/Expression/StampedEquation.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

StampedExecutionStage barrier(std::vector<uint32_t> dependencies = {}, uint32_t gpu_num = 0) {
    return StampedExecutionStage::dependencyBarrier(gpu_num, std::move(dependencies));
}

TEST(StampedExecutionPlanScheduler, LinearChainStaysEntirelyOnCallerLane) {
    std::vector<StampedExecutionStage> stages;
    stages.push_back(barrier());
    stages.push_back(barrier({0}));
    stages.push_back(barrier({1}));
    stages.push_back(barrier({2}));

    const detail::StampedExecutionSchedule schedule = detail::buildStampedExecutionSchedule(stages, 0);

    EXPECT_EQ(schedule.stage_lane_indices, (std::vector<uint32_t>{0, 0, 0, 0}));
    EXPECT_EQ(schedule.lane_gpu_nums, (std::vector<uint32_t>{0}));
    EXPECT_FALSE(schedule.needs_caller_ready_event);
    EXPECT_EQ(schedule.stage_needs_completion_event, (std::vector<bool>{false, false, false, false}));
}

TEST(StampedExecutionPlanScheduler, ForkCreatesOneHelperLaneAndJoinReturnsToCallerLane) {
    std::vector<StampedExecutionStage> stages;
    stages.push_back(barrier());       // 0: fork source
    stages.push_back(barrier({0}));    // 1: caller-stream branch
    stages.push_back(barrier({0}));    // 2: parallel helper branch
    stages.push_back(barrier({1, 2})); // 3: join
    stages.push_back(barrier({3}));    // 4: linear continuation

    const detail::StampedExecutionSchedule schedule = detail::buildStampedExecutionSchedule(stages, 0);

    EXPECT_EQ(schedule.stage_lane_indices, (std::vector<uint32_t>{0, 0, 1, 0, 0}));
    EXPECT_EQ(schedule.lane_gpu_nums, (std::vector<uint32_t>{0, 0}));
    EXPECT_FALSE(schedule.needs_caller_ready_event);
    EXPECT_EQ(schedule.stage_needs_completion_event, (std::vector<bool>{true, false, true, false, false}));
}

TEST(StampedExecutionPlanScheduler, IndependentRootsUseOneCallerReadyEventAndOneCrossStreamJoinEvent) {
    std::vector<StampedExecutionStage> stages;
    stages.push_back(barrier());       // 0: caller-stream root
    stages.push_back(barrier());       // 1: independent helper root
    stages.push_back(barrier({0, 1})); // 2: join onto caller lane
    stages.push_back(barrier({2}));    // 3: linear continuation

    const detail::StampedExecutionSchedule schedule = detail::buildStampedExecutionSchedule(stages, 0);

    EXPECT_EQ(schedule.stage_lane_indices, (std::vector<uint32_t>{0, 1, 0, 0}));
    EXPECT_EQ(schedule.lane_gpu_nums, (std::vector<uint32_t>{0, 0}));
    EXPECT_TRUE(schedule.needs_caller_ready_event);
    EXPECT_EQ(schedule.stage_needs_completion_event, (std::vector<bool>{false, true, false, false}));
}

TEST(StampedExecutionPlanScheduler, NestedForksOnlyCreateLanesForParallelBranches) {
    std::vector<StampedExecutionStage> stages;
    stages.push_back(barrier());       // 0
    stages.push_back(barrier({0}));    // 1: first branch, caller lane
    stages.push_back(barrier({0}));    // 2: second branch, helper lane 1
    stages.push_back(barrier({1}));    // 3: continuation of stage 1
    stages.push_back(barrier({1}));    // 4: fork from stage 1, helper lane 2
    stages.push_back(barrier({2}));    // 5: continuation of stage 2 on helper lane 1
    stages.push_back(barrier({3, 4})); // 6: join first nested fork onto caller lane
    stages.push_back(barrier({5, 6})); // 7: final join onto caller lane

    const detail::StampedExecutionSchedule schedule = detail::buildStampedExecutionSchedule(stages, 0);

    EXPECT_EQ(schedule.stage_lane_indices, (std::vector<uint32_t>{0, 0, 1, 0, 2, 1, 0, 0}));
    EXPECT_EQ(schedule.lane_gpu_nums, (std::vector<uint32_t>{0, 0, 0}));
}

// A mean metric's plan: values, their sum, the sum of the valid values on a helper lane, the division. A kernel of the first
// two that were left until the division's turn would start only after the third.
TEST(StampedExecutionPlanScheduler, KnowsWhetherAReaderWaitsForWorkBesideAStage) {
    std::vector<StampedExecutionStage> mean;
    mean.push_back(barrier());       // 0: values
    mean.push_back(barrier({0}));    // 1: their sum
    mean.push_back(barrier());       // 2: the other sum
    mean.push_back(barrier({1, 2})); // 3: the division
    mean.push_back(barrier({3}));    // 4: what reads that, through the division
    const auto waits = [](const std::vector<StampedExecutionStage>& stages, size_t stage, size_t reader, bool in_order = false) {
        return detail::readerWaitsForWorkBeside(stages, detail::buildStampedExecutionSchedule(stages, 0, in_order), stage, reader);
    };
    EXPECT_TRUE(waits(mean, 1, 3));
    EXPECT_TRUE(waits(mean, 1, 4));
    EXPECT_FALSE(waits(mean, 1, 3, /*in_order=*/true));

    std::vector<StampedExecutionStage> chain;
    chain.push_back(barrier());
    chain.push_back(barrier({0}));
    chain.push_back(barrier({1}));
    EXPECT_FALSE(waits(chain, 1, 2));

    // What the sum waits for itself is no reason, on whichever lane.
    std::vector<StampedExecutionStage> joined;
    joined.push_back(barrier());          // 0
    joined.push_back(barrier());          // 1: a helper lane's
    joined.push_back(barrier({0, 1}));    // 2: the sum
    joined.push_back(barrier({1, 2}));    // 3: its reader
    EXPECT_NE(detail::buildStampedExecutionSchedule(joined, 0).stage_lane_indices[1], 0u);
    EXPECT_FALSE(waits(joined, 2, 3));
}

// In order (StampedExecutionPlan::runStagesInOrder): the same forks on the caller's lane alone, one after another, with
// no events; a plan with a stage on another GPU keeps its lanes; and the order is still checked.
TEST(StampedExecutionPlanScheduler, InOrderPutsEveryStageOnTheCallerLane) {
    std::vector<StampedExecutionStage> stages;
    stages.push_back(barrier());       // 0
    stages.push_back(barrier({0}));    // 1
    stages.push_back(barrier({0}));    // 2: a helper lane's when not in order
    stages.push_back(barrier());       // 3: an independent root, the same
    stages.push_back(barrier({1, 2, 3}));
    const detail::StampedExecutionSchedule laned = detail::buildStampedExecutionSchedule(stages, 0);
    EXPECT_GT(laned.lane_gpu_nums.size(), 1u);

    const detail::StampedExecutionSchedule schedule = detail::buildStampedExecutionSchedule(stages, 0, /*in_order=*/true);
    EXPECT_EQ(schedule.stage_lane_indices, (std::vector<uint32_t>{0, 0, 0, 0, 0}));
    EXPECT_EQ(schedule.lane_gpu_nums, (std::vector<uint32_t>{0}));
    EXPECT_FALSE(schedule.needs_caller_ready_event);
    EXPECT_EQ(schedule.stage_needs_completion_event, (std::vector<bool>(5, false)));
    EXPECT_EQ(schedule.stage_has_downstream_dependency, (std::vector<bool>{true, true, true, true, false}));

    std::vector<StampedExecutionStage> across;
    across.push_back(barrier());
    across.push_back(barrier({0}, 1));
    across.push_back(barrier({1}));
    const detail::StampedExecutionSchedule acrossInOrder = detail::buildStampedExecutionSchedule(across, 0, /*in_order=*/true);
    const detail::StampedExecutionSchedule acrossLaned = detail::buildStampedExecutionSchedule(across, 0);
    EXPECT_EQ(acrossInOrder.stage_lane_indices, acrossLaned.stage_lane_indices);
    EXPECT_EQ(acrossInOrder.lane_gpu_nums, acrossLaned.lane_gpu_nums);

    std::vector<StampedExecutionStage> backwards;
    backwards.push_back(barrier({1}));
    backwards.push_back(barrier());
    EXPECT_THROW((void)detail::buildStampedExecutionSchedule(backwards, 0, /*in_order=*/true), std::runtime_error);
}

TEST(StampedExecutionPlanScheduler, RejectsNonTopologicalDependencies) {
    std::vector<StampedExecutionStage> stages;
    stages.push_back(barrier({1}));
    stages.push_back(barrier());

    EXPECT_THROW((void)detail::buildStampedExecutionSchedule(stages, 0), std::runtime_error);
}

TEST(StampedExecutionPlanScheduler, RepeatedForkJoinSubmissionReusesEventsWithoutSynchronizingBetweenRuns) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device is required for stamped execution scheduler runtime test.";
    }

    Stream stream(0);
    std::vector<StampedExecutionStage> stages;
    stages.push_back(barrier());
    stages.push_back(barrier({0}));
    stages.push_back(barrier({0}));
    stages.push_back(barrier({1, 2}));

    StampedExecutionPlan plan(std::move(stages), {}, stream);
    for (uint32_t iteration = 0; iteration < 128; ++iteration) {
        plan.runOn(stream);
    }
    stream.synchronize();

    // And in order from then on.
    EXPECT_FALSE(plan.runsInOrder());
    plan.runStagesInOrder();
    EXPECT_TRUE(plan.runsInOrder());
    EXPECT_EQ(plan.stageLaneIndices(), (std::vector<uint32_t>{0, 0, 0, 0}));
    for (uint32_t iteration = 0; iteration < 16; ++iteration) {
        plan.runOn(stream);
    }
    stream.synchronize();
}

}  // namespace
