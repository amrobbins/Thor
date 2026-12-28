#pragma once

// Several separate runs of reduced axes in one pass, as the dense planner has it: which problems one pass covers, where it is
// the faster way, and the pass. Host only; the kernel is JoinedReduction.h's.
//
// The reducer's families reduce one run a pass and write FP32 between passes, so a sum over the 2s of [N, H, 2, W, 2, C] moves
// 1.3 to 3.9 times the bytes of its input and output. A joined pass reads the input once and writes the output once
// (plans/Thor_Joined_Reduction_Scope_2026-12-25.md).

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/TensorOperations/Reduction/Planner/DenseReductionPlanning.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation::ReductionInternal::Joined {

class JoinedReductionKernel;

inline constexpr size_t kMostRuns = 3;
// Of the factors' product: what the kernel is compiled for at all.
inline constexpr uint64_t kMostFactor = 4096;
// Slots of the input that a thread has in flight; it takes the factors' product in steps of as many.
inline constexpr uint64_t kMostAhead = 8;
// Of a slot, of either tensor.
inline constexpr uint32_t kSlotBytes = 16;

// [kept[0], reduced[0], kept[1], reduced[1], kept[2], reduced[2], inner] reduced to [kept[0], kept[1], kept[2], inner].
// Fewer runs are the last ones; what is not there is 1 long.
struct JoinedShape {
    std::array<uint64_t, kMostRuns> kept{1, 1, 1};
    std::array<uint32_t, kMostRuns> reduced{1, 1, 1};
    uint64_t inner = 1;

    [[nodiscard]] uint64_t factor() const { return uint64_t{reduced[0]} * reduced[1] * reduced[2]; }
    [[nodiscard]] uint64_t outputElements() const { return kept[0] * kept[1] * kept[2] * inner; }
    [[nodiscard]] uint64_t inputElements() const { return outputElements() * factor(); }
    bool operator==(const JoinedShape&) const = default;
};

// Why one joined pass does not reduce every run of the problem; empty where it does.
[[nodiscard]] std::string whyNotJoined(const DenseReductionProblem& problem);
// The pass that does. Throws std::invalid_argument where there is none.
[[nodiscard]] JoinedShape joinedShapeOf(const DenseReductionProblem& problem);

// Where a joined pass is taken instead of a pass a run, of `moved_bytes` of input and output and `intermediate_bytes` that the
// first of the passes would write for the next. A thread takes its factors' product in steps of kMostAhead slots. Measured
// (RTX 5090, 108 cases over factors, last axes, sizes, few outputs, dtypes and alignments; patch 2542's run): the rules take
// every case it wins by 5% or more, 1.03 to 6.6 times as fast, and none that it loses by more than 1%.
//   kLeastSaved       The tensor between is at least a twentieth of what is moved. Below that there is nothing to save, and
//                     over large factors a thread's steps cost more: 0.90 to 1.03 times.
//   kLeastStepBytes   Of three steps or more, each after the first moves at least 2 MiB: with few outputs there are too few
//                     threads to have the memory's bandwidth in flight, and a step takes about a microsecond whatever it
//                     moves. At 1 MB a step it ran at 0.80 of the passes' speed, at 0.13 to 0.26 MB at 0.1 to 0.2.
//   kLeastBytes       A pass of one or two steps is a launch where the others are two or three: from 0.2 to 2 MB it takes 1.8
//                     to 2.5 us, or 2.9 to 4.0 of two steps, where they take 4.1 to 4.3. Below 128 KiB both are launches and
//                     little else, and a kernel is not compiled for the difference.
inline constexpr uint64_t kLeastSaved = 20;
inline constexpr uint64_t kLeastStepBytes = uint64_t{2} << 20;
inline constexpr uint64_t kLeastBytes = uint64_t{128} << 10;
[[nodiscard]] constexpr bool joinedIsFaster(uint64_t factor, uint64_t moved_bytes, uint64_t intermediate_bytes) {
    const uint64_t later_steps = factor == 0 ? 0 : (factor - 1) / kMostAhead;
    return moved_bytes >= kLeastBytes && intermediate_bytes >= moved_bytes / kLeastSaved && (later_steps <= 1 || moved_bytes >= later_steps * kLeastStepBytes);
}

// A sum over a middle run, [outer, rows, inner] to [outer, inner], as it is fused with what makes its input: a joined pass adds
// up `at_once` rows into each row of FP32 partials, [outer * shards, inner], and the reducer's own passes add up the shards. By
// itself the sum runs as the planner has it; the reducer's precompiled kernels are not fused.
struct RowsInShards {
    JoinedShape pass;  // reduced[2] is at_once
    uint64_t outer = 1, shards = 1;

    [[nodiscard]] uint64_t partialElements() const { return outer * shards * pass.inner; }
    bool operator==(const RowsInShards&) const = default;
};
// The most rows at once, a divisor of `rows`, that leave a thread enough others beside it: a block of threads or more a
// multiprocessor, and 2 MiB a step (kLeastStepBytes). Nothing where that is under kLeastRowsAtOnce, for the partials are then
// more than an eighth of a BF16 input, or where one shard would do. `slot`: the pass's (joinedSlotElements).
inline constexpr uint64_t kLeastRowsAtOnce = 16;
[[nodiscard]] std::optional<RowsInShards> rowsInShards(uint64_t outer, uint64_t rows, uint64_t inner, DataType input_dtype, uint32_t slot, uint32_t multiprocessors);

// The pass. The planner makes it without a kernel; it is compiled where the plan is stamped (DensePhysicalPassExecution.cpp).
struct JoinedPhysicalPlan final : DenseReductionPhysicalPlan {
    JoinedShape shape;
    DataType input_dtype = DataType::FP32, output_dtype = DataType::FP32;
    std::vector<uint64_t> input_dimensions;  // the current run extents
    std::vector<uint32_t> reduction_axes;    // those reduced, all of them
    std::shared_ptr<const JoinedReductionKernel> kernel;

    [[nodiscard]] std::string name() const;  // joined:2x2
};

// The joined pass over every reduced run of the problem, where there are two or more, it covers them and it is the faster way.
// `intermediate_bytes`: what the best single pass would leave.
[[nodiscard]] std::optional<DenseReductionCandidate> proposeJoinedPass(const DenseReductionProblem& problem, DataType input_dtype, uint64_t intermediate_bytes);

}  // namespace ThorImplementation::ReductionInternal::Joined
