#pragma once

// THOR_RAGGED_POISON_TAILS: a checking tool for the ragged contract (RaggedTensor.h): values past a ragged tensor's
// active prefix are undefined, and whatever reads past them zeroes what it reads first. With the variable set, bytes
// the contract leaves undefined are filled with all-ones (NaN in every floating-point format) before anything reads
// them, so a read that relied on what happened to be there shows up as NaN:
//   - a ragged NetworkInput's values past the batch's active values, after each copy in;
//   - a stamped plan's temporaries in its stream's arena (PlanTemporaryArena.h), before each run;
//   - the outputs a stamped plan allocates for fused stages bounded by a ragged runtime extent (which write the active
//     values and leave the rest), before each run;
//   - with "2" only: caller-provided outputs of such stages, past the partition's active values, before each run.
//     Tests that check those bytes are kept (a stronger promise than the contract) fail under "2" by design.
//
// Values: unset, empty or "0": off. "1": floating-point tensors only. "2": as "1", and caller-provided outputs' tails.
// "all": as "1" for every dtype, integers too (an integer tail then reads as -1 or the type's largest value, so a
// consumer that reads indices past the active values may fault instead of computing NaN). When the variable turns the
// mode on, the process says so once on stderr.
//
// Like THOR_BACKWARD_POOL_POISON it detects; it does not prove a run is free of such reads. It costs a memset per
// filled tensor per run.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "DeepLearning/Implementation/Tensor/DataType.h"

namespace ThorImplementation {

enum class RaggedTailPoison : int8_t { Off = 0, FloatingPoint = 1, EveryDataType = 2, FloatingPointAndCallerOutputs = 3 };

namespace detail {
// -1: no override (the environment decides).
inline std::atomic<int>& raggedTailPoisonOverride() {
    static std::atomic<int> override_mode{-1};
    return override_mode;
}
}  // namespace detail

[[nodiscard]] inline RaggedTailPoison raggedTailPoisonFromEnvironment() {
    const char* value = std::getenv("THOR_RAGGED_POISON_TAILS");
    if (value == nullptr || value[0] == '\0') return RaggedTailPoison::Off;
    const std::string text(value);
    if (text == "0") return RaggedTailPoison::Off;
    if (text == "all") return RaggedTailPoison::EveryDataType;
    if (text == "2") return RaggedTailPoison::FloatingPointAndCallerOutputs;
    return RaggedTailPoison::FloatingPoint;
}

[[nodiscard]] inline const char* raggedTailPoisonDescription(RaggedTailPoison mode) {
    switch (mode) {
        case RaggedTailPoison::Off:
            return "off";
        case RaggedTailPoison::FloatingPoint:
            return "floating-point tails";
        case RaggedTailPoison::EveryDataType:
            return "tails of every dtype";
        case RaggedTailPoison::FloatingPointAndCallerOutputs:
            return "floating-point tails, caller-provided outputs included";
    }
    return "unknown";
}

[[nodiscard]] inline RaggedTailPoison raggedTailPoison() {
    const int override_mode = detail::raggedTailPoisonOverride().load(std::memory_order_relaxed);
    if (override_mode >= 0) return static_cast<RaggedTailPoison>(override_mode);
    static const RaggedTailPoison from_environment = [] {
        const RaggedTailPoison mode = raggedTailPoisonFromEnvironment();
        if (mode != RaggedTailPoison::Off) {
            std::fprintf(stderr, "Thor: THOR_RAGGED_POISON_TAILS is on (%s): undefined ragged bytes are filled with NaN.\n",
                         raggedTailPoisonDescription(mode));
        }
        return mode;
    }();
    return from_environment;
}

// Whether the poison mode fills a tensor of `dtype`.
[[nodiscard]] inline bool raggedTailPoisonCovers(DataType dtype) {
    switch (raggedTailPoison()) {
        case RaggedTailPoison::Off:
            return false;
        case RaggedTailPoison::EveryDataType:
            return true;
        case RaggedTailPoison::FloatingPoint:
        case RaggedTailPoison::FloatingPointAndCallerOutputs:
            break;
    }
    switch (dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
        case DataType::FP64:
            return true;
        default:
            return false;
    }
}

// Whether the poison mode also fills caller-provided outputs past their active values ("2").
[[nodiscard]] inline bool raggedTailPoisonCoversCallerOutputs(DataType dtype) {
    return raggedTailPoison() == RaggedTailPoison::FloatingPointAndCallerOutputs && raggedTailPoisonCovers(dtype);
}

// For tests: sets the mode while alive, whatever the environment says, and restores the previous override after.
// Plans read the mode when they are stamped (which tensors to fill), NetworkInputs when they copy a batch in.
class ScopedRaggedTailPoisonForTest {
   public:
    explicit ScopedRaggedTailPoisonForTest(RaggedTailPoison mode)
        : previous(detail::raggedTailPoisonOverride().exchange(static_cast<int>(mode))) {}
    ~ScopedRaggedTailPoisonForTest() { detail::raggedTailPoisonOverride().store(previous); }
    ScopedRaggedTailPoisonForTest(const ScopedRaggedTailPoisonForTest&) = delete;
    ScopedRaggedTailPoisonForTest& operator=(const ScopedRaggedTailPoisonForTest&) = delete;

   private:
    int previous;
};

}  // namespace ThorImplementation
