#pragma once

// The kernel stitcher's device side: a sequence of fusable kernels (KernelStitcher.h) made into the kernels that run it
// fastest, and their launch.
//
// Kernels that fit are fused. Where a fused kernel would hold a sensitive one (KernelSource::sensitive: a convolution),
// it is timed, always, against the other ways to run the same kernels, and the fastest is kept (the owner's decision,
// 22 Dec 2026: their performance is too important, and the compiler too hard to predict, for a rule):
//   nothing fused | the sensitive kernels alone and the others fused | everything fused | everything fused, at the limit
// Within 3% of the fastest the way with the fewest kernels is taken (the owner's decision, 22 Dec 2026): so near, runs
// differ in which is first.
// A timed run finds its operands where the network has them (the owner's decision, 22 Dec 2026): LastUses says how much
// other memory the network uses between the last use of each and the sequence, and the contest does the same. With all but
// the first operand out of the cache, as it was through zip 2427, [conv7x7 add relu] fused and with the convolution alone
// were within 1% of each other, where the network took 520 us with the one and 611 with the other (zips 2420 and 2421).
// Kernels fused with no sensitive one among them are not timed.
//
// The limit is the most registers that keep the blocks an SM the sensitive kernel has alone. In the measured convolutions
// (zips 2409 and 2411, RTX 5090) losing blocks cost 3 to 20%, and a little of the kernel in the stack instead was the
// faster in 7 of 9 pairs. Given a limit the compiler writes another kernel of the same text even where it does not reach
// it, from 4% slower to 4% faster: so both are timed. Where the kernel states a limit of its own, that is the one link.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/KernelStitcher.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace ThorImplementation {

struct FusableLaunch {
    uint64_t blocks = 0;  // the grid: blocks x lines x layers
    uint64_t lines = 1;
    uint64_t layers = 1;
    // A value of a scalar; a pointer is one that is not there (null): an optional tensor its author's kernel takes.
    using Scalar = std::variant<unsigned int, unsigned long long, float, bool, const void*>;
    std::vector<Scalar> scalars;  // KernelSource::scalars' values, in the order of the function's parameters
};
struct PointwiseValues;  // FusableKernels.h
struct FusableKernel {
    KernelStitcher::KernelSource source;
    // Of a kernel with its own loop (the standard loop has its own): its launch, given the compiled kernel (how many
    // blocks of it the device holds at once).
    std::function<FusableLaunch(const DirectConv1dKernel& compiled)> launch;
    std::shared_ptr<const PointwiseValues> values;  // of an emitted pointwise kernel (fusablePointwise); null for any other
};

// Kernels on their tensors, ready to be queued in place of stages of a plan (PlanFusion).
class FusedLaunch {
   public:
    FusedLaunch() = default;
    FusedLaunch(FusedLaunch&&) = default;
    FusedLaunch& operator=(FusedLaunch&&) = default;
    virtual ~FusedLaunch() = default;
    virtual void run(Stream& stream) const = 0;  // queues them, in order
};

class StitchedKernels {
   public:
    static constexpr double kFewerKernelsTolerance = 0.03;

    // By an input's name, the bytes of other memory that kernels use between its last use and the sequence: 0 where it has
    // just been written. An input that is not there is out of the cache, as is one twice the L2 or more back. Contests tell
    // them apart to an eighth of the L2, so that equal groups of a network are timed once.
    using LastUses = std::map<std::string, uint64_t>;

    struct TensorNeed {
        DataType dtype = DataType::FP32;
        uint64_t elements = 0;
        uint32_t alignment_bytes = 0;
        bool written = false;
    };
    // One way to run some of the sequence, as it was timed.
    struct Timed {
        KernelStitcher::Grouping grouping = KernelStitcher::Grouping::Fused;
        bool at_limit = false;
        double microseconds = 0.0;  // infinity where it does not run, with why
        std::string failure;
        bool chosen = false;
    };
    // A part of the sequence decided by itself: what may be one kernel.
    struct Unit {
        std::vector<std::string> kernels;  // their labels
        std::vector<Timed> timed;          // empty: nothing to decide
        bool cached = false;               // from an earlier contest of the same kernels in this process
    };

    // Compiles the sequence for the stream's device; times what is to be timed on tensors of its own.
    //   stored     the tensors the sequence makes that something outside it reads
    //   last_uses  where a timed run finds the inputs
    // Throws std::invalid_argument for a sequence that is not one (KernelStitcher::validateSequence).
    StitchedKernels(const std::vector<FusableKernel>& sequence, const std::set<std::string>& stored, const LastUses& last_uses, Stream& stream);
    // The sequence in one of its groupings, with no timing (to measure it, and for tests). at_limit: its fused kernels
    // with a sensitive one in them held to the limit; kernels()'s register_limit says where there is one.
    StitchedKernels(const std::vector<FusableKernel>& sequence,
                    const std::set<std::string>& stored,
                    KernelStitcher::Grouping grouping,
                    bool at_limit,
                    Stream& stream);

    // The tensors the chosen kernels take, by name. A tensor made and read inside a fused kernel is not among them.
    [[nodiscard]] const std::unordered_map<std::string, TensorNeed>& tensors() const { return tensors_; }
    // Once: bind, and run what it gives.
    void run(const std::unordered_map<std::string, Tensor>& tensors, Stream& stream) const;

    struct Kernel {
        KernelStitcher::StitchedKernel text;
        DirectConv1dKernel compiled;
        FusableLaunch launch;
        uint32_t register_limit = 0;  // it was linked with (0: none)
    };
    [[nodiscard]] const std::vector<Kernel>& kernels() const { return kernels_; }

    // Kernels with the tensors they run on, both kept: a launch is then the driver's calls and nothing else.
    class Bound final : public FusedLaunch {
       public:
        // Throws std::invalid_argument for a tensor missing, short, misaligned or of another dtype.
        Bound(const std::vector<Kernel>& kernels, const std::unordered_map<std::string, Tensor>& tensors, int device_num);
        void run(Stream& stream) const override;

       private:
        struct Launch {
            std::shared_ptr<const DirectConv1dModule> module;
            CUfunction function = nullptr;
            unsigned int blocks = 0, lines = 1, layers = 1, block_threads = 0;
            std::vector<const void*> pointers;  // the tensor arguments', in order
            std::vector<FusableLaunch::Scalar> scalars;
            std::vector<std::vector<std::byte>> structs;  // the parameters that are structs of these
            std::vector<void*> arguments;                 // into those above: a launch is moved, not copied

            Launch() = default;
            Launch(Launch&&) = default;
            Launch& operator=(Launch&&) = default;
        };
        std::vector<Launch> launches_;
        std::vector<Tensor> tensors_;
    };
    [[nodiscard]] Bound bind(const std::unordered_map<std::string, Tensor>& tensors, int device_num) const { return Bound(kernels_, tensors, device_num); }

    [[nodiscard]] const std::vector<Unit>& units() const { return units_; }

    // Of sequences that compute the same (a fused sum at several shapes), the index of the fastest, each run as one kernel
    // where it fuses, timed as a contest's ways are (on tensors of its own, its inputs where last_uses has them); a tie is
    // the earlier one's. Compiles them at once (DirectKernelsCompiledAhead). Kept for the process by the candidates, as a
    // contest's result is. Throws std::runtime_error where none compiles or runs. `keeps`, where given, holds what it
    // compiled afterwards: the compile cache keeps a kernel only while something uses it, so the chosen sequence's kernels
    // (fused, no register limit, as timed) made while `keeps` lives are not compiled again.
    [[nodiscard]] static size_t fastestOf(const std::vector<std::vector<FusableKernel>>& candidates,
                                          const std::set<std::string>& stored,
                                          const LastUses& last_uses,
                                          Stream& stream,
                                          DirectKernelsCompiledAhead* keeps = nullptr);

    // What the timed constructor of each sequence would compile, compiled ahead on threads and held while this lives
    // (DirectKernelsCompiledAhead): each constructor then finds its kernels compiled. For a pass's groups, which are then
    // made one after another. Of a contest this process has decided, its chosen way's kernels alone. A sequence that is
    // not one is left to its constructor, which says why.
    class CompiledAhead {
       public:
        struct Of {
            const std::vector<FusableKernel>* sequence = nullptr;
            const std::set<std::string>* stored = nullptr;
            const LastUses* last_uses = nullptr;
        };
        CompiledAhead(const std::vector<Of>& sequences, int device_num);
        [[nodiscard]] size_t compiled() const;  // compiled now

       private:
        std::vector<DirectKernelsCompiledAhead> batches_;
    };

   private:
    std::vector<Kernel> kernels_;
    std::vector<Unit> units_;
    std::unordered_map<std::string, TensorNeed> tensors_;
};

// Ways to do the same work, each timed as StitchedKernels times its own: on tensors of the contest's (`needs`, by name), the
// inputs where last_uses has them. For ways that are not all kernels of the stitcher's. The result is kept for the life of the
// process by `key`, which says what the ways are, and where the inputs are.
struct WayToRun {
    // What a run queues on these tensors.
    std::function<std::function<void(Stream&)>(const std::unordered_map<std::string, Tensor>& tensors)> on;
};
struct WayTimed {
    double microseconds = 0.0;  // infinity where it does not run, with why
    std::string failure;
};
[[nodiscard]] std::vector<WayTimed> timeWaysToRun(const std::string& key,
                                                  const std::vector<WayToRun>& ways,
                                                  const std::unordered_map<std::string, StitchedKernels::TensorNeed>& needs,
                                                  const StitchedKernels::LastUses& last_uses,
                                                  Stream& stream);

// A contest's result is kept for the life of the process, by the kernels and their tensors' sizes: where the same ones come
// again (a network's equal blocks, the same network placed again) nothing is timed and only the chosen kernels are
// compiled. Not kept on disk, as no result of Thor's contests is.
// Contests timed in this process, and forgetting their results.
[[nodiscard]] uint64_t stitchedKernelContestsTimed();
void clearStitchedKernelContestsForTests();

}  // namespace ThorImplementation
