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
struct FusableKernel {
    KernelStitcher::KernelSource source;
    // Of a kernel with its own loop (the standard loop has its own): its launch, given the compiled kernel (how many
    // blocks of it the device holds at once).
    std::function<FusableLaunch(const DirectConv1dKernel& compiled)> launch;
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
    class Bound {
       public:
        // Throws std::invalid_argument for a tensor missing, short, misaligned or of another dtype.
        Bound(const std::vector<Kernel>& kernels, const std::unordered_map<std::string, Tensor>& tensors, int device_num);
        void run(Stream& stream) const;  // queues the kernels, in order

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

   private:
    std::vector<Kernel> kernels_;
    std::vector<Unit> units_;
    std::unordered_map<std::string, TensorNeed> tensors_;
};

// A contest's result is kept for the life of the process, by the kernels and their tensors' sizes: where the same ones come
// again (a network's equal blocks, the same network placed again) nothing is timed and only the chosen kernels are
// compiled. Not kept on disk, as no result of Thor's contests is.
// Contests timed in this process, and forgetting their results.
[[nodiscard]] uint64_t stitchedKernelContestsTimed();
void clearStitchedKernelContestsForTests();

}  // namespace ThorImplementation
