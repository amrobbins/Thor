#pragma once

// The kernel stitcher's text side: kernels described so that they can be joined, and the joining of a sequence of them
// into one kernel's source. It knows no operation: what an add, an activation or a convolution is, only its author
// knows. The other side (StitchedKernels.h) compiles what is made here, times it and launches it.
// Design and measurements: plans/Thor_Fusion_Sockets_Design_2026-12-22.md. Text only: no CUDA here.
//
// A kernel says, port by port, how it touches a tensor:
//   Elementwise   each element of that tensor once. Two kernels fuse across a tensor that is an elementwise output of
//                 the first and an elementwise input of the second. A kernel's input and output may have different
//                 elements (a reduction's do): what must agree is the one tensor between them.
//   Channel       one value a channel of the kernel's elementwise tensors (a bias, a scale)
//   Row           one value a row of them, of a kernel that runs in any loop: with n elements to a value, element i's is
//                 i / n (a batch's validity, one value an example)
//   Other         anything else: a window, a filter
//
// And it either has a loop of its own or runs in any.
//
// A kernel with its own loop (a convolution) gives the whole body of its function, with marks (Marks, below) where it
// loads and stores its elementwise tensors and where other kernels may do theirs. Alone, a mark is the plain load or
// store. A loop says at each mark which elements a thread holds there: `elements_per_slot` adjacent ones from an
// index. A thread may hold several such slots a step, wherever they are in the tensor.
//
// A kernel its author wrote in CUDA, in a file of its own (AnnotatedKernels.h), is such a kernel too: its marks are lines of
// its text that are comments (Annotations, below), and alone it is that text without them, not a character of it changed.
// What was measured of it so stays what runs.
//
// A kernel that runs in any loop gives `value`, its text for one element, in which
//   {name}      is the port's value at the element: an input's (an FP32 value), or an output's to assign (a float). A
//               Channel input's is the element's channel's, a Row input's its row's
//   {j}         is a suffix that keeps the text's own locals apart
//
// Any kernel may opt out (KernelSource::opted_out): it is then never one kernel with another, whatever its ports say.
//
// What is loaded for the kernels that join a loop is loaded at the loop's `early` marks, before the loop's own
// arithmetic, and held as it was loaded. Loaded where it is used it made 11 of 15 fused convolutions slower than not
// fusing (up to 2.2 times; zip 2409's run): the compiler cannot move a load above a store that may overlap it, so
// every element then waited for its own load.
//
// Between fused kernels a value stays FP32: it is not rounded to the tensor's dtype.

#include "DeepLearning/Implementation/Tensor/DataType.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace ThorImplementation::KernelStitcher {

enum class PortAccess { Elementwise, Channel, Other, Row };

struct KernelPort {
    std::string name;    // in the kernel's text
    std::string tensor;  // which tensor it is: ports of one sequence that name the same tensor are connected
    DataType dtype = DataType::FP32;  // FP32, FP16 or BF16
    PortAccess access = PortAccess::Elementwise;
    uint64_t elements = 0;  // the tensor's
    uint32_t alignment_bytes = 0;  // Other: what the kernel's loads need the tensor aligned to (0: an element)

    bool operator==(const KernelPort&) const = default;
};

struct KernelScalar {
    std::string type, name;  // a parameter by value: its C++ type and its name in the body

    bool operator==(const KernelScalar&) const = default;
};

// A parameter of a function its author wrote: "const float* __restrict__", "scale".
struct KernelParameter {
    std::string type, name;
    std::vector<KernelParameter> members;  // of a struct passed by value, in order, each a pointer or a scalar

    bool operator==(const KernelParameter&) const = default;
};

struct KernelSource {
    std::string label;  // names the kernel in what is made of it (an identifier: a profiler shows it)
    std::vector<KernelPort> inputs, outputs;
    // The channels of its elementwise tensors: element i is of channel i % channels. 0 where it does not matter.
    uint64_t channels = 0;

    // With its own loop.
    std::string body;                   // the function's, between its braces; ports and scalars by their names
    std::vector<KernelScalar> scalars;  // after the tensors, in this order
    uint32_t block_threads = 0;
    uint32_t elements_per_slot = 1;  // 1, 2, 4 or 8; at most 16 bytes of any elementwise port
    // Of a loop that takes slots of any size up to this many elements (1, 2, 4 or 8), where it is more than elements_per_slot:
    // its annotated text has them as THOR_STITCH_SLOT, 1 where nothing defines it. Where kernels before it make its input, a
    // slot is then 4 bytes of the narrowest tensor these load or store, or less where the rows or channels are no multiple.
    // (Reducers, measured at 4096 x 4096 and 8192 x 8192 on an RTX 5090: plans/Thor_Reducer_Fusion_Log2_2026-12-24.md.)
    uint32_t widest_slot = 0;

    // Of a kernel whose body has annotations, the rest of the function as its author wrote it (annotatedKernel gives these
    // and the body).
    std::string prelude;                      // at file scope before it: what it calls, its template arguments
    std::string attributes;                   // before its name: __launch_bounds__(256)
    // In order: each the name of a port or of a scalar, and of each there is one. Of a struct its members are.
    std::vector<KernelParameter> parameters;
    // Its pointers are __restrict__: none of its outputs, nor of a kernel fused with it, may share memory with an input.
    bool separate_memory = false;

    // In any loop.
    std::string value;

    // Fusing may slow it by a lot (a kernel tuned to its registers). A fused kernel with it is timed, as the compiler
    // makes it and held to the most registers that keep its own blocks an SM, against not fusing it (StitchedKernels.h).
    bool sensitive = false;
    // The most registers a thread may hold, alone or fused, where the kernel states it; it is then always held to it.
    // 0: the limit above, found when it is compiled alone.
    uint32_t register_limit = 0;
    // Its text is right only where a kernel before it makes its elementwise input: it is never run by itself. (An FP32
    // reducer, given for a BF16 tensor that is then no tensor.)
    bool only_fused = false;
    // Never fused: it is run by itself, however well it would fit. For a kernel whose kind has opted in and which should
    // not be (every emitted expression's has: Outputs::withoutKernelFusion sets this for one).
    bool opted_out = false;

    [[nodiscard]] bool ownsLoop() const { return !body.empty(); }
    bool operator==(const KernelSource&) const = default;
};

// The marks of a body, each a line of its own. `index`: the first element of a slot, in the elementwise tensors; the
// slot's elements are elements_per_slot adjacent ones from it. A step's slots are numbered from 0.
namespace Marks {
// Once, where the thread's first channel is known and before the loop: a thread's elements are of the same channels at
// every step, those of a slot from this one.
[[nodiscard]] std::string setup(const std::string& channel);
// Where a step loads other kernels' elements of a slot: before the step's arithmetic, in a scope that holds the slot's
// load or store. guard: whether the thread has the slot (empty: always).
[[nodiscard]] std::string early(uint32_t slot, const std::string& guard, const std::string& index);
// Loads a slot of an elementwise input into the FP32 variables `values`, declared before. Under the caller's guard.
[[nodiscard]] std::string load(const std::string& port, uint32_t slot, const std::string& index, const std::vector<std::string>& values);
// Stores a slot of an elementwise output from FP32 values. Under the caller's guard.
[[nodiscard]] std::string store(const std::string& port, uint32_t slot, const std::string& index, const std::vector<std::string>& values);
}  // namespace Marks

// Annotations: the marks of a body that is given as its author wrote it. Each is a comment on a line of its own, its fields
// apart by " ;; ". An index is a slot's first element in the elementwise tensors, a channel that element's channel; both are
// expressions of the text around them. A slot's marks are in one scope of the text, and scopes with the same slot do not nest.
//   //@stitch early ;; <index> ;; <channel>
//       Where the operands of the kernels that run after this one are loaded: once the thread is known to have the slot.
//   //@stitch load ;; <input> ;; <index> ;; <channel> ;; <packet>
//       <lines>
//   //@stitch end
//       The lines load a slot of an elementwise input, as it is stored, into <packet>, a variable of a slot's bytes. Where a
//       kernel before this one makes the input, the lines are left out and what it makes is put there instead, rounded to
//       the input's dtype as it would have been in memory.
//   //@stitch store ;; <output> ;; <index> ;; <values>
//       <lines>
//   //@stitch end
//       The lines store a slot of an elementwise output, from <values>: one FP32 variable, or <array>[*] for an array of a
//       slot's elements. The kernels after this one run on those values before the lines, which are left out where nothing
//       outside the fused kernel reads the output.
// A loop that loads several slots before it uses the first has three annotations in place of load's one, so that what makes
// the input loads its operands where the loop loads (they are then all under way at once) and computes where the loop uses:
// computed at the load, reductions took up to 1.5 times as long, and 4.3 times with a value a row (RTX 5090; log 2 above).
//   //@stitch hold ;; <input> ;; <slots>
//       <lines>
//   //@stitch end
//       The lines declare what holds <slots> slots of the input (a constant), in a scope that has the two below.
//   //@stitch fetch ;; <input> ;; <which> ;; <guard> ;; <index>
//       <lines>
//   //@stitch end
//       The lines load the slot at <index> as the <which>-th, where <guard> says the thread has it.
//   //@stitch use ;; <input> ;; <which> ;; <index> ;; <values>
//       <lines>
//   //@stitch end
//       The lines give the <which>-th slot's FP32 values, where the thread has it, to <values>: one variable, or an
//       expression with * for the element of the slot. The input stays FP32 where it is made: it is not rounded.
// An input a kernel has no load annotation for is a port of access Other; so is one that has it, in a form of the kernel that
// reads it several times. The lines then stay.
inline constexpr const char* kAnnotation = "//@stitch";

// The loop of kernels none of which has one, as Thor's flat expression kernels have it: a thread takes one slot. Blocks of
// this many threads.
inline constexpr uint32_t kStandardLoopThreads = 256;

struct StitchedKernel {
    struct Argument {
        bool is_scalar = false;
        std::string name;  // the tensor's, or the scalar's
        // A tensor's: what the launch checks it against.
        DataType dtype = DataType::FP32;
        uint64_t elements = 0;
        uint32_t alignment_bytes = 0;
        bool written = false;
        // A member of the author's struct whose tensor the function no longer takes: null.
        bool absent = false;
        // Neighbours of one number are the members of one struct, a parameter by value; -1: a parameter of its own.
        int of_struct = -1;
    };
    std::string name, source;
    std::vector<Argument> arguments;  // the function's, in order
    uint32_t block_threads = 0;
    uint32_t elements_per_slot = 1;
    // The loop: the kernel of the group that owns it, or -1 and the standard one, whose one scalar is its slots (unsigned
    // long long).
    int owner = -1;
    uint64_t elements = 0;  // of the elementwise tensors
    uint64_t channels = 0;
};

// One kernel of a group: its kernels in the order they would run alone. `stored`: the tensors made in the group that
// something outside it reads (another kernel, the caller). An elementwise tensor made and read in the group and not in
// `stored` is not stored and is no argument. Throws std::invalid_argument for a group that does not fit (whyNotFused).
[[nodiscard]] StitchedKernel stitch(const std::vector<KernelSource>& group, const std::set<std::string>& stored);

// Why `next`, which runs after the kernels of `group`, cannot be one kernel with them; empty where it can.
[[nodiscard]] std::string whyNotFused(const std::vector<KernelSource>& group, const KernelSource& next);

// The ways a sequence may be run, as groups of neighbours (indexes into it), each group one kernel.
//   Separate         every kernel by itself
//   SensitiveAlone   the sensitive ones by themselves, and the others fused where they fit
//   Fused            fused where they fit
// A kernel joins the group before it where whyNotFused has no reason against it.
enum class Grouping { Fused, SensitiveAlone, Separate };
using Groups = std::vector<std::vector<size_t>>;
[[nodiscard]] Groups groupSequence(const std::vector<KernelSource>& sequence, Grouping grouping);

// Throws std::invalid_argument for a sequence that is not one: a tensor made twice, read before it is made, or of
// different dtypes or sizes at its ports; a kernel of neither form or of both.
void validateSequence(const std::vector<KernelSource>& sequence);

}  // namespace ThorImplementation::KernelStitcher
