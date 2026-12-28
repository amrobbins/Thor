#pragma once

// Thor's direct 1D convolution, compiled and launched (the kernels are described in DirectConv1dSource.h).
// So far: forward and backward, depthwise on packed ragged values, depthwise and grouped on dense [N, C, W]; and the
// fold of a channel-mixing convolution's tap planes on ragged values (RaggedForwardSpec::fold) and its backward, the
// unfold. The
// Convolution1d layer runs depthwise convolutions on them (DirectConv1dStage.h). Kernels of equal source
// on one GPU share one compiled module (directConv1dModulesCompiled counts the compiles).

#include <cuda.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "DeepLearning/Implementation/Tensor/TensorSpan.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1dSource.h"

namespace ThorImplementation {

// How one launch is laid out: lanes of values_per_lane values (ragged) or batch items (dense), laneSlots() threads per
// lane, 256 threads a block.
struct DirectConv1dLaunch {
    uint32_t grid_blocks = 0;
    uint32_t values_per_lane = 0;
    uint64_t lanes = 0;
};

// What tuneBlocksPerSm measured and set.
struct DirectConv1dTuning {
    uint32_t blocks_per_sm = 0;          // the cap left set; 0: none, the kernel runs at its natural occupancy
    uint32_t natural_blocks_per_sm = 0;
    double natural_microseconds = 0.0;   // one run, uncapped
    double microseconds = 0.0;           // one run as left set: natural_microseconds times the confirmed ratio
};

// A compiled direct kernel and what its launches are sized from.
struct DirectConv1dModule;  // a loaded module, shared by the kernels of one source on one GPU

struct DirectConv1dKernel {
    std::shared_ptr<const DirectConv1dModule> module;
    CUfunction function = nullptr;
    uint64_t resident_blocks = 0;  // blocks resident on the device at once: blocks_per_sm x SMs
    uint32_t natural_blocks_per_sm = 0;  // what the kernel's registers and shared memory allow on an SM
    uint32_t blocks_per_sm = 0;          // after a cap (capBlocksPerSm), else the natural count
    uint32_t dynamic_shared_bytes = 0;   // shared memory a launch gives each block to enforce the cap; the kernel does not use it
    uint32_t sm_count = 0;
    uint32_t threads_per_block = 256;  // the block size resident_blocks was asked for
    uint32_t registers_per_thread = 0;  // what the compiled kernel uses
    // What it compiled to before a register trim gave it fewer (THOR_DIRECT_CONV_REGISTER_TRIM); 0: not trimmed.
    uint32_t untrimmed_registers_per_thread = 0;
    // The local memory the compiled kernel gives a thread: what it holds outside its registers (0 for a kernel whose
    // values are all in registers, as the window kernels are written to be).
    uint32_t local_bytes_per_thread = 0;
    double compile_ms = 0.0;  // this kernel's compile, load and occupancy query; a cached module's lookup takes far less
    bool compiled = false;     // false: the module came from the cache
};

// The direct kernels this process has compiled with NVRTC: one per distinct source, GPU and launch shape while a kernel
// using it exists. For tests: equal layers compile once.
[[nodiscard]] uint64_t directConv1dModulesCompiled();

// The register trim (plans/Thor_Convolution_Performance_Log110 to Log112). The blocks of a kernel an SM holds go down
// in steps as its registers go up, and a kernel a few registers past a step runs with the blocks of one many registers
// larger: the FP32 7 tap forward's 3 tap part holds 170 registers and 8 blocks an SM where 168 hold 12, and the forward
// takes 317 us for 256 (zips 2316 and 2317's runs, RTX 5090).
// A kernel compiled with the trim (compileDirectKernel's register_trim: the N-d family's kernels on ragged rows, the
// ones measured; and the dense channels-last forward with the kernels made of its walk, whose 51 tap forward holds 130
// registers where 128 hold a third more strands) that comes to at most `reach` registers above a step is linked a second
// time with the step's registers as the most a thread may hold (EquationCompiler::linkToCubin's max_registers), and the
// second module is the kernel's where directConvRegisterTrimKeeps says so; else the first stays. One more link for each
// kernel tried, at its compile (30 to 45 ms for a 3 tap forward); a kernel further from a step, or one the registers do not
// limit, is linked once.
// THOR_DIRECT_CONV_REGISTER_TRIM=<reach>, 0 ... 16: 0 turns the trim off; not set or empty is the rule's reach, 16.
// Anything else throws std::invalid_argument.
inline constexpr uint32_t kDirectConvRegisterTrimMaxReach = 16;
inline constexpr uint32_t kDirectConvRegisterTrimReach = 16;
[[nodiscard]] inline uint32_t parseDirectConvRegisterTrim(const char* text) {
    if (text == nullptr || text[0] == '\0') return kDirectConvRegisterTrimReach;
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    uint32_t reach = kDirectConvRegisterTrimMaxReach + 1;
    if (digit(text[0]) && text[1] == '\0') reach = static_cast<uint32_t>(text[0] - '0');
    else if (text[0] == '1' && digit(text[1]) && text[2] == '\0') reach = 10U + static_cast<uint32_t>(text[1] - '0');
    if (reach > kDirectConvRegisterTrimMaxReach)
        throw std::invalid_argument(std::string("THOR_DIRECT_CONV_REGISTER_TRIM is 0 ... 16, not \"") + text + "\".");
    return reach;
}
// Whether a second module is the kernel's: the device holds more blocks of it on an SM, and it did not pay for its
// registers in stack. Of the 17 kernels zip 2317's run trimmed at a reach of 16, 16 took 0 or 8 bytes of stack and ran
// as fast or faster (the BF16 backward of 8 a group 7 to 10% faster with 8 bytes); the one that took 72 bytes, the
// FP32 gradient kernel of 110 registers held to 96, ran its backward 11 to 14% slower with a quarter more blocks.
// The line between 8 and 72 is drawn at 16: two more registers' worth than any kernel that gained.
inline constexpr uint32_t kDirectConvRegisterTrimStackBytes = 16;
[[nodiscard]] constexpr bool directConvRegisterTrimKeeps(int blocks_per_sm, int trimmed_blocks_per_sm, uint32_t local_bytes, uint32_t trimmed_local_bytes) {
    return trimmed_blocks_per_sm > blocks_per_sm && trimmed_local_bytes <= local_bytes + kDirectConvRegisterTrimStackBytes;
}
// The environment's (read once), or what a test set (std::nullopt restores the environment's).
[[nodiscard]] uint32_t directConvRegisterTrim();
void setDirectConvRegisterTrimForTests(std::optional<uint32_t> reach);
class ScopedDirectConvRegisterTrimForTests {
   public:
    explicit ScopedDirectConvRegisterTrimForTests(uint32_t reach) { setDirectConvRegisterTrimForTests(reach); }
    ~ScopedDirectConvRegisterTrimForTests() { setDirectConvRegisterTrimForTests(std::nullopt); }
    ScopedDirectConvRegisterTrimForTests(const ScopedDirectConvRegisterTrimForTests&) = delete;
    ScopedDirectConvRegisterTrimForTests& operator=(const ScopedDirectConvRegisterTrimForTests&) = delete;
};

// Where the steps are. An SM's registers (cudaDeviceProp::regsPerMultiprocessor) are in equal parts, a warp takes its
// registers from one part, in units of 256 (8 a thread), and a block's warps each take theirs: the blocks of a kernel an
// SM holds by its registers alone. Four parts is the RTX 5090's: with it, and 24 blocks as the most of any kernel, this
// is the device's answer for each of the 62 direct kernels without shared memory in zip 2316's dump (48 ... 229
// registers, blocks of 32 threads).
// A model, so the trim uses it for one thing, which kernels are worth a second link, and only for a kernel the device
// gives the same blocks as the model: on a device laid out otherwise no kernel is linked twice. Whether a second
// module stays is the device's to say (directConvRegisterTrimKeeps).
struct DirectConvRegisterFile {
    uint32_t registers_per_sm = 0;
    uint32_t threads_per_warp = 0;
    uint32_t parts = 4;
};
[[nodiscard]] constexpr uint32_t directConvBlocksByRegisters(const DirectConvRegisterFile& file, uint32_t registers, uint32_t threads_per_block) {
    if (registers == 0 || threads_per_block == 0 || file.threads_per_warp == 0 || file.parts == 0) return 0;
    const uint64_t warp_registers = (static_cast<uint64_t>(registers) * file.threads_per_warp + 255U) / 256U * 256U;
    const uint64_t warps_per_block = (static_cast<uint64_t>(threads_per_block) + file.threads_per_warp - 1U) / file.threads_per_warp;
    return static_cast<uint32_t>(file.registers_per_sm / file.parts / warp_registers * file.parts / warps_per_block);
}
// The most registers a kernel of `registers` could hold and keep the blocks an SM the device holds of it: what a kernel
// fused with others is held to (StitchedKernels.h). block_limit: as below. 0 where the model and the device differ on
// the kernel, so that it says nothing of it.
[[nodiscard]] constexpr uint32_t directConvRegistersOfSameBlocks(const DirectConvRegisterFile& file,
                                                                 uint32_t registers,
                                                                 uint32_t threads_per_block,
                                                                 uint32_t device_blocks_per_sm,
                                                                 uint32_t block_limit) {
    constexpr uint32_t kMostRegisters = 255;  // a thread's, by the instruction set
    const auto blocks = [&](uint32_t count) {
        const uint32_t by_registers = directConvBlocksByRegisters(file, count, threads_per_block);
        return block_limit != 0 && block_limit < by_registers ? block_limit : by_registers;
    };
    if (device_blocks_per_sm == 0 || blocks(registers) != device_blocks_per_sm) return 0;
    uint32_t most = registers;
    while (most < kMostRegisters && blocks(most + 1) == device_blocks_per_sm) ++most;
    return most;
}
// The most registers the second link gives a kernel of `registers` the device holds device_blocks_per_sm blocks of:
// the most, at most `reach` below its own, that the model holds more blocks of. 0 where there is no second link: reach
// 0, no such count within reach, a kernel the device and the model differ on (the registers are not what limits it, or
// the model is not this device's), or one already at block_limit, the most blocks of the size the device holds
// whatever the registers (cudaDeviceProp::maxBlocksPerMultiProcessor, or what the SM's threads allow; 0: not known).
[[nodiscard]] constexpr uint32_t directConvRegisterTrimTarget(const DirectConvRegisterFile& file,
                                                              uint32_t registers,
                                                              uint32_t threads_per_block,
                                                              uint32_t device_blocks_per_sm,
                                                              uint32_t block_limit,
                                                              uint32_t reach) {
    const uint32_t modelled = directConvBlocksByRegisters(file, registers, threads_per_block);
    if (modelled == 0 || modelled != device_blocks_per_sm || (block_limit != 0 && device_blocks_per_sm >= block_limit)) return 0;
    for (uint32_t cut = 1; cut <= reach && cut < registers; ++cut) {
        if (directConvBlocksByRegisters(file, registers - cut, threads_per_block) > modelled) return registers - cut;
    }
    return 0;
}

// For the other direct kernel classes (DirectConvNd.cpp): this file's kernel cache, occupancy and tensor checks.
// A kernel of source for device_num in blocks of threads_per_block threads: its module from the cache, or compiled
// (NVRTC) and loaded. max_registers: the most registers a thread of it may hold (EquationCompiler::linkToCubin); 0
// sets none. Throws std::runtime_error where the device holds no block of that size of it.
[[nodiscard]] DirectConv1dKernel compileDirectKernel(const std::string& source,
                                                     const std::string& kernel_name,
                                                     uint32_t tensor_inputs,
                                                     int device_num,
                                                     uint32_t threads_per_block,
                                                     bool register_trim = false,
                                                     uint32_t max_registers = 0);
void releaseDirectKernel(DirectConv1dKernel& kernel);

// Kernels compiled ahead, several at once on threads of their own, into the module cache compileDirectKernel looks in,
// and held there while this lives: a compileDirectKernel of one of them meanwhile is the cache's. For the kernels a
// contest or a pass then compiles one after another, which compile as fast as the slowest of them instead of as all of
// them together. One that does not compile is left to that compile, which throws as it would have. A placement's memory
// census does not count the modules loaded on the other threads (GpuMemoryDiagnostics: its session is the thread's).
class DirectKernelsCompiledAhead final {
   public:
    struct Request {
        std::string source;
        std::string kernel_name;
        uint32_t tensor_inputs = 0;
        int device_num = 0;
        uint32_t threads_per_block = 0;
        uint32_t max_registers = 0;  // as compileDirectKernel's; no register trim
    };
    DirectKernelsCompiledAhead() = default;
    // Equal requests are one. Returns once every one is compiled or has failed.
    explicit DirectKernelsCompiledAhead(const std::vector<Request>& requests);
    DirectKernelsCompiledAhead(DirectKernelsCompiledAhead&&) = default;
    DirectKernelsCompiledAhead& operator=(DirectKernelsCompiledAhead&&) = default;

    [[nodiscard]] size_t held() const { return modules_.size(); }  // in the cache, compiled now or before
    [[nodiscard]] size_t compiled() const { return compiled_; }   // compiled now
    [[nodiscard]] size_t failed() const { return failed_; }
    // The threads a batch is compiled on, at most one a kernel: THOR_JIT_COMPILE_THREADS (1: one after another, on the
    // caller's), else the processors the process may run on (nproc's count). Each NVRTC compile holds a few hundred MB of
    // host memory while it runs; a machine short of it sets fewer.
    [[nodiscard]] static uint32_t threads();

   private:
    std::vector<std::shared_ptr<const DirectConv1dModule>> modules_;
    size_t compiled_ = 0, failed_ = 0;
};
// Throws std::invalid_argument unless tensor is of dtype, on device_num's GPU, and at least min_elements long.
void requireDirectKernelTensor(const Tensor& tensor, int device_num, DataType dtype, uint64_t min_elements, const char* what);

class RaggedDirectConv1dForward {
   public:
    using Launch = DirectConv1dLaunch;

    static constexpr uint32_t kThreadsPerBlock = 256;
    // The shortest lane of a launch that has a block on every SM. Measured on an RTX 5090: a launch on fewer blocks than the device has SMs is timed by its lane length, not by memory, so
    // such a launch takes lanes as short as one value (128 KiB: 1.6 us at lanes of 1, 2.4 at 4, 5.5 at 16). Once every
    // SM has a block, lanes of 2 to 9 values measured alike and lanes of 1 slower (1.4 MiB: 3.1 us at 2 and 4, 3.3
    // at 1), so the floor from there is 4.
    static constexpr uint32_t kDefaultMinValuesPerLane = 4;

    // Compiles the kernel for spec on device_num (NVRTC, at construction).
    RaggedDirectConv1dForward(const DirectConv1d::RaggedForwardSpec& spec, int device_num);
    ~RaggedDirectConv1dForward();
    RaggedDirectConv1dForward(const RaggedDirectConv1dForward&) = delete;
    RaggedDirectConv1dForward& operator=(const RaggedDirectConv1dForward&) = delete;

    // y[t, c] for the first active_values values, which the first num_rows rows of offsets partition
    // (offsets[0] == 0, offsets[num_rows] == active_values). Nothing past the active values is read into a result
    // or written.
    //   x, y              [capacity, C], capacity >= active_values, 16-byte aligned. A fold's x: [capacity, R * C]
    //   offsets           at least num_rows + 1 elements of the spec's offsets dtype
    //   filter            C * R elements: [C, 1, R]. Not read by a fold (any tensor, an uninitialized one too)
    //   channel_operands  one [C] tensor per epilogue channel operand
    // A fold's x may be a span of a stage's scratch (a UINT8 tensor, the span in bytes).
    // A filter past kMaxKernelWidth taps (DirectConv1d::isWide) is read by tap: run() first copies it, in FP32, to
    //   scratch           at least scratchBytes() bytes, 16-byte aligned (stream scratch pool material). Not read
    //                     afterwards; null for every other kernel.
    void run(const TensorSpan& x,
             const Tensor& offsets,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& y,
             uint64_t active_values,
             uint64_t num_rows,
             Stream& stream,
             const Tensor* scratch = nullptr) const;
    // Bytes of scratch a run needs: the filter by tap of a wide filter, 0 otherwise.
    [[nodiscard]] uint64_t scratchBytes() const;
    // A fold that keeps its pre-activation (RaggedForwardSpec::keep_preactivation; run() throws for one): as run(), and
    //   preactivation     [capacity, C] in the output dtype, aligned as y: the sums before the epilogue
    void runKeeping(const TensorSpan& x,
                    const Tensor& offsets,
                    const std::vector<Tensor>& channel_operands,
                    Tensor& y,
                    Tensor& preactivation,
                    uint64_t active_values,
                    uint64_t num_rows,
                    Stream& stream) const;
    // A chunk of a wider fold (RaggedForwardSpec::tap_chunk; run() and runKeeping() throw for one): as run(), and
    //   x              [capacity, kernel_width * C]: the planes of the chunk's taps alone
    //   running_sum    [capacity, C] FP32, 16-byte aligned: the sum of the chunks before this one (with
    //                  RaggedForwardSpec::running_sum; not read otherwise). It may be y, where y is FP32
    //   preactivation  as runKeeping's, with keep_preactivation; nullptr otherwise
    //   first_tap      the whole filter's tap that is this chunk's first
    // x, running_sum and y may be spans of a stage's scratch (a UINT8 tensor, the span in bytes): the planes of one
    // chunk and the running sum live only while the convolution runs.
    void runChunk(const TensorSpan& x,
                  const Tensor& offsets,
                  const TensorSpan& running_sum,
                  const std::vector<Tensor>& channel_operands,
                  const TensorSpan& y,
                  Tensor* preactivation,
                  uint32_t first_tap,
                  uint64_t active_values,
                  uint64_t num_rows,
                  Stream& stream) const;

    // The launch run() makes for active_values: one lane per resident strand slot when the values allow it. Lanes
    // are no shorter than kDefaultMinValuesPerLane, except that a launch within one block per SM shortens them down
    // to one value. A wide filter's lanes are no shorter than two of its passes (2 * values_per_step) instead, and walk
    // taps' no shorter than that or a pass for each of the lane's `dilation` runs.
    [[nodiscard]] Launch launchFor(uint64_t active_values) const;

    // Tuning: a fixed minimum lane length in place of the rule above; 0 restores the rule. Longer lanes read the
    // filter, search rows and (window taps) load the window less often; shorter lanes put a small input on more SMs.
    void setMinValuesPerLane(uint32_t values);
    // Tuning: the most blocks a launch uses, as a multiple of the blocks resident on the device at once (default 1).
    void setResidentGridMultiple(double multiple);
    // Tuning: at most `blocks` of the kernel's blocks resident on an SM (0: as many as fit). Fewer threads at work at
    // once can be faster where memory, not arithmetic, is the limit. The launch layout follows the new count.
    void setMaxBlocksPerSm(uint32_t blocks);
    // Chooses the cap by timing `run` (one enqueue of this object's run on `stream`, on the tensors the layer will
    // use): after a warm-up, rounds of one batch uncapped and one at every lower number of blocks per SM down to 2;
    // the best cap stays set only if it beats the uncapped batches of its own rounds by min_gain, and again when timed
    // against uncapped alone. Else no cap. Tens of milliseconds, once, when the kernel is stamped. A cap changes
    // launchFor and with it what a backward needs of scratch: size scratch for the uncapped launch, the largest.
    DirectConv1dTuning tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain = 0.03);

    [[nodiscard]] const DirectConv1d::RaggedForwardSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t packetElements() const { return source_.packet_elements; }
    [[nodiscard]] uint64_t laneSlots() const { return source_.lane_slots; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t naturalBlocksPerSm() const { return kernel_.natural_blocks_per_sm; }
    [[nodiscard]] uint32_t smCount() const { return kernel_.sm_count; }
    // Registers a thread of the compiled kernel uses. An SM has 65536 and holds whole blocks.
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms; }

   private:
    void launch(const TensorSpan& x,
                const Tensor& offsets,
                const Tensor& filter,
                const TensorSpan* running_sum,
                const std::vector<Tensor>& channel_operands,
                const TensorSpan& y,
                Tensor* preactivation,
                uint32_t first_tap,
                uint64_t active_values,
                uint64_t num_rows,
                Stream& stream,
                const Tensor* scratch = nullptr) const;

    DirectConv1d::RaggedForwardSpec spec_;
    DirectConv1d::RaggedForwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel by_tap_;  // a wide filter's copy by tap; no module otherwise
    uint32_t min_values_per_lane_ = 0;  // 0: the default rule
    double resident_grid_multiple_ = 1.0;
};

// The unfold (DirectConv1dSource.h): a fold's backward, dP and dBias from dY. One launch where the launch is one set of
// sums or the spec has no bias gradient; otherwise the main kernel and a small one that adds each channel's sums in a
// fixed order. No atomics: the gradients are bitwise reproducible for a given launch layout.
class RaggedDirectConv1dUnfold {
   public:
    using Launch = DirectConv1dLaunch;

    static constexpr uint32_t kThreadsPerBlock = RaggedDirectConv1dForward::kThreadsPerBlock;

    // Compiles the kernels for spec on device_num (NVRTC, at construction).
    RaggedDirectConv1dUnfold(const DirectConv1d::RaggedUnfoldSpec& spec, int device_num);
    ~RaggedDirectConv1dUnfold();
    RaggedDirectConv1dUnfold(const RaggedDirectConv1dUnfold&) = delete;
    RaggedDirectConv1dUnfold& operator=(const RaggedDirectConv1dUnfold&) = delete;

    // dP and dBias of the first active_values values, in rows as offsets[0 ... num_rows] gives them (as the fold).
    //   derivative_at     at least active_values * C elements of the fold's output dtype, aligned to the packet: the
    //                     fold's kept pre-activation or its output, as spec.derivative_from says. Not read where the
    //                     epilogue has no derivative (takesDerivative()).
    //   dy                at least active_values * C elements of the fold's output dtype, aligned to the packet
    //   offsets, channel_operands   as the fold's
    //   dp                at least active_values * R * C elements of the fold's input dtype, aligned to the packet
    //                     (a chunk's, RaggedForwardSpec::tap_chunk: the planes of its kernel_width taps alone)
    //   dbias             C elements of the bias gradient dtype; written when biasGradient()
    //   scratch           FP32, at least scratchElements(active_values): the strands' sums between the two launches
    //                     (stream scratch pool material). Not read or written when !needsFinish(active_values).
    //   first_tap         a chunk's first tap in the whole filter; 0 otherwise
    // Tensors a spec or a launch does not use may be uninitialized. dp and scratch may be spans of a stage's scratch (a
    // UINT8 tensor, the span in bytes).
    void run(const Tensor& derivative_at,
             const Tensor& dy,
             const Tensor& offsets,
             const std::vector<Tensor>& channel_operands,
             const TensorSpan& dp,
             Tensor& dbias,
             const TensorSpan& scratch,
             uint64_t active_values,
             uint64_t num_rows,
             Stream& stream,
             uint32_t first_tap = 0) const;

    [[nodiscard]] Launch launchFor(uint64_t active_values) const;
    // Whether a run on active_values values takes the second launch.
    [[nodiscard]] bool needsFinish(uint64_t active_values) const;
    // FP32 elements of scratch a run on active_values values needs (0 when !needsFinish(active_values)).
    [[nodiscard]] uint64_t scratchElements(uint64_t active_values) const;
    // The most scratchElements gives for any active count, with the current grid settings (a cap only lowers it).
    [[nodiscard]] uint64_t maxScratchElements() const;
    // Sets of sums the main kernel stores for a run on active_values values: one per lanesPerSum() lanes.
    [[nodiscard]] uint64_t sumSets(uint64_t active_values) const;
    [[nodiscard]] uint32_t lanesPerSum() const { return source_.lanes_per_sum; }

    // Tuning, as on RaggedDirectConv1dForward.
    void setMinValuesPerLane(uint32_t values);
    void setResidentGridMultiple(double multiple);
    void setMaxBlocksPerSm(uint32_t blocks);
    DirectConv1dTuning tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain = 0.03);

    [[nodiscard]] const DirectConv1d::RaggedUnfoldSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t packetElements() const { return source_.packet_elements; }
    [[nodiscard]] uint64_t laneSlots() const { return source_.lane_slots; }
    [[nodiscard]] bool takesDerivative() const { return source_.derivative; }
    [[nodiscard]] bool biasGradient() const { return source_.bias_gradient; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t naturalBlocksPerSm() const { return kernel_.natural_blocks_per_sm; }
    // Registers a thread of the main kernel uses.
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms + finish_.compile_ms; }

   private:
    DirectConv1d::RaggedUnfoldSpec spec_;
    DirectConv1d::RaggedUnfoldSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel finish_;  // no module without a bias gradient
    uint32_t min_values_per_lane_ = 0;  // 0: the default rule
    double resident_grid_multiple_ = 1.0;
};

// Depthwise or grouped, forward, on dense [N, C, W] (NCW).
class DenseDirectConv1dForward {
   public:
    using Launch = DirectConv1dLaunch;  // values_per_lane: batch items per lane

    static constexpr uint32_t kThreadsPerBlock = RaggedDirectConv1dForward::kThreadsPerBlock;

    // Compiles the kernel for spec on device_num (NVRTC, at construction).
    DenseDirectConv1dForward(const DirectConv1d::DenseForwardSpec& spec, int device_num);
    ~DenseDirectConv1dForward();
    DenseDirectConv1dForward(const DenseDirectConv1dForward&) = delete;
    DenseDirectConv1dForward& operator=(const DenseDirectConv1dForward&) = delete;

    // y[n, co, wo] for the first active_rows batch items. Nothing of the other batch items is read or written.
    //   x                 at least active_rows * C_in * W_in elements: [N, C_in, W_in], 16-byte aligned
    //   y                 at least active_rows * C_out * W_out elements: [N, C_out, W_out], 16-byte aligned
    //   filter            C_out * cg * R elements: [C_out, cg, R]
    //   channel_operands  one [C_out] tensor per epilogue channel operand
    void run(const Tensor& x,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& y,
             uint64_t active_rows,
             Stream& stream) const;

    // The launch run() makes: a lane is batch items, and every lane takes laneSlots() threads (all channels, all
    // packets of a row). One lane holding every batch item when that already fills the block budget.
    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;

    // Tuning, as on RaggedDirectConv1dForward.
    void setMinValuesPerLane(uint32_t values);
    void setResidentGridMultiple(double multiple);
    // Tuning: at most `blocks` of the kernel's blocks resident on an SM (0: as many as fit). Fewer threads at work at
    // once can be faster where memory, not arithmetic, is the limit. The launch layout follows the new count.
    void setMaxBlocksPerSm(uint32_t blocks);
    // Chooses the cap by timing `run` (one enqueue of this object's run on `stream`, on the tensors the layer will
    // use): after a warm-up, rounds of one batch uncapped and one at every lower number of blocks per SM down to 2;
    // the best cap stays set only if it beats the uncapped batches of its own rounds by min_gain, and again when timed
    // against uncapped alone. Else no cap. Tens of milliseconds, once, when the kernel is stamped. A cap changes
    // launchFor and with it what a backward needs of scratch: size scratch for the uncapped launch, the largest.
    DirectConv1dTuning tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain = 0.03);

    [[nodiscard]] const DirectConv1d::DenseForwardSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t packetElements() const { return source_.packet_elements; }
    [[nodiscard]] uint32_t inputPackets() const { return source_.input_packets; }
    [[nodiscard]] uint64_t inputChannels() const { return source_.input_channels; }
    [[nodiscard]] uint64_t laneSlots() const { return source_.lane_slots; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t naturalBlocksPerSm() const { return kernel_.natural_blocks_per_sm; }
    [[nodiscard]] uint32_t smCount() const { return kernel_.sm_count; }
    // Registers a thread of the compiled kernel uses. An SM has 65536 and holds whole blocks.
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms; }

   private:
    DirectConv1d::DenseForwardSpec spec_;
    DirectConv1d::DenseForwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    uint32_t min_values_per_lane_ = 0;  // 0: the default rule
    double resident_grid_multiple_ = 1.0;
};

// Depthwise, forward, on dense [N, W, C] (channels last), at any stride, dilation and padding
// (DirectConv1d::ChannelsLastForwardSpec). One launch.
class ChannelsLastDirectConv1dForward {
   public:
    using Launch = DirectConv1dLaunch;  // values_per_lane: walk steps (outputs) per lane

    static constexpr uint32_t kThreadsPerBlock = RaggedDirectConv1dForward::kThreadsPerBlock;
    static constexpr uint32_t kSmallBlockThreads = 128;

    // Compiles the kernel for spec on device_num (NVRTC, at construction).
    ChannelsLastDirectConv1dForward(const DirectConv1d::ChannelsLastForwardSpec& spec, int device_num);
    ~ChannelsLastDirectConv1dForward();
    ChannelsLastDirectConv1dForward(const ChannelsLastDirectConv1dForward&) = delete;
    ChannelsLastDirectConv1dForward& operator=(const ChannelsLastDirectConv1dForward&) = delete;

    // y[n, wo, c] for the first active_rows batch items. Nothing of the other batch items is read or written.
    //   x                 at least active_rows * W_in * C elements: [N, W_in, C], 16-byte aligned
    //   y                 at least active_rows * W_out * C elements: [N, W_out, C], 16-byte aligned
    //   filter            C * R elements: [C, R, 1]
    //   channel_operands  one [C] tensor per epilogue channel operand
    //   value_operands    one as y per epilogue value operand, of its own dtype
    // x and y may be spans of a stage's scratch.
    void run(const TensorSpan& x,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             const TensorSpan& y,
             uint64_t active_rows,
             Stream& stream,
             const std::vector<Tensor>& value_operands = {}) const;

    // The launch run() makes. A lane is a run of one row's walk steps (outputs dilation / gcd(stride, dilation)
    // apart), laneSlots() threads: DirectConv1d::channelsLastLaneSteps of the shortest lane, which is the even split of
    // every output over the block budget and at least the ragged kernels' floor and a pass. With setMinValuesPerLane
    // the lane is that minimum or the even split, as it is, and at most the row's steps.
    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;

    // Tuning, as on RaggedDirectConv1dForward.
    void setMinValuesPerLane(uint32_t values);
    void setResidentGridMultiple(double multiple);
    void setMaxBlocksPerSm(uint32_t blocks);
    DirectConv1dTuning tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain = 0.03);
    // Tuning: the kernel in blocks of `threads` threads (whole warps). A strand finds its lane and channels from its
    // number in the launch alone, so any size runs. At construction the blocks are kThreadsPerBlock, or
    // kSmallBlockThreads where the device holds one block of kThreadsPerBlock of this kernel on an SM: an SM holds
    // whole blocks, so a strand of 129 to 170 registers is 256 threads an SM in blocks of 256 and 384 in blocks of 128
    // (measured: DirectConv1d::preferredValuesPerStep). Clears setMaxBlocksPerSm's limit. Throws where the device
    // holds no block of that size.
    void setThreadsPerBlock(uint32_t threads);

    [[nodiscard]] const DirectConv1d::ChannelsLastForwardSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t packetElements() const { return source_.packet_elements; }
    [[nodiscard]] uint32_t valuesPerStep() const { return source_.values_per_step; }
    [[nodiscard]] const DirectConv1d::ChannelsLastWalk& walk() const { return source_.walk; }
    [[nodiscard]] uint64_t laneSlots() const { return source_.lane_slots; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t threadsPerBlock() const { return kernel_.threads_per_block; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t naturalBlocksPerSm() const { return kernel_.natural_blocks_per_sm; }
    [[nodiscard]] uint32_t smCount() const { return kernel_.sm_count; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms; }

   private:
    DirectConv1d::ChannelsLastForwardSpec spec_;
    DirectConv1d::ChannelsLastForwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    uint32_t min_values_per_lane_ = 0;  // 0: the default rule
    double resident_grid_multiple_ = 1.0;
};

// Depthwise, backward, on dense channels-last values (DirectConv1d::ChannelsLastBackwardSpec): dX, dW and dBias from x
// and dY, at a stride and a dilation with no common factor. The main kernel stores one set of sums of dW and dBias per
// lanesPerSum() lanes; one launch where that is a single set, otherwise a small second one adds the sets in a fixed
// order.
class ChannelsLastDirectConv1dBackward {
   public:
    using Launch = DirectConv1dLaunch;  // values_per_lane: steps (outputs of one phase) per lane

    static constexpr uint32_t kThreadsPerBlock = RaggedDirectConv1dForward::kThreadsPerBlock;

    // Compiles the kernels for spec on device_num (NVRTC, at construction).
    ChannelsLastDirectConv1dBackward(const DirectConv1d::ChannelsLastBackwardSpec& spec, int device_num);
    ~ChannelsLastDirectConv1dBackward();
    ChannelsLastDirectConv1dBackward(const ChannelsLastDirectConv1dBackward&) = delete;
    ChannelsLastDirectConv1dBackward& operator=(const ChannelsLastDirectConv1dBackward&) = delete;

    // The gradients of the first active_rows batch items. Nothing of the other batch items is read or written.
    //   x        at least active_rows * W_in * C elements: [N, W_in, C], 16-byte aligned
    //   dy       at least active_rows * W_out * C elements: [N, W_out, C], the output's dtype, 16-byte aligned
    //   filter   C * R elements: [C, R, 1]
    //   dx       as x; every element of the active rows is written. Not read or written without input_gradient.
    //   dw       C * R elements, overwritten; dbias [C], overwritten when the epilogue has a bias operand. Neither is
    //            read or written without filter_gradient.
    //   scratch  FP32, at least scratchElements(active_rows), 16-byte aligned: the sets of sums between the two
    //            launches. Not read or written when scratchElements(active_rows) is 0.
    // dy and scratch may be spans of a stage's scratch.
    void run(const Tensor& x,
             const TensorSpan& dy,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& dx,
             Tensor& dw,
             Tensor& dbias,
             const TensorSpan& scratch,
             uint64_t active_rows,
             Stream& stream) const;

    // The second launch alone: dW and dBias from the scratch a run on active_rows batch items left. For timing.
    // Throws when !needsFinish(active_rows).
    void finish(const Tensor& scratch, Tensor& dw, Tensor& dbias, uint64_t active_rows, Stream& stream) const;

    // The launch run() makes. A lane is a run of one phase's steps of one row, laneSlots() threads:
    // DirectConv1d::channelsLastLaneSteps of the shortest lane, which is the even split of the steps over the block
    // budget and at least the ragged kernels' floor and a pass, and of the preferred lane, which is
    // DirectConv1d::channelsLastPreferredLane of the lanes launchBlocksPerSm() blocks an SM hold where the budget is
    // more than those. With setMinValuesPerLane the lane is that minimum or the even split over the budget, as it is,
    // and at most the phase.
    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;
    // The sets of sums run(active_rows) stores: its lanes over lanesPerSum(), 0 without filter_gradient.
    [[nodiscard]] uint64_t sumSets(uint64_t active_rows) const;
    // Whether run(active_rows) makes the second launch: more than one set of sums.
    [[nodiscard]] bool needsFinish(uint64_t active_rows) const;
    // FP32 elements of scratch run(active_rows) needs, with the current grid settings.
    [[nodiscard]] uint64_t scratchElements(uint64_t active_rows) const;

    // Tuning, as on RaggedDirectConv1dForward.
    void setMinValuesPerLane(uint32_t values);
    void setResidentGridMultiple(double multiple);
    void setMaxBlocksPerSm(uint32_t blocks);
    // The blocks an SM the launch means to fill: DirectConv1d::channelsLastBackwardBlocksPerSm of the kernel's packets
    // until set. 0: every block of the budget, as the forward's launch.
    void setLaunchBlocksPerSm(uint32_t blocks);
    [[nodiscard]] uint32_t launchBlocksPerSm() const { return launch_blocks_per_sm_; }
    DirectConv1dTuning tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain = 0.03);

    [[nodiscard]] const DirectConv1d::ChannelsLastBackwardSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] const std::string& finishSource() const { return source_.finish_source; }
    [[nodiscard]] uint32_t packetElements() const { return source_.packet_elements; }
    [[nodiscard]] uint64_t strands() const { return source_.strands; }
    [[nodiscard]] uint64_t laneSlots() const { return source_.lane_slots; }
    [[nodiscard]] uint32_t lanesPerSum() const { return source_.lanes_per_sum; }
    [[nodiscard]] uint64_t phases() const { return source_.phases; }
    [[nodiscard]] const DirectConv1d::ChannelsLastBackwardSteps& steps() const { return source_.steps; }
    [[nodiscard]] uint32_t valuesPerPass() const { return source_.values_per_pass; }
    [[nodiscard]] uint32_t warmUpSteps() const { return source_.warm_up_steps; }
    [[nodiscard]] uint32_t leadSteps() const { return source_.lead_steps; }
    [[nodiscard]] bool biasGradient() const { return source_.bias_gradient; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t naturalBlocksPerSm() const { return kernel_.natural_blocks_per_sm; }
    [[nodiscard]] uint32_t smCount() const { return kernel_.sm_count; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms + finish_.compile_ms; }

   private:
    void launchFinish(const void* scratch_pointer, void* dw_pointer, void* dbias_pointer, uint64_t sets, Stream& stream) const;

    DirectConv1d::ChannelsLastBackwardSpec spec_;
    DirectConv1d::ChannelsLastBackwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel finish_;  // no module without filter_gradient
    uint32_t min_values_per_lane_ = 0;  // 0: the default rule
    double resident_grid_multiple_ = 1.0;
    uint32_t launch_blocks_per_sm_ = 0;  // 0: the budget's blocks
};

// The same gradients by the kernels of DirectConv1d::planChannelsLastBackward, run in its order: one
// ChannelsLastDirectConv1dBackward, or where it splits (DirectConv1d::channelsLastBackwardSplits, or as split says) one for
// each gradient (dX at stride 1 is a forward's), after the forward that makes dZ where the epilogue has a derivative. What a
// layer's backward runs.
class ChannelsLastDirectConv1dBackwardKernels {
   public:
    ChannelsLastDirectConv1dBackwardKernels(const DirectConv1d::ChannelsLastBackwardSpec& spec,
                                            int device_num,
                                            std::optional<bool> split = std::nullopt);

    // As ChannelsLastDirectConv1dBackward::run. scratch also holds dZ, in front of the sets of sums.
    void run(const Tensor& x,
             const Tensor& dy,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& dx,
             Tensor& dw,
             Tensor& dbias,
             const TensorSpan& scratch,
             uint64_t active_rows,
             Stream& stream) const;
    // FP32 elements of scratch run(active_rows) needs, with the kernels' current grid settings.
    [[nodiscard]] uint64_t scratchElements(uint64_t active_rows) const;

    [[nodiscard]] const ChannelsLastDirectConv1dForward* preactivationGradient() const { return preactivation_gradient_.get(); }  // or null
    [[nodiscard]] const ChannelsLastDirectConv1dForward* inputGradient() const { return input_gradient_.get(); }  // or null: a kernel of gradients()
    [[nodiscard]] const std::vector<std::unique_ptr<ChannelsLastDirectConv1dBackward>>& gradients() const { return gradients_; }
    // The kernels' sources, one after another (without the finish).
    [[nodiscard]] const std::string& source() const { return source_; }

   private:
    [[nodiscard]] uint64_t preactivationGradientElements(uint64_t active_rows) const;

    std::unique_ptr<ChannelsLastDirectConv1dForward> preactivation_gradient_;
    std::unique_ptr<ChannelsLastDirectConv1dForward> input_gradient_;
    std::vector<std::unique_ptr<ChannelsLastDirectConv1dBackward>> gradients_;
    std::string source_;
};

// Depthwise, backward, on packed ragged values: dX, dW and dBias from x and dY. The main kernel stores one set of sums
// of dW and dBias per lane, or per block where a block holds several lanes. One launch where that is a single set;
// otherwise a small second one adds the sets in a fixed order.
//
// Past kMaxKernelWidth taps (DirectConv1d::isWide) the backward is the kernels of DirectConv1d::RaggedWideBackwardPlan
// instead: the filter copied by tap, dZ to scratch where the epilogue has a derivative, dX, and dW with dBias, a
// launch each and no finish. Its scratch holds the filter by tap and dZ, so it grows with the active values. With walk
// taps (DirectConv1d::Taps::WALK) it is that plan's too, without the filter by tap, and dW's kernel stores a set of sums
// per lane, which its finish adds: scratch holds dZ, then the sets.
class RaggedDirectConv1dBackward {
   public:
    using Launch = DirectConv1dLaunch;

    static constexpr uint32_t kThreadsPerBlock = RaggedDirectConv1dForward::kThreadsPerBlock;

    // Compiles the kernels for spec on device_num (NVRTC, at construction).
    RaggedDirectConv1dBackward(const DirectConv1d::RaggedBackwardSpec& spec, int device_num);
    ~RaggedDirectConv1dBackward();
    RaggedDirectConv1dBackward(const RaggedDirectConv1dBackward&) = delete;
    RaggedDirectConv1dBackward& operator=(const RaggedDirectConv1dBackward&) = delete;

    // The gradients of the first active_values values, in rows as offsets[0 ... num_rows] gives them (as the forward).
    //   x, dy, dx   at least active_values * C elements, aligned to their packet size. dx is written with
    //               input_gradient.
    //   filter, channel_operands, offsets   as the forward's
    //   dw          C * R elements of the filter gradient dtype; written with filter_gradient
    //   dbias       C elements of the bias gradient dtype; written when biasGradient()
    //   scratch     FP32, at least scratchElements(active_values): the strands' sums between the two launches (stream
    //               scratch pool material). Not read or written when scratchElements(active_values) is 0. A wide
    //               backward's: the filter by tap and dZ; with walk taps dZ and the sets of sums.
    // Tensors a spec or a launch does not use may be uninitialized. A wide backward takes x, dy and dx 16-byte aligned.
    void run(const Tensor& x,
             const Tensor& dy,
             const Tensor& offsets,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& dx,
             Tensor& dw,
             Tensor& dbias,
             Tensor& scratch,
             uint64_t active_values,
             uint64_t num_rows,
             Stream& stream) const;

    // The second launch alone, on the scratch a run left (for timing it). Throws when !needsFinish(active_values).
    void finish(const Tensor& scratch, Tensor& dw, Tensor& dbias, uint64_t active_values, Stream& stream) const;

    // The main kernel's launch. A wide backward's: that of its first forward-shaped kernel (dZ's, else dX's), or one
    // lane of every value where it is the filter gradient alone.
    [[nodiscard]] Launch launchFor(uint64_t active_values) const;
    // Whether a run on active_values values takes the second launch. Never for a wide backward but walk taps'.
    [[nodiscard]] bool needsFinish(uint64_t active_values) const;
    // FP32 elements of scratch a run on active_values values needs: the sets of sums where needsFinish(active_values),
    // after a wide backward's filter by tap and dZ.
    [[nodiscard]] uint64_t scratchElements(uint64_t active_values) const;
    // The most scratchElements gives for any active count up to max_active_values, with the current grid settings (a
    // cap only lowers it). Only a wide backward reads max_active_values, and needs it.
    [[nodiscard]] uint64_t maxScratchElements(uint64_t max_active_values = 0) const;
    // Sets of sums the main kernel stores for a run on active_values values: one per lanesPerSum() lanes.
    [[nodiscard]] uint64_t sumSets(uint64_t active_values) const;
    [[nodiscard]] uint32_t lanesPerSum() const { return source_.lanes_per_sum; }
    // A wide backward's filter gradient: the lanes its blocks add (a power of two, at most 8) for active_values.
    // 0 for walk taps, whose lanes are sumSets().
    [[nodiscard]] uint32_t wideGradientLanes(uint64_t active_values) const;
    // Whether the backward is a plan's kernels (DirectConv1d::RaggedWideBackwardPlan).
    [[nodiscard]] bool wide() const { return wide_ != nullptr; }

    // Tuning, as on RaggedDirectConv1dForward. A wide backward takes the lane length and the grid multiple; a cap on
    // its blocks is not applied (setMaxBlocksPerSm does nothing and tuneBlocksPerSm measures nothing).
    void setMinValuesPerLane(uint32_t values);
    void setResidentGridMultiple(double multiple);
    void setMaxBlocksPerSm(uint32_t blocks);
    // Chooses the cap by timing `run` (one enqueue of this object's run on `stream`, on the tensors the layer will
    // use): after a warm-up, rounds of one batch uncapped and one at every lower number of blocks per SM down to 2;
    // the best cap stays set only if it beats the uncapped batches of its own rounds by min_gain, and again when timed
    // against uncapped alone. Else no cap. Tens of milliseconds, once, when the kernel is stamped. A cap changes
    // launchFor and with it what a backward needs of scratch: size scratch for the uncapped launch, the largest.
    DirectConv1dTuning tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain = 0.03);

    [[nodiscard]] const DirectConv1d::RaggedBackwardSpec& spec() const { return spec_; }
    // The main kernel's source. A wide backward's: its kernels' sources, one after another.
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint32_t packetElements() const { return source_.packet_elements; }
    [[nodiscard]] uint32_t inputLoads() const { return source_.input_loads; }
    [[nodiscard]] uint32_t gradientLoads() const { return source_.gradient_loads; }
    [[nodiscard]] uint64_t laneSlots() const { return source_.lane_slots; }
    [[nodiscard]] bool biasGradient() const { return source_.bias_gradient; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t naturalBlocksPerSm() const { return kernel_.natural_blocks_per_sm; }
    // Registers a thread of the main kernel uses.
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms + finish_.compile_ms; }

   private:
    void launchFinish(const void* scratch_pointer, void* dw_pointer, void* dbias_pointer, uint64_t sets, Stream& stream) const;
    [[nodiscard]] Launch walkGradientLaunch(uint64_t active_values) const;  // walk taps' filter gradient
    [[nodiscard]] uint64_t sumsOffset(uint64_t active_values) const;        // elements of scratch in front of the sets of sums
    void runWide(const Tensor& x,
                 const Tensor& dy,
                 const Tensor& offsets,
                 const Tensor& filter,
                 const std::vector<Tensor>& channel_operands,
                 Tensor& dx,
                 Tensor& dw,
                 Tensor& dbias,
                 Tensor& scratch,
                 uint64_t active_values,
                 uint64_t num_rows,
                 Stream& stream) const;

    // The kernels of a wide backward (DirectConv1d::RaggedWideBackwardPlan); a kernel the plan does not have has no
    // module.
    struct Wide {
        DirectConv1d::RaggedWideBackwardPlan plan;
        DirectConv1d::RaggedForwardSource preactivation_gradient_source;
        DirectConv1d::RaggedForwardSource input_gradient_source;
        DirectConv1d::RaggedWideFilterGradientSource filter_gradient_source;
        DirectConv1d::RaggedWalkFilterGradientSource walk_filter_gradient_source;  // with walk taps, in place of the one above
        DirectConv1dKernel by_tap;
        DirectConv1dKernel preactivation_gradient;
        DirectConv1dKernel input_gradient;
        DirectConv1dKernel filter_gradient;
        uint64_t by_tap_elements = 0;  // FP32 elements of scratch the filter by tap takes (a multiple of 4); 0 without it
    };

    DirectConv1d::RaggedBackwardSpec spec_;
    DirectConv1d::RaggedBackwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel finish_;  // no module without filter_gradient
    std::unique_ptr<Wide> wide_;
    uint32_t min_values_per_lane_ = 0;  // 0: the default rule
    double resident_grid_multiple_ = 1.0;
};

// A convolution's filter [C_out, C_in, R] copied to the layout the ragged channel-mixing GEMM takes, [C_in, R * C_out], or
// back (DirectConv1d::FilterPlanesSpec): one launch, a thread per element.
class DirectConv1dFilterPlanes {
   public:
    static constexpr uint32_t kThreadsPerBlock = 256;

    DirectConv1dFilterPlanes(const DirectConv1d::FilterPlanesSpec& spec, int device_num);
    ~DirectConv1dFilterPlanes();
    DirectConv1dFilterPlanes(const DirectConv1dFilterPlanes&) = delete;
    DirectConv1dFilterPlanes& operator=(const DirectConv1dFilterPlanes&) = delete;

    // input and output: C_in * R * C_out elements of the spec's dtypes, not the same memory.
    void run(const Tensor& input, Tensor& output, Stream& stream) const;

    [[nodiscard]] const DirectConv1d::FilterPlanesSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] uint64_t elements() const { return source_.elements; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms; }

   private:
    DirectConv1d::FilterPlanesSpec spec_;
    DirectConv1d::FilterPlanesSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
};

// Backward on dense [N, C, W] (NCW), depthwise or grouped: dX, dW and dBias from x and dY. One launch where the launch is a
// single lane of rows that fit a block (the usual case for large tensors); otherwise the main kernel and a small one
// that adds each channel's sums of dW and dBias in a fixed order. spec.neighbors chooses the main kernel's form
// (DirectConv1d::preferredNeighbors gives the one to use).
class DenseDirectConv1dBackward {
   public:
    using Launch = DirectConv1dLaunch;  // values_per_lane: batch items per lane

    static constexpr uint32_t kThreadsPerBlock = RaggedDirectConv1dForward::kThreadsPerBlock;  // of the finish kernel

    // Compiles the kernels for spec on device_num (NVRTC, at construction).
    DenseDirectConv1dBackward(const DirectConv1d::DenseBackwardSpec& spec, int device_num);
    ~DenseDirectConv1dBackward();
    DenseDirectConv1dBackward(const DenseDirectConv1dBackward&) = delete;
    DenseDirectConv1dBackward& operator=(const DenseDirectConv1dBackward&) = delete;

    // The gradients of the first active_rows batch items. Nothing of the other batch items is read or written.
    //   x, dx             at least active_rows * C_in * W_in elements, 16-byte aligned. dx is written with input_gradient.
    //   dy                at least active_rows * C_out * W_out elements, 16-byte aligned
    //   filter            [C_out, C_in / groups, R]
    //   channel_operands  one [C_out] tensor per epilogue channel operand
    //   dw                the filter's elements, of the filter gradient dtype; written with filter_gradient
    //   dbias             C_out elements of the bias gradient dtype; written when biasGradient()
    //   scratch           FP32, at least scratchElements(active_rows), 16-byte aligned: the blocks' sums between the
    //                     two launches. Its contents need not be kept afterwards (stream scratch pool material). Not
    //                     read or written when !needsFinish(active_rows).
    // Tensors a spec or a launch does not use may be uninitialized.
    void run(const Tensor& x,
             const Tensor& dy,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& dx,
             Tensor& dw,
             Tensor& dbias,
             Tensor& scratch,
             uint64_t active_rows,
             Stream& stream) const;

    // Whether a run on active_rows batch items takes the second launch.
    [[nodiscard]] bool needsFinish(uint64_t active_rows) const;
    // The second launch alone: dW and dBias from the scratch a run on active_rows batch items left. For timing.
    // Throws when !needsFinish(active_rows).
    void finish(const Tensor& scratch, Tensor& dw, Tensor& dbias, uint64_t active_rows, Stream& stream) const;

    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;
    // FP32 elements of scratch a run on active_rows batch items needs (0 when !needsFinish(active_rows)).
    [[nodiscard]] uint64_t scratchElements(uint64_t active_rows) const;
    // The most scratchElements gives for any active count, with the current grid settings (a cap only lowers it).
    [[nodiscard]] uint64_t maxScratchElements() const;

    // Tuning, as on RaggedDirectConv1dForward.
    void setMinValuesPerLane(uint32_t values);
    void setResidentGridMultiple(double multiple);
    // Tuning: at most `blocks` of the kernel's blocks resident on an SM (0: as many as fit). Fewer threads at work at
    // once can be faster where memory, not arithmetic, is the limit. The launch layout follows the new count.
    void setMaxBlocksPerSm(uint32_t blocks);
    // Chooses the cap by timing `run` (one enqueue of this object's run on `stream`, on the tensors the layer will
    // use): after a warm-up, rounds of one batch uncapped and one at every lower number of blocks per SM down to 2;
    // the best cap stays set only if it beats the uncapped batches of its own rounds by min_gain, and again when timed
    // against uncapped alone. Else no cap. Tens of milliseconds, once, when the kernel is stamped. A cap changes
    // launchFor and with it what a backward needs of scratch: size scratch for the uncapped launch, the largest.
    DirectConv1dTuning tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain = 0.03);

    [[nodiscard]] const DirectConv1d::DenseBackwardSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] const std::string& finishSource() const { return source_.finish_source; }
    [[nodiscard]] uint32_t packetElements() const { return source_.packet_elements; }
    [[nodiscard]] uint32_t inputPackets() const { return source_.input_packets; }
    [[nodiscard]] uint32_t gradientPackets() const { return source_.gradient_packets; }
    [[nodiscard]] uint64_t laneSlots() const { return source_.lane_slots; }
    [[nodiscard]] uint32_t threadsPerBlock() const { return source_.threads_per_block; }  // of the main kernel
    [[nodiscard]] bool biasGradient() const { return source_.bias_gradient; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t naturalBlocksPerSm() const { return kernel_.natural_blocks_per_sm; }
    // Registers a thread of the main kernel uses.
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms + finish_.compile_ms; }

   private:
    void launchFinish(const void* scratch_pointer, void* dw_pointer, void* dbias_pointer, uint64_t lanes, Stream& stream) const;

    DirectConv1d::DenseBackwardSpec spec_;
    DirectConv1d::DenseBackwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel finish_;  // no module without filter_gradient
    uint32_t min_values_per_lane_ = 0;  // 0: the default rule
    double resident_grid_multiple_ = 1.0;
};

}  // namespace ThorImplementation
