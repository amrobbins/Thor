#pragma once

// Source generator for Thor's direct 1D convolution kernels (no GEMM lowering, no padded batch): convolutions with few
// channels per group, which are bound by memory, not arithmetic. So far: forward, depthwise (channels == groups), on
// packed ragged values (below); forward, depthwise and grouped, on dense [N, C, W] (DenseForwardSpec); backward,
// depthwise, on dense [N, C, W] (DenseBackwardSpec). Past 64 taps the ragged depthwise kernels are the wide forms
// (isWide, RaggedWideBackwardPlan), which are bound by arithmetic.
//
// The ragged kernel reads the layer's own layout: packed values [A, C] (value major, channels last) and the device
// row offsets [rows + 1]. Stride is 1 and each row keeps its length:
//
//   y[t, c] = epilogue(sum over k < R of filter[c, k] * x[t - pre_padding + k * dilation, c])
//
// where a tap outside t's row reads zero. Nothing is packed, padded or zeroed beforehand, values past the active ones
// are never read into a result, and the cost follows the active values.
//
// Layout of the work:
//   - A strand is one thread: a packet of P adjacent channels (one aligned load of up to 16 bytes) of one lane.
//     A lane takes lane_slots consecutive threads: C / P of them with gather taps; with window taps that count
//     rounded up to whole warps, the threads past C / P idle (see Taps::WINDOW).
//   - A lane is values_per_lane consecutive values. A strand finds the row holding its lane's first value by binary
//     search in the offsets, then walks its values, moving to the next row as it crosses row ends.
//   - The filter taps and the epilogue's per-channel operands of the strand's P channels are read once, into registers.
//   - Per value: the taps (see Taps), P * R multiply-adds in FP32 in a fixed order, the epilogue, one packet store.
//     Addresses step by one value's elements; the loop has no multiply.
//
// The two tap forms sum the same products in the same order, so their results are bitwise equal.
//
// The geometry, the dtypes and the epilogue are constants of the source (NVRTC specializes on them). The active value
// count, the row count and values_per_lane are launch arguments.
//
// The fold (RaggedForwardSpec::fold) is the same kernel summing R planes instead of weighting one: the second half of
// a channel-mixing convolution on ragged values, whose first half is one GEMM. Shifting a value along its row and
// mixing its channels commute, so with W [C_in, R * C_out] holding tap k's filter in columns k * C_out ...,
//
//   P = X [A, C_in] x W            every tap's products at every value, straight from the packed values
//   y[t, c] = epilogue(sum over k < R of P[t - pre_padding + k * dilation, k * C_out + c])
//
// with a tap outside t's row reading zero. Each element of P is read once and each output written once: (R + 1) * |y|
// bytes, and no filter.

#include "DeepLearning/Implementation/Tensor/DataType.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation::DirectConv1d {

// What is applied to the convolution's FP32 result before it is stored: per-channel tensor operands (each [C], read
// once per strand) and C++ text over them. Placeholders in statements and result:
//   {acc}  the convolution result (float)        {eN}  channel operand N (float)
//   {j}    a suffix unique to the packet element, for names the statements declare
struct Epilogue {
    std::vector<DataType> channel_operands;
    std::vector<std::string> statements;
    std::string result = "{acc}";
    // For the backward kernels. derivative: d result / d {acc} as C++ text over {acc} and {eN}; empty means 1 (then
    // the backward does not recompute the convolution). bias_operand: the operand that is added to {acc} before
    // anything else, whose gradient is therefore the sum of the pre-activation gradients; -1 for none.
    std::string derivative;
    int bias_operand = -1;
    // Statements the derivative needs first, over {acc}, {eN} and {j} as the forward's statements are. The backward
    // kernels replace {j} by a suffix of their own for each place they take the derivative.
    std::vector<std::string> derivative_statements;
    // d result / d {acc} written from the result instead: C++ text over {y}, the result as it was stored (float), and
    // {eN}. Empty where the result does not determine the derivative (GELU: not monotonic). For a backward that
    // neither recomputes {acc} nor is handed it (the unfold with DerivativeFrom::RESULT).
    std::string result_derivative;
    // Statements result_derivative needs first, over {y}, {eN} and {j} as derivative_statements are over {acc}.
    std::vector<std::string> result_derivative_statements;
    // Value operands: tensors [A, C] of these dtypes, read at the output's own value (one packet a value), {vN} in
    // statements and result. The wide ragged forward (RaggedForwardSpec, past kMaxKernelWidth taps) and the dense
    // channels-last one ([N, W_out, C] there) take them: a backward's first kernel is that forward with dY as a value
    // operand and dY * derivative as its result.
    std::vector<DataType> value_operands;

    static Epilogue none();
    static Epilogue bias(DataType bias_dtype);
    static Epilogue biasRelu(DataType bias_dtype);
};

// How a strand gets a value's R taps.
enum class Taps {
    // R packet loads per value. Any dilation.
    GATHER,
    // One packet load per value: the other R - 1 taps are the previous values' loads, kept decoded in registers
    // (R * P floats, rotated by unrolling the loop over R phases rather than by moving them). The window is loaded
    // afresh (R - 1 loads, issued together) at a lane's first value and at each row's first value. Dilation 1 and
    // R >= 2 only.
    // A thread that reloads at a row's start leaves the unrolled loop and re-enters it at phase 0. Threads of a warp
    // that are in different lanes meet row starts at different values, and the ones that left then wait for the
    // others to finish their run. So a warp must not mix lanes: each lane takes whole warps.
    //
    // With values_per_step = V > 1 a strand takes V values per pass: their V newest packets are loaded before any is
    // used, so V loads are in flight per thread instead of one, and the V results are summed side by side (tap k of
    // all V, then tap k + 1), so the V chains of multiply-adds overlap each other and the loads. The window has
    // V * ceil((R + V - 1) / V) slots and the loop is unrolled over that many / V phases. A pass at the end of a row
    // or lane computes the values past it too and does not store them. Each result is the same sum in the same
    // order as with V = 1: bitwise equal.
    WINDOW,
    // The dense channels-last forward's walk (ChannelsLastForwardSpec) on ragged rows: a strand holds its filter and a
    // pass's window, takes values_per_step outputs a pass, and moves the window down in its registers between passes, so
    // that a lane loads each value it reads once. Any dilation: the outputs of a row's part in the lane are walked in
    // `dilation` runs, each `dilation` apart. To kMaxChannelsLastKernelWidth taps. Every run starts with the R - 1 loads a
    // pass before it would have left, issued together. A lane takes whole warps, as with window taps.
    WALK,
};

struct RaggedForwardSpec {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DataType offsets_dtype = DataType::UINT32;
    uint64_t channels = 0;      // C: input channels == output channels == groups
    uint32_t kernel_width = 0;  // R
    uint32_t dilation = 1;
    // Zeros before each row, 0 ... dilation * (R - 1). Causal: dilation * (R - 1). Same: dilation * (R - 1) / 2.
    uint32_t pre_padding = 0;
    Epilogue epilogue;
    Taps taps = Taps::GATHER;
    // Tuning: the most channels a strand takes (1, 2, 4 or 8). Fewer means fewer registers per thread, so more
    // threads resident, and more loads and stores per byte.
    uint32_t max_packet_elements = 8;
    // Tuning, window and walk taps: the values a strand takes per pass of its loop (1, 2, 4, 8 or 16). See Taps::WINDOW
    // and preferredValuesPerStep.
    uint32_t values_per_step = 1;
    // The fold: x is [A, R * C], a plane of C channels for each tap, and an output is the sum of its R taps, ascending,
    // tap k taken from plane k:
    //   y[t, c] = epilogue(sum over k < R of x[t - pre_padding + k * dilation, k * C + c])
    // There is no filter (the kernel has no filter argument; filter_dtype is not read) and no multiply. Gather taps
    // only: no two outputs share a load.
    // A fold holds nothing per tap, so it takes filters up to kMaxFoldKernelWidth wide. Past kMaxKernelWidth its taps
    // are a loop over chunks of kFoldTapChunk taps (a chunk's loads issued together, then added in ascending order)
    // instead of R statements: the same sum in the same order, and a source that does not grow with R.
    bool fold = false;
    // A fold's planes laid by group (a grouped convolution's, from a GEMM by column group): 0 or C for one group, the
    // layout above; otherwise m, the channels a group, which divides C, and plane k of channel c is at column
    //   (c / m) * R * m + k * m + c mod m
    // of its value: group by group, each group's R planes of m channels together. A packet stays within a group, so the
    // packet size also divides m (one channel at a time when m is odd).
    uint64_t fold_group_channels = 0;
    // A fold only: a chunk of a wider fold, so that a wide filter's planes can be made and summed a few taps at a time
    // (planes that fit the GPU's L2 move about 1.5 times faster than ones that do not). kernel_width is the chunk's
    // taps and x holds its planes alone, [A, kernel_width * C]. The chunk's first tap is a launch argument, so one
    // kernel serves every chunk of its size: its tap k is the whole filter's tap first_tap + k and reads the value at
    //   t - pre_padding + (first_tap + k) * dilation
    // pre_padding is the whole filter's (it is not bounded by this chunk's taps).
    bool tap_chunk = false;
    // A fold only: the sums start from s [A, C] (FP32, a kernel argument), the running sum of the chunks before this
    // one, instead of with the first tap. A chunk that is not the last has no epilogue and an FP32 output, which is
    // that sum (it may be s itself). Adding the taps a chunk at a time, ascending, is the same FP32 sum in the same
    // order as one fold of them all: the result is bitwise equal.
    bool running_sum = false;
    // A fold only, for training: also store {acc}, the sum before the epilogue, to a second output z [A, C] in the
    // output dtype. It is what the unfold takes the epilogue's derivative at where the result does not give it
    // (DerivativeFrom::PREACTIVATION): one more packet store per value, (R + 2) * |y| bytes.
    bool keep_preactivation = false;
    // A wide filter (isWide) and walk taps only: tap k is weighted by the filter's tap R - 1 - k. With pre_padding set to
    // dilation * (R - 1) minus the convolution's, the kernel run on dZ is the convolution's input gradient.
    bool reversed_filter = false;
};

// A filter past kMaxKernelWidth taps with gather taps, and not a fold: the wide form, for what walk taps do not reach. A
// strand holds no tap. Its filter argument is the filter by tap in FP32, [R, C] (tap k of channel c at
// k * C + c: FilterPlanesSpec with one input channel, C output channels and an FP32 output makes it from [C, 1, R]),
// so that a tap's weights for a packet of channels are one aligned load beside the tap's packet of x, and a warp's
// loads of either are contiguous. The taps are a loop over chunks of kWideTapChunk: a chunk's loads of x and of the
// filter are issued together (those of x checked at a row's ends), then multiplied and added in ascending order,
// starting from tap 0's product: the sum the narrower kernels make, in their order. Gather taps, any dilation. A
// packet is at most kWidePacketElements channels.
// At dilation 1, values_per_step = V > 1 takes V values of one row a pass: between them they read a chunk's taps at
// taps + V - 1 values, so those loads (decoded once) and the chunk's of the filter serve taps * V * P multiply-adds,
// the V sums side by side. Where a row or a lane has fewer than V values left, the pass computes V and stores the ones
// left (measured on zip 1915, where those went one value at a time: a batch of uniform row lengths ran slower than
// full rows of 2.5 times the values). Every sum keeps its order: bitwise equal to V = 1.
[[nodiscard]] bool isWide(const RaggedForwardSpec& spec);

struct RaggedForwardSource {
    std::string source;
    std::string kernel_name;
    uint32_t packet_elements = 0;   // P
    uint64_t packets_per_row = 0;   // C / P: working strands per lane
    uint64_t lane_slots = 0;        // threads per lane: packets_per_row, or that rounded up to whole warps (window)
    uint32_t input_packet_bytes = 0;
    uint32_t output_packet_bytes = 0;
    uint32_t values_per_step = 1;   // V
    uint32_t window_slots = 0;      // window taps: packets a strand keeps decoded
};

// The widest filter of the kernels that hold their taps in registers (every kernel but the fold, the unfold, the wide
// ragged depthwise kernels, and the dense channels-last ones, which go further: kMaxChannelsLastKernelWidth).
inline constexpr uint32_t kMaxKernelWidth = 64;
// The widest filter of the dense channels-last kernels (ChannelsLastForwardSpec, ChannelsLastBackwardSpec), which hold
// their taps in registers too: a strand of the forward holds a channel's taps and its window, 2 * 96 + 15 floats at 16
// outputs a pass, beside the 30 or so registers of its addresses, of the 255 a thread has.
inline constexpr uint32_t kMaxChannelsLastKernelWidth = 96;
// The widest filter of a fold and of its unfold (RaggedForwardSpec::fold). With the dilation's limit of 2^20 a row's
// receptive field still fits pre_padding's 32 bits.
inline constexpr uint32_t kMaxFoldKernelWidth = 4096;
// Taps a wide fold loads together.
inline constexpr uint32_t kFoldTapChunk = 16;
// The widest ragged depthwise filter (isWide), the fold's limit: a mixing convolution and a depthwise one take the
// same widths.
inline constexpr uint32_t kMaxWideKernelWidth = kMaxFoldKernelWidth;
// Taps a wide depthwise kernel loads together: a packet of x and one of the filter each.
inline constexpr uint32_t kWideTapChunk = 8;
// Values a wide depthwise kernel takes a pass at dilation 1 (preferredValuesPerStep), and the most channels its strands
// take. Measured on an RTX 5090 (zip 1914) at one value a pass and four channels: every tap of every value a load of x
// and one of the filter, 2 T multiply-adds a second where the kernel that holds 63 taps makes 9 (768 channels, 65 taps,
// BF16, full rows: 52 us against 10.6 at 63 taps), and FP32 slower than BF16: bound by its loads. With V values a pass
// a chunk's loads serve V values. These two settings are not measured.
inline constexpr uint32_t kWideValuesPerStep = 8;
inline constexpr uint32_t kWidePacketElements = 2;
// Taps a strand of the wide filter gradient sums (RaggedWideFilterGradientSpec).
inline constexpr uint32_t kWideGradientTapChunk = 16;

// Throws std::invalid_argument for a spec the kernel does not cover.
void validate(const RaggedForwardSpec& spec);

// Whether Taps::WINDOW covers the spec's geometry (dilation 1, 2 <= R <= kMaxKernelWidth).
[[nodiscard]] bool windowTapsApply(const RaggedForwardSpec& spec);

// Whether Taps::WALK covers the spec: no fold, at most kMaxChannelsLastKernelWidth taps.
[[nodiscard]] bool walkTapsApply(const RaggedForwardSpec& spec);

// Threads per lane for the spec: C / P, rounded up to a multiple of the warp size for window and walk taps.
[[nodiscard]] uint64_t laneSlots(const RaggedForwardSpec& spec);

// The tap form to use for the spec's geometry, from measurements (RTX 5090, at the packet sizes
// packetElements picks, on 1000, 1022 and 1024 channels): window taps from 4 taps up, where they ran from 4% slower to
// 12% faster at 4 taps (faster in 17 of 20 rows), 2-17% faster at 8 and 4-53% faster at 31. Gather taps at 2 and 3
// taps (not measured at these packet sizes); wherever window taps do not apply; and where whole warps per lane would
// leave more than a quarter of a lane's threads idle (few channels).
// From kWalkMinTaps taps walk taps to the widest filter they take, then the wide form (gather). Under a dilation from
// kWalkMinTapsDilated, and past kWalkSmallDilation from kWalkMinTapsFarApart: a lane is a run of values for each step of the
// dilation, so a large one leaves few lanes (169 blocks of 680 at a dilation of 64). Measured (zips 2576 and 2577; 512 channels, 32 rows of 800 (1024 at 31 taps), full
// rows / uniform lengths, bias + ReLU, us; the form before -> walk taps):
//   taps               before    BF16                                FP32
//   7                  window    35.1 / 14.4 -> 35.3 / 14.4          74.3 / 29.6 -> 75.4 / 29.4      (window stays)
//   15                 window    34.9 / 14.3 -> 34.5 / 14.5          76.3 / 30.3 -> 78.0 / 30.5      (window stays)
//   23                 window    35.9 / 16.1 -> 35.2 / 15.0          77.2 / 31.5 -> 78.6 / 30.8
//   31                 window    47.0 / 28.2 -> 46.2 / 27.9          103.9 / 59.4 -> 103.2 / 59.1
//   33                 window    37.7 / 18.5 -> 35.8 / 16.9          79.6 / 32.0 -> 78.4 / 31.9
//   39                 window    38.0 / 19.6 -> 36.2 / 18.4          80.7 / 32.3 -> 80.7 / 32.9
//   47                 window    50.0 / 27.2 -> 40.0 / 20.7          81.7 / 35.1 -> 83.1 / 33.7
//   51                 window    48.7 / 27.0 -> 39.4 / 20.5          80.5 / 34.2 -> 80.7 / 32.2
//   63                 window    55.0 / 30.7 -> 43.0 / 23.2          82.7 / 35.0 -> 82.8 / 32.5
//   75                 wide      136.0 / 68.8 -> 45.5 / 25.8         209.4 / 103.7 -> 82.5 / 34.9
//   87, dilation 2     wide      506.6 / 221.1 -> 50.9 / 30.7        849.4 / 359.7 -> 81.1 / 38.3
//   3, dilation 2      gather    34.6 / 14.3 -> 35.1 / 14.7          74.5 / 28.9 -> 77.3 / 29.5      (gather stays)
//   3, dilation 64     gather    34.0 / 14.5 -> 59.7 / 27.8          69.0 / 29.5 -> 89.9 / 33.2      (gather stays)
//   7, dilation 4      gather    36.4 / 16.7 -> 35.9 / 14.6          102.1 / 35.1 -> 80.3 / 29.0
//   7, dilation 16     gather    34.3 / 17.3 -> 37.4 / 25.2          82.7 / 33.3 -> 72.8 / 31.5       (gather stays)
//   15, dilation 2     gather    46.9 / 22.7 -> 35.3 / 14.3          117.9 / 55.4 -> 73.7 / 29.9
// Dilations between 4 and 16 are not measured.
inline constexpr uint32_t kWalkMinTaps = 23;
inline constexpr uint32_t kWalkMinTapsDilated = 7;
inline constexpr uint32_t kWalkSmallDilation = 8;
inline constexpr uint32_t kWalkMinTapsFarApart = 15;
[[nodiscard]] Taps preferredTaps(const RaggedForwardSpec& spec);

// The filter taps a strand holds in registers, P * R, at most. Measured on an RTX 5090 (1024 channels,
// 4 and 8 taps, both tap forms): at 16, a 13%-active batch ran 10-15% faster than at 32 and 42% faster than at 64,
// because more threads fit on the device; full rows ran between 1% slower and 10% faster. At 4 the short batch was
// 25% slower again. At 31 taps (window taps) one channel per strand beat two by 3-5% on full rows and 23-25% on
// short batches.
inline constexpr uint32_t kPacketTapBudget = 16;

// Channels per strand: the largest power of two that divides C, keeps the input and output packets within 16 bytes,
// keeps P * R within kPacketTapBudget (one channel when R alone exceeds it), and is at most max_packet_elements.
// A fold holds no filter taps, so the tap budget does not bound its packets.
[[nodiscard]] uint32_t packetElements(const RaggedForwardSpec& spec);

// Values per pass for the spec's geometry: 1 without window taps, else 4 up to 8 taps and 8 above. Measured on an RTX
// 5090 (zip 1830; 1, 2, 4 and 8 on 11 window geometries, two dtypes, four row-length mixes: 88 timings). Time over the
// best setting of each timing, geometric mean: this rule 1.006 (worst 1.07), one value per pass 1.062 (worst 1.80); over
// one value per pass the rule averages 0.947 and is never more than 5 % slower. Where it matters: 512 channels, 31 taps,
// BF16, full rows, 81.2 us at 1, 58.8 at 2, 50.6 at 4, 47.6 at 8 (a copy of the same bytes: 43.4); FP32 111.6, 101.5,
// 101.2, 102.8. At 4 to 8 taps the gain is 1-5 % on full rows and up to 20 % on short ones at 8 taps.
[[nodiscard]] uint32_t preferredValuesPerStep(const RaggedForwardSpec& spec);

// Kernel arguments, in order: x, offsets, filter (not for a fold; const float*, by tap, for a wide filter), const
// float* s (with running_sum), one pointer per channel operand, one per value operand, y, z (with keep_preactivation),
// then unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane, and unsigned int
// first_tap (with tap_chunk).
// A launch covers lanes * lane_slots threads. A fold's kernel is named thor_direct_conv1d_ragged_fold.
[[nodiscard]] RaggedForwardSource emitRaggedForward(const RaggedForwardSpec& spec);

// ---------------------------------------------------------------------------------------------------------------------
// The NCW kernels (this one and DenseBackwardSpec's) are kept, though no layer runs them: Convolution1d is
// channels-last, and its dense kernels are the channels-last ones below. They are fast where a channel's positions
// being adjacent pays (a packet is positions of one channel: one load serves several taps), and are measured beside
// the channels-last kernels by thor_conv1d_kernel_compare.
//
// Dense [N, C, W] (NCW), forward, depthwise or grouped. With cg input channels and m output channels per group
// (depthwise: cg = m = 1), output channel co belongs to group co / m and reads input channels (co / m) * cg + ci:
//
//   y[n, co, wo] = epilogue(sum over ci < cg, k < R of
//                           filter[co, ci, k] * x[n, (co / m) * cg + ci, wo * stride - pre_padding + k * dilation])
//
// where a tap outside [0, W_in) reads zero. output_width is the caller's (ConvolutionSpatial1d::outputWidth); zeros
// after a row are implied by it. The sum runs over ci, then k, both ascending.
//
// This layout is contiguous along W, so the work is laid out along W:
//   - A strand is one thread: packet q of the output rows of one channel, P adjacent positions (one aligned store of
//     up to 16 bytes). Consecutive threads take consecutive packets of the same row, so a warp reads and writes
//     contiguous memory.
//   - A lane is rows_per_lane consecutive batch items, all output channels: C_out * W_out / P threads. A strand walks
//     its lane's batch items; its channel does not change, so its cg * R filter taps and the per-channel operands
//     are read once, into registers.
//   - Per batch item, for each of the group's cg input rows: the aligned input packets that hold the taps of the P
//     outputs (two for 4 taps at stride 1 and 8 positions per packet; they overlap the neighbouring threads'
//     packets) and P * R multiply-adds in FP32. Then the epilogue and one packet store.
//   - P divides W_in and W_out, so every row starts on a packet boundary and a packet is wholly inside its row or
//     wholly outside it. Which packets are inside depends only on q: a strand decides once.
struct DenseForwardSpec {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    uint64_t channels = 0;            // C_out: output channels. Groups = C_out / outputs_per_group.
    uint64_t channels_per_group = 1;  // cg: input channels per group. C_in = groups * cg.
    uint64_t outputs_per_group = 1;   // m: output channels per group
    uint64_t input_width = 0;   // W_in
    uint64_t output_width = 0;  // W_out
    uint32_t kernel_width = 0;  // R
    uint32_t stride = 1;
    uint32_t dilation = 1;
    uint32_t pre_padding = 0;   // zeros before each row, 0 ... dilation * (R - 1)
    Epilogue epilogue;
    // Tuning: the most positions a strand takes (1, 2, 4 or 8).
    uint32_t max_packet_elements = 8;
};

struct DenseForwardSource {
    std::string source;
    std::string kernel_name;
    uint32_t packet_elements = 0;  // P
    uint64_t lane_slots = 0;       // threads per lane: C_out * W_out / P
    uint64_t input_channels = 0;   // C_in
    uint32_t input_packets = 0;    // aligned input packets one output packet reads, per input row
    uint32_t input_packet_bytes = 0;
    uint32_t output_packet_bytes = 0;
};

// The most filter taps one output channel may have (cg * R): a strand holds them all in registers.
inline constexpr uint64_t kMaxTapsPerOutput = 256;

void validate(const DenseForwardSpec& spec);

// Positions per strand: the largest power of two that divides W_in and W_out, keeps the input and output packets
// within 16 bytes, and is at most max_packet_elements.
[[nodiscard]] uint32_t packetElements(const DenseForwardSpec& spec);

// Kernel arguments, in order: x, filter, one pointer per channel operand, y, then
// unsigned int active_rows (batch items), unsigned int rows_per_lane. A launch covers lanes * lane_slots threads.
[[nodiscard]] DenseForwardSource emitDenseForward(const DenseForwardSpec& spec);

// ---------------------------------------------------------------------------------------------------------------------
// Dense [N, W, C] (channels last), forward, depthwise, at any stride, dilation and padding:
//
//   y[n, wo, c] = epilogue(sum over k < R of filter[c, k] * x[n, wo * stride - pre_padding + k * dilation, c])
//
// where a tap outside [0, W_in) reads zero. output_width is the caller's (ConvolutionSpatial1d::outputWidth); zeros
// after a row are implied by it. The sum runs over k ascending, in FP32. The filter is [C, R, 1], tap k of channel c at
// c * R + k (the same bytes as the ragged kernels' [C, 1, R]).
//
// Rows are uniform, so nothing is read to find them: no offsets, no row lookup.
//
//   - A strand (thread) owns P adjacent channels (packetElements) and holds their P * R filter taps and its operands
//     in registers. A lane is a run of steps_per_lane outputs of one row that are one walk step apart, and takes
//     C / P strands: a warp's loads and stores are adjacent channels of one position, contiguous.
//   - The walk. With g = gcd(stride, dilation), a walk step is dilation / g outputs (ChannelsLastWalk::phase_step),
//     so that the taps of one output are the taps of the output a step before moved by stride / g tap slots
//     (slot_shift; a tap slot is `dilation` positions). A row's outputs split into phase_step phases by
//     wo % phase_step, each walked on its own. At dilation 1, or where the dilation divides the stride, a step is the
//     next output.
//   - A strand keeps the taps it has loaded, decoded, in registers: a pass takes values_per_step outputs, loads the
//     values_per_step * slot_shift packets not seen yet (fewer where the stride skips positions) and keeps the newest
//     R - slot_shift for the next pass. So a lane loads each input packet it reads once; its first pass loads the
//     R - slot_shift slots a pass before it would have left, too.
//   - Every load is of a position of the strand's own row, or is not made (zero): nothing outside the active rows is
//     read, and nothing outside their outputs written.
struct ChannelsLastForwardSpec {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    uint64_t channels = 0;      // C
    uint64_t input_width = 0;   // W_in
    uint64_t output_width = 0;  // W_out
    uint32_t kernel_width = 0;  // R, 1 ... kMaxChannelsLastKernelWidth
    uint32_t stride = 1;
    uint32_t dilation = 1;
    uint32_t pre_padding = 0;  // zeros before each row, 0 ... dilation * (R - 1)
    Epilogue epilogue;
    // Tuning: outputs a strand takes per pass (1, 2, 4, 8 or 16); 0: preferredValuesPerStep, which takes at most 8
    // (16 is there to be measured).
    uint32_t values_per_step = 0;
    // Tuning: the outputs of a pass whose sums are taken side by side, a tap of each in turn (1, 2, 4, 8 or 16, at most the
    // pass; the same bits); 0: preferredSumsTogether.
    uint32_t sums_together = 0;
    // Tuning: the most channels a strand takes (1, 2, 4 or 8).
    uint32_t max_packet_elements = 8;
    // Tap k is weighted by the filter's tap R - 1 - k. At stride 1, with pre_padding set to dilation * (R - 1) minus the
    // convolution's and the widths exchanged, the kernel run on dZ is the convolution's input gradient.
    bool reversed_filter = false;
};

// How a row is walked (see ChannelsLastForwardSpec).
struct ChannelsLastWalk {
    uint32_t phase_step = 1;   // outputs a walk step apart: dilation / gcd(stride, dilation)
    uint32_t slot_shift = 1;   // tap slots a walk step moves: stride / gcd(stride, dilation)
    uint64_t phases = 1;       // phases that hold an output: min(phase_step, W_out)
    uint64_t phase_steps = 0;  // walk steps of phase 0, the longest: ceil(W_out / phase_step)
};

struct ChannelsLastForwardSource {
    std::string source;
    std::string kernel_name;
    uint32_t packet_elements = 0;  // P
    uint64_t lane_slots = 0;       // threads per lane: C / P
    ChannelsLastWalk walk;
    uint32_t values_per_step = 0;  // V
    uint32_t window_slots = 0;     // tap slots a pass spans: (V - 1) * slot_shift + R
    uint32_t kept_slots = 0;       // of them, kept from the pass before: R - slot_shift, or 0
    uint32_t input_packet_bytes = 0;
    uint32_t output_packet_bytes = 0;
};

void validate(const ChannelsLastForwardSpec& spec);

[[nodiscard]] ChannelsLastWalk channelsLastWalk(const ChannelsLastForwardSpec& spec);

// Channels per strand: the largest power of two that divides C, keeps the input and output packets within 16 bytes,
// keeps P * R within kPacketTapBudget (one channel when R alone exceeds it), and is at most max_packet_elements.
[[nodiscard]] uint32_t packetElements(const ChannelsLastForwardSpec& spec);

// The decoded input values a strand may hold across a pass (window slots times P). Not measured.
inline constexpr uint32_t kChannelsLastWindowBudget = 96;

// Stride 1 with the width kept is the ragged depthwise kernels' shape too (N uniform rows), so one of the two runs it.
// Measured on an RTX 5090 (N 16, C 512, W 2048, the forward's time over the ragged kernels', BF16 / FP32):
//
//   zip 2062   1, 3, 4, 7 taps 0.96 to 1.01 / 0.99 to 1.01; at 3 taps C 64 0.83 / 0.95, C 256 0.92 / 0.98,
//              N 1 0.81 / 0.95, C 3 0.73 / 0.74, dilation 8 1.02 / 0.72; 4 taps at dilation 4 0.98 / 0.69
//              (the ragged kernels gather their taps under a dilation)
//   zip 2068   15 taps 0.99 / 0.97      23 taps 0.98 / 0.96
//              31 taps 0.95 / 0.97; N 32 of W 1024 0.94 / 0.97
//              47 taps 0.79 / 0.99
//              63 taps 1.08 / 0.94; C 768, N 8 1.14 / 0.97
//              at dilation 2: 7 taps 0.93 / 0.91, 15 taps 0.78 / 0.68, 31 taps 0.46 / 0.31
//
// Under a dilation this kernel's time does not change (31 taps: 44.7 / 98.2 us at dilation 1, 44.3 / 94.8 at 2), and that of
// the ragged kernels that gather their taps doubles and triples. From 51 to 63 taps the ragged window kernel was the faster
// in BF16 on the same tensors until this one took its sums side by side (preferredSumsTogether). Since then, in the layer
// (zip 2573; 32 x 512 x 800, cold; the ragged kernel's -> this one's us): 51 taps 47.0 -> 45.2 in BF16 and 78.8 -> 75.2 in
// FP32, 63 taps 56.0 -> 44.5 and 82.2 -> 72.1, and 51 taps at C 256 29.1 -> 22.5 and 39.8 -> 35.0. So it takes the shape at
// every width it has (denseForwardTakesTheDenseKernel).


// The floats a strand of the forward may hold (its taps and the pass's window) past kMaxKernelWidth taps.
inline constexpr uint32_t kChannelsLastWideHeldBudget = 208;

// Outputs per pass past kMaxKernelWidth taps: 16, halved while the strand would hold more than
// kChannelsLastWideHeldBudget (at stride 1 it never would). Such a strand has more than 168 registers and at most 255
// at any pass, so an SM holds as many of them whatever the pass, and the longer one is fewer round trips to memory.
// Measured (zip 2571; 32 x 512 x 800; 8 -> 16 outputs; us, cold / the same tensors every run): 75 taps 82.6 / 59.9 -> 71.2 /
// 59.1 in BF16 and 85.2 / 79.6 -> 78.7 / 71.9 in FP32; 87 taps 88.7 / 67.8 -> 78.6 / 66.7 and 98.2 / 91.4 -> 84.0 / 77.7; 95
// taps 94.1 / 74.1 -> 82.5 / 71.5 and 93.9 / 88.3 -> 88.3 / 82.3.
// To kMaxKernelWidth taps: 1 where the stride leaves no tap to keep (slot_shift >= R); else the ragged kernels' measured rule
// (4 up to 8 taps, 8 above), halved while the pass's window would pass kChannelsLastWindowBudget.
// Against the NCW forward in one run (zip 2080; C 512, W 2048; this forward's time over the NCW one's at 1, 3, 7, 15,
// 31, 47 and 63 taps, BF16 / FP32):
//   N 16, cold    1.05 1.03 0.97 0.97 0.90 1.08 1.51 / 1.00 1.02 1.04 1.08 1.07 1.12 0.94
//   N 4, in L2    1.17 1.11 1.19 1.36 1.46 1.37 1.47 / 1.16 1.22 1.20 1.26 1.35 1.27 0.96
// At 63 taps in BF16 (73.2 us against 48.6 cold) a strand takes 162 registers, so an SM holds one block of 256 of
// them, and it moves 2 bytes an output.
// 16 outputs a pass (zip 2081; BF16 / FP32 us, 8 -> 16): N 16 cold 55 taps 68.4 / 94.6 -> 61.0 / 96.8, 63 taps 73.0 /
// 95.8 -> 65.2 / 96.8, and 47 taps 48.4 / 102.9 -> 63.0 / 96.3, where the longer pass takes the strand from 128
// registers to 138 and the SM from two blocks to one. N 4 in L2: slower from 23 taps in BF16 (31 taps 9.65 -> 10.32,
// 47 taps 12.96 -> 14.75, 63 taps 16.95 -> 17.87), level to 12 % slower in FP32. Not a rule: it gives 11 % cold on the
// two rows that hold one block an SM and loses in L2.
// Those two rows take blocks of 128 threads (ChannelsLastDirectConv1dForward): 3 blocks an SM, 384 strands for 256.
// Measured (zip 2083; 256 -> 128, BF16 / FP32 us): N 16 cold 55 taps 68.6 / 94.3 -> 57.5 / 99.9, 63 taps 73.0 / 96.0
// -> 61.2 / 101.9; N 16 on the same tensors 50.9 / 91.8 -> 45.8 / 79.1 and 54.6 / 91.9 -> 50.1 / 80.1; N 4 in L2
// 16.07 / 17.75 -> 14.93 / 16.59 and 17.07 / 19.09 -> 16.32 / 17.82. Blocks of 64 are the same as of 128. At 15 to 47
// taps, where blocks of 256 are two or more an SM, 128 is within 4 % either way at N 16, level to 8 % faster cold at N
// 4, and from 10 % faster to 7 % slower in L2 at N 4 and at N 1: not taken there.
// More channels a strand past 8 taps was measured too (zip 2083: 2 and 4 at 9 to 31 taps, by a tap budget the spec
// had for it): 3 to 9 % faster at 2 channels at 9 to 15 taps in BF16 at N 16 on the same tensors, 3 to 59 % slower in
// L2 at N 4 and at N 1 at every tap count, and from 23 taps a strand of 2 channels takes 128 registers or more. Not
// kept: the row of the batch that costs more than NCW's from 15 taps is not the packet.
// By the batch (zip 2081; N 1, 2 and 4 in L2, BF16, least squares; us): the part that does not shrink is 1.9, 1.7,
// 2.5, 1.9, 3.6, 4.8 and 5.1 here against 0.9, 0.9, 1.1, 1.3, 1.6, 2.1 and 2.5 for NCW, and a row of the batch 0.67,
// 0.71, 0.77, 1.22, 1.52, 2.06 and 2.98 against 0.73, 0.79, 0.84, 0.88, 1.25, 1.81 and 2.28: both, from 15 taps.
// It is not the lanes' length (zip 2086, a lane's length set; BF16 us, cold / in L2). Longer lanes than the launch's
// take longer at every batch: N 1 at 15 taps 3.21 / 3.28 in the launch's 256 lanes, 3.94 / 3.93 in 64 and 5.93 / 5.95
// in 32; N 4 at 31 taps 13.20 / 9.60 in its 148, 13.91 / 10.49 in 128 and 18.70 / 12.39 in 64. The shortest lanes a
// launch allows, which are not whole passes, were 3 to 5 % faster than the launch's own at N 4 from 31 taps (168
// lanes for 148: 12.71 / 9.22 at 31 taps and 15.37 / 12.28 for 16.06 / 12.98 at 47; 128 for 116 at 63 taps: 18.51 /
// 15.76 for 19.25 / 16.25), which is not followed up; at N 16 a set length launched more blocks than the device
// holds (352 for 340 at 31 and 47 taps, 512 for 510 at 63) and took 24 to 36 % longer cold.
[[nodiscard]] uint32_t preferredValuesPerStep(const ChannelsLastForwardSpec& spec);

// The sums taken side by side at the rule's pass. A sum is a chain of R multiply-adds, each waiting for the one before (4
// cycles), so a thread that takes one chain after another issues one in 4 cycles at best, and an SM that holds 8 warps of
// it (75 taps) is at most half busy: 17 T multiply-adds a second were measured there with the tensors in L2, of the 52 the
// device has (zip 2571, 32 x 512 x 800, BF16, 59 us). Four chains side by side leave nothing to wait for. Through zip 2571
// every output but the first had its chain under a question of its own (is it the lane's?), and the compiler does not mix
// chains across those; in the backward the same questions cost a checked pass 1.45 to 1.85 times from 15 taps (below). Now
// the sums ask nothing and the stores do. To 8 taps one at a time, as before: the bytes bound those. Measured (zip 2573; one ->
// four together; us, cold / the same tensors every run; 32 x 512 x 800, then cold 4 x 512 x 2048):
//   taps        BF16                                            FP32
//   15     34.5 / 14.6 -> 34.3 / 13.6     11.0 -> 10.5     74.5 / 35.2 -> 74.6 / 34.1     21.4 -> 21.6
//   31     35.0 / 21.4 -> 34.9 / 18.8     13.3 -> 11.9     75.2 / 38.9 -> 74.5 / 36.7     21.2 -> 21.0
//   47     38.7 / 28.2 -> 36.0 / 24.0     16.4 -> 14.4     79.7 / 44.6 -> 76.6 / 39.2     22.8 -> 20.9
//   63     58.3 / 45.6 -> 45.2 / 35.1     19.1 -> 15.5     78.5 / 59.7 -> 76.7 / 49.4     24.8 -> 22.1
//   75     71.0 / 58.9 -> 49.0 / 41.4     24.1 -> 18.2     78.7 / 71.4 -> 76.4 / 56.2     28.7 -> 24.1
//   95     82.3 / 71.6 -> 55.7 / 50.2     28.0 -> 21.4     88.3 / 82.6 -> 76.7 / 64.5     33.3 -> 27.9
// Eight together are within 2 % of four on every row. (The positions of dX, whose sums are made and stored one after another
// with no question between them, gained at most 4 % from the same order, from 75 taps in BF16: the compiler mixes those.)
[[nodiscard]] uint32_t preferredSumsTogether(const ChannelsLastForwardSpec& spec, uint32_t values_per_step);

// Kernel arguments, in order: x, filter, one pointer per channel operand, one per value operand, y, then unsigned int
// active_rows (batch items) and unsigned int steps_per_lane (at least 1). A launch covers lanes * lane_slots threads, with
// lanes = active_rows * walk.phases * ceil(walk.phase_steps / steps_per_lane).
[[nodiscard]] ChannelsLastForwardSource emitChannelsLastForward(const ChannelsLastForwardSpec& spec);

// The steps a lane of a dense channels-last kernel (forward or backward) takes of a run of run_steps steps (one phase
// of one row), from two lane lengths of its launch: the shortest it allows (the even split of every step over the
// blocks the device holds at once, or the floor on a lane's length) and the one it prefers (the even split over the
// blocks it means to fill; the shortest where it means to fill them all):
//   - As many lanes to a run as make them no longer than the preferred lane, but no more than are no shorter than the
//     shortest, of one length but the last. More than that (the launches through zip 2066 rounded the count up) can
//     launch more blocks than the device holds, and those start as the first blocks end.
//   - Then set by its passes, each at the cost of pass_steps steps. warm_up_steps is the steps before a lane's own
//     that it needs (the backward's dX; 0 for the forward). A lane that is one pass with those is that pass:
//     pass_steps - warm_up_steps steps. A longer one starts whole passes early and is lengthened to whole passes, so
//     the same passes take more steps and the run fewer lanes.
// Measured on an RTX 5090, the dense backward before and after the first rule with the preferred lane the shortest
// (zip 2066 and 2067, BF16 / FP32 us; the kernels' sources did not change, and the blocks an SM are the device's own
// count):
//   C 2048, 3 taps (3 blocks an SM; 512 blocks launched before, 510 held)   307.5 / 539.6 -> 271.4 / 530.4
//   C 1024, 4 taps (2 blocks an SM)                                         159.9 / 285.2 -> 138.5 / 266.2
//   C 1024, 7 taps (4 blocks an SM)                                         155.4 / 293.4 -> 140.9 / 275.5
//   N 128 of W 128, C 512, 3 taps (2 blocks an SM; 384 launched, 340 held)   43.7 /  74.2 ->  35.9 /  72.2
//   N 1, C 512, 3 taps (lanes of 6 steps, not 4)                             13.9 /  15.3 ->  11.4 /  14.0
//   N 16, C 512, W 2048, 3 taps (within the device's blocks before too)      73.4 / 141.6 ->  72.3 / 140.4
// The two parts were not measured apart.
// At least 1 and at most run_steps.
[[nodiscard]] uint64_t channelsLastLaneSteps(uint64_t run_steps,
                                             uint64_t shortest_lane,
                                             uint64_t preferred_lane,
                                             uint32_t pass_steps,
                                             uint32_t warm_up_steps);

// ---------------------------------------------------------------------------------------------------------------------
// Dense channels-last, depthwise, backward: dX, dW and dBias from x and dY, with dZ = dY * derivative(Z) and Z
// recomputed from x. For a stride and a dilation with no common factor (channelsLastBackwardCovers): stride 1 at any
// dilation, and any stride at dilation 1, among others. Strands hold P channels as the forward's; a step is an output.
//
//   - Phases. The outputs of a row split into `dilation` phases by wo % dilation; the taps of phase p's outputs are
//     the positions p * stride - pre_padding + slot * dilation, and step i's taps are slots i * stride ... + R - 1.
//     Every position of the row is a slot of exactly one phase, so dX is written a phase at a time, each element once.
//   - A pass takes V steps (values_per_pass). Every load of the pass comes before any is used: the V * stride tap
//     slots of x the pass before did not hold, and V packets of dY. Then dZ of the V outputs, their terms of dW and
//     dBias, and dX of the pass's V * stride slots: slot i * stride + r has a term from step i at tap r, from step
//     i - 1 at tap r + stride, and so on, so the strand keeps dZ of the last ceil(R / stride) - 1 steps in registers
//     beside the pass's. Slots no output reads get zeros. Every sum keeps its order: bitwise equal for every V.
//   - Steps run from first_step (at most 0: a phase can have positions before its first output's taps) for `steps`
//     steps, the same for every phase: enough for every position and every output. A step that has no output adds
//     nothing; a slot that is not a position of the row is not written.
//   - A lane is a run of one phase's steps of one row. Its dX reads dZ of the ceil(R / stride) - 1 steps before its
//     own (warm_up_steps), so it starts early, and not before the row's first step, since no step before that has an
//     output. A lane of whole passes starts early by whole passes (lead_steps), so that a pass holds early steps or
//     the lane's own and not both; a lane of any other length starts warm_up_steps early, so that its launch can make
//     the two whole passes together: one pass, for the lanes of a small launch (channelsLastLaneSteps). A lane's last
//     pass can run past its steps, taking nothing of those. A whole pass of early steps, all with outputs and with slots in the row, runs a
//     form of its own: the loads and the dZ statements, no dW, no dX and no questions. Lanes run side by side, so
//     what a launch waits for is one lane's early passes, whatever the batch. Measured on an RTX 5090 (C 512, W 2048,
//     BF16, in L2, at 15, 31, 47 and 63 taps; least squares over N 1, 2 and 4, us): the part of dX alone that does not
//     shrink with the batch was 4.8, 6.9, 11.1 and 22.6 with every early pass checked (zip 2079); 4.5, 5.9, 9.2 and
//     16.0 with the whole early passes in this form and every lane starting warm_up_steps early, so that one pass
//     held both (zip 2080); 3.5, 5.6, 10.2 and 14.3 with whole passes (zip 2081), where a row of the batch fell too,
//     1.12, 2.85, 3.53 and 4.80 to 1.28, 2.17, 2.41 and 2.98 (NCW: 1.4 to 3.2 fixed, 1.68, 2.76, 4.25 and 6.32 a
//     row). The backward with dW at N 4 went 13.6, 23.8, 35.5 and 66.3 to 12.9, 20.5, 29.5 and 49.7. Zip 2081 gave
//     every lane whole passes, and lanes shorter than a pass lost by it: 8 x 64 x 128 at 3 taps took two passes of 4
//     for one, dX alone 1.78 -> 2.33 and with dW 3.77 -> 4.55. Two more launches of fewer blocks than the device
//     has SMs were slower with whole passes: 16 x 64 x 2048 at 3 taps took 4 passes a lane of 14 steps and then 5 a
//     lane of 16, 10.6 -> 11.3, and 8 x 64 x 128 at 47 taps 4 passes a lane either way (lanes of 18, then 16),
//     16.4 -> 18.5. The rule gives those lanes whole passes all the same (a set lane length is taken as it is).
//     Lanes of other lengths on such a launch (zip 2086; 16 x 64 x 2048, BF16, in L2, dX and dW at 31, 47 and 63
//     taps, us): the rule's 528 lanes of 64 steps in 132 blocks 17.8, 24.7 and 43.7; 272 lanes of 128 in 68 blocks
//     25.2, 35.4 and 52.4; 144 of 256 in 36 blocks 40.2, 57.7 and 82.6; and the shortest the launch allows, 688 of
//     48 in 172 blocks, two more than the device's 170 SMs at a block each, 34.3, 42.9 and 67.9. Longer lanes take
//     longer, and two blocks that wait for an SM double the launch: the rule's lanes stay.
//     Blocks of fewer threads on the launch with dX alone, whose threads share nothing (zip 2098, by a setter since
//     taken out; in L2, us, 256 threads a block -> 128): 8 x 64 x 128 at 31, 47 and 63 taps 4.8 8.6 12.4 -> 4.0 6.8
//     9.0 (BF16) and 4.7 7.4 10.9 -> 3.7 4.9 6.9 (FP32), and at 1 tap 1.9 -> 1.6 and 1.7 -> 1.5; N 1, C 512 from 31
//     taps 7 to 12 % faster cold; every other row of N 1 and N 4 at C 512 and of 16 x 64 x 2048 within 7 %. 64 and
//     32 threads are within 10 % of 128. The NCW kernel is at 2.0, 2.5 and 3.0 on those three rows of 8 x 64 x 128
//     in BF16. With dW a block's lanes add their sums in the block, 256 threads of them, so the launch a layer
//     makes was not run at another size; a block's size there is a parameter of the sums first.
//   - A checked pass asks what it loads and stores, and not what it computes (zip 2089; the sums of dW from zip
//     2097). A slot outside the row is zeros and its load is not made; dY of a step without an output is zeros. The
//     sums of Z and of dX are the unchecked pass's statements, for every step and slot; dZ of a step without an output
//     is chosen 0, and every step's terms are added to the sums of dW with 0 for dZ of a step that is not the lane's
//     (one choice a channel of a step each). A slot's dX is stored, once every slot's of the pass is summed, where its
//     step is the lane's and it is a position of the row; the sums wait as floats and a packet is made at its store.
//     A checked pass of steps before the lane's own stops after dZ. The values are the ones the questions gave; a
//     sum of dW that is -0, which takes a product under the smallest float, comes out +0.
//     Through zip 2088 a step's sum of Z, its terms of the sums and each slot's sum of dX were each a block of
//     statements under a question. Every pass checked (every_pass_checked: the passes before a lane's own too), its
//     time over the rule's at 1, 3, 7, 15, 31, 47 and 63 taps, BF16, tensors in L2; zip 2086's form, then zip 2089's
//     with the sums of dW under a question a step, then with them as they are now:
//       N 4, C 512     dX and dW  1.03 1.33 1.31 1.36 1.55 1.49 1.72   1.00 1.21 1.18 1.30 1.46 1.37 1.39   0.99 1.21 1.16 1.27 1.32 1.31 1.27
//                      dX alone   1.05 1.24 1.37 1.45 1.69 1.85 1.64   1.03 1.56 1.85 1.23 1.10 1.12 1.09
//                      dW alone   1.21 1.07 1.16 1.24 1.39 1.33 1.38   1.11 1.11 1.16 1.18 1.39 1.24 1.23   1.03 1.10 1.18 1.15 1.24 1.18 1.16
//       N 16, C 64     dX and dW  1.10 1.16 1.45 1.54 1.97 1.37 1.79   1.00 1.14 1.56 1.50 1.48 1.28 1.22   1.02 1.12 1.50 1.46 1.44 1.30 1.20
//     So a chain under a question of its own was most of it: dX alone from 15 taps went from 1.45 to 1.85 times a
//     whole pass to 1.09 to 1.23. A launch of fewer blocks than the device has SMs waits for its slowest lanes, the
//     ones at a row's ends, whose passes are checked, and those rows are the ones that moved (zip 2086 -> 2089, the
//     rule's passes, backward with dX and dW at 31, 47 and 63 taps, us in L2):
//       8 x 64 x 128      BF16 12.5 18.4 34.2 -> 9.3 14.8 24.9     FP32 12.2 18.6 33.0 -> 8.2 11.0 21.9
//       16 x 64 x 2048    BF16 17.8 24.7 43.7 -> 15.7 23.4 40.2    FP32 19.1 24.9 42.5 -> 16.3 21.4 38.0
//       1 x 512 x 2048    BF16 11.9 18.4 34.0 -> 11.2 16.6 29.5    FP32 13.2 19.5 34.4 -> 12.2 16.7 28.2
//     and N 4 and N 16 at C 512 are within 3 % at those tap counts. The sums of dW without a question against under
//     one a step (zip 2089, the rule's passes, those three shapes, with dX and dW and with dW alone, both dtypes, 15
//     to 63 taps): faster by more than 2 % on 31 of 48, level on 14, slower on 3 (8 x 64 x 128 in FP32 at 47 taps
//     with dX 11.0 -> 12.6; dW alone at 63 taps 6 to 11 % faster on all six).
//     A packet is assigned under its question and decoded after it, and a slot's packet of dX is made before its
//     store's question. Every pass checked over the rule's, dX alone, by what a strand's packet is (zip 2097; N 4,
//     C 512 and N 16, C 64, W 2048; in L2 / cold):
//       a float4 (8 channels of BF16, 4 of FP32)   1.01 to 1.10 / 0.98 to 1.02
//       one value (1 channel, 15 to 63 taps)       1.01 to 1.24 / 1.01 to 1.18
//       an integer of 4 channels of BF16           1.44, 1.56 / 1.37, 1.38
//       an integer of 2 channels of BF16           2.10, 2.13 / 2.13, 2.24
//       an integer of 2 channels of FP32           1.47, 1.48 / 1.24, 1.43
//     and with dW too 1.11 to 1.54 on the integer packets. Whether the sums of dX waited as packets (zip 2089: 1.56
//     and 1.85 at 3 and 7 taps in BF16) or as floats (zip 2097: 1.56 and 2.10) made no difference to it. On the
//     rule's passes those rows were within 10 % either way of zip 2086's.
//     That ratio is of a kernel the rule does not make. Its listings (cuobjdump, zip 2098; 3, 7 and 15 taps, both
//     dtypes): no local memory in any; the loads of dY of a pass are issued one at a time, each into the same
//     register under the same predicate with a step's arithmetic between (7 taps in BF16: seven, 8 to 35
//     instructions apart), so a pass waits for memory once a step. The rule's kernel of the same row issues its
//     checked pass's loads of dY together, into registers of their own under P0 to P6, as its whole pass issues all
//     of a pass's loads: there a checked pass is 495 instructions for a whole pass's 345 and a dZ-only pass's 170,
//     its loads in three groups for one. So what a checked pass costs in the rule's kernel is nearer 1.4 than 2, and
//     every_pass_checked is for tests (the same bits), not for measuring.
//     Zip 2098 had each load's decoding and each store's packet under the question, a packet one value from its load
//     to its last read. Every pass checked stayed where it was on the integer packets (1.46 and 2.07 at 3 and 7 taps
//     in BF16, 1.49 at 7 in FP32) and rose on one channel a strand in BF16 (N 4 at 31 to 63 taps 1.11 to 1.13 ->
//     1.29 to 1.32); on the rule's passes BF16 at 47 and 63 taps with dW alone was 5 to 13 % slower cold on nine of
//     the ten rows of the five C 512 shapes (N 16 at 63 taps 71.2 / 62.8 -> 78.0 / 68.0 us cold / in L2, 248 -> 253
//     registers) and with dX alone at N 1 and N 2 from 31 taps 5 to 15 % slower; FP32 at those tap counts within
//     1 % cold, the NCW rows of the same runs within 2 %. It was taken out in zip 2100.
//     Zip 2089 -> 2097 on the rule's passes (the sums of dW not asked; cold / in L2, us): dW alone at 63 taps
//     N 16, C 512 73.9 / 64.3 -> 71.2 / 62.8 (BF16) and 109.4 / 105.8 -> 100.7 / 97.1 (FP32), 8 x 64 x 128 9.6 -> 8.5
//     and 9.0 -> 8.0; with dX too at 63 taps N 16 167.8 / 164.2 -> 161.0 / 158.8 and 187.1 / 179.2 -> 183.8 / 176.5.
//     8 x 64 x 128 in FP32 at 47 taps with dX is slower, 11.0 -> 12.6, as the measure above had it.
//     An earlier form without questions (zip 2081, by select) made every load, from position 0 of the row for a slot
//     outside it, and chose after, and chose every term of the sums. The strand took more registers (31 taps: 243 for
//     208) and was slower wherever unchecked passes are most of the work; it was 21 to 28 % faster on 8 x 64 x 128.
//   - With a derivative, Z is summed again from x: R multiply-adds a channel a step, for a lane's own steps and for
//     the steps before them. What that costs, against the same kernel with a bias and no activation (zip 2097,
//     thor_conv1d_kernel_compare --epilogue=bias; us at 15, 31, 47 and 63 taps, with the activation -> without):
//       N 16, C 512, BF16, cold   dX and dW  68.0 81.0 103.0 161.0 -> 67.7 70.2 83.7 144.6
//                                 dW alone   45.5 52.3 61.8 71.2 -> 44.4 48.1 49.8 54.3
//       N 16, C 512, FP32, cold   dX and dW  136.7 142.7 148.9 183.8 -> 136.2 141.5 147.6 166.5
//       N 4, C 512, BF16, in L2   dX and dW  12.9 20.0 28.0 49.2 -> 11.0 15.4 20.8 44.3
//       8 x 64 x 128, BF16        dX and dW  4.8 9.1 14.8 24.4 -> 4.2 6.3 8.7 13.9
//                        the NCW kernel      4.0 5.0 6.8 7.9 -> 3.9 4.9 6.2 7.5
//     With dW, cold, at C 512 (N 1, 4 and 16, both dtypes) it is -3 to 17 % at 1 to 15 taps and 1 to 42 % from 31;
//     in L2 at N 4, 4 to 49 % from 31 taps; and most where a launch is lanes of few steps (8 x 64 x 128 at 63 taps:
//     lanes of 13 steps with up to 62 before them, each with its sum of Z). The NCW kernel passes dZ between a
//     block's threads and sums each Z once.
//     The derivative taken from y in place of that would read one more tensor wherever dW is taken (x is read for
//     dW). What one tensor's read is, from dX alone at 1 tap with the activation (x and dY read) and without (dY):
//     19.9 / 5.5 us cold / warm at N 16 in BF16, 40.2 / 45.3 in FP32, 4.8 / 1.0 and 10.3 / 1.2 at N 4. Added to the
//     times without the activation, that is 6 to 47 % slower than summing Z on every cold row with dW at N 4 and
//     N 16 up to 31 taps, 5 % faster to 13 % slower at 47 and 63 taps in BF16 and 12 to 35 % slower in FP32; in L2
//     from 31 taps it is 2 to 42 % faster. With dX alone y replaces x: within 8 % at 1 to 7 taps (but 19 and 29 %
//     faster at 3 and 7 on the N 16 BF16 set, which is the L2's size), and from 15 taps 7 % slower to 50 % faster.
//     An estimate from those rows: no kernel that reads y was run.
//     So the rank-1 backward sums Z again (2026-12-13): with dW, which is the layer's launch, reading y is slower
//     wherever the tensors are not in L2, and in L2 from 31 taps what is lost is 2 to 42 %. The rows a derivative
//     from y would win, dX alone and long filters in L2, are recorded as gaps. This says nothing of rank 2 and 3:
//     there a row of dZ is asked for by every strand whose filter rows reach it, kH (times kD) of them.
//   - x is read only where Z or dW needs it; every load is of a position of the strand's own row, or is not made.
//   - A pass whose steps all have outputs and are the lane's, and whose slots are all positions of the row, runs
//     without asking: the same statements in the same order as the checked pass, so the same bits. That is every pass
//     of a lane's own steps but those at a row's ends, and a lane's last where its length is not whole passes; the
//     others, and the early passes at a row's ends, are checked. (The checked pass alone, through zip 2067, was 499
//     instructions for 16 channel-steps at 3 taps in FP32, 240 of them the arithmetic; the forward's pass is 137.)
//     Measured on an RTX 5090 (zip 2067 -> 2068; N 16, C 512, W 2048, BF16 us). With the tensors in L2: 1 tap
//     27.9 -> 25.1, 3 taps 37.7 -> 30.0, 7 taps 49.4 -> 47.0, 15 taps 66.4 -> 56.0, 31 taps 123.0 -> 86.9. Cold, the
//     filters the bytes bound did not move (3 taps 72.3 -> 72.2, 7 taps 71.5 -> 70.8, 15 taps 76.3 -> 73.7) and the
//     long ones did: 31 taps 127.7 -> 97.3, 63 taps 931.3 -> 550.1 (FP32: 149.5 -> 148.6 and 955.7 -> 656.7). The
//     second copy of the pass cost registers but no blocks an SM (BF16: 3 taps 120 -> 126, 15 taps 126 -> 127,
//     31 taps 232 -> 243, C 2048 at 3 taps 72 -> 72).
//
// dW and dBias. A strand's channels are its own, so its sums over its lane are complete. They are stored a set per
// lanes_per_sum lanes (channelsLastBackwardLanes): where a block of 256 threads holds several whole lanes, the strands
// of the block's first lane add the block's sums of their channels through shared memory, kChannelsLastBlockSumChunk
// of them at a time, lanes ascending; otherwise each lane stores its own. A launch of one set stores dW and dBias
// itself; otherwise the sets go to `scratch` and the finish kernel adds them, sets ascending. dW and dBias are
// overwritten.
// A set in scratch is its R + 1 sums (the taps, then the bias), each the C channels: scratch[(set * (R + 1) + sum) * C
// + channel]. A strand's stores of one sum are then beside its warp's neighbours' (a warp of one-channel strands
// writes 128 bytes in one place), and the finish reads a set's sums the same way: a block is 32 channels of one sum,
// a channel's sets in 8 runs, a warp a run; the run sums are added in order.
// Why: a launch's sets are sets * C * (R + 1) floats whatever the batch, and by channel then sum (through zip 2078) a
// warp's store of a sum went to 32 places R + 1 floats apart and the finish read one float from each of 32 sets: an
// L2 transaction a float, twice. Measured on an RTX 5090 in one run (zip 2079; C 512, W 2048, BF16 / FP32, us), by
// channel then sum -> by sum then channel:
//   taps                        15              31              47               63
//   backward, N 16, cold    74.7 / 137.8 -> 70.6 / 137.4   95.4 / 150.1 -> 84.5 / 144.4   134.5 / 169.0 -> 115.2 / 155.4   238.6 / 251.8 -> 187.6 / 201.2
//   backward, N 4, in L2    23.8 /  21.0 -> 15.3 /  16.3   37.6 /  39.8 -> 25.6 /  26.9    57.7 /  59.4 ->  38.4 /  40.1   106.8 / 107.6 ->  80.7 /  81.3
//   dW alone, N 4, in L2    21.2 /  17.7 -> 10.8 /  11.6   28.4 /  28.9 -> 15.0 /  16.1    40.4 /  41.8 ->  20.9 /  21.9    51.5 /  52.3 ->  25.1 /  25.7
// The finish alone went from 5.1 ... 10.7 us to about 3 there; most of the gain is the main kernel's stores. To 7
// taps by sum was level to 8 % slower, its finish (then a thread a channel sum, all its sets in turn) 2.5 to 3.4 us
// for 1.6 to 2.4. In runs (zip 2080) the finish alone is 1.4 to 1.6 us to 7 taps, 2.1 at 15, 2.4 at 31, 2.8 at 47
// and 3.5 at 63; a second launch with nothing to do is about 1.3.
// dX is the same for every lane length and pass; dW and dBias are the same for the same lanes.
struct ChannelsLastBackwardSpec {
    // Geometry, dtypes (dY has the output's, dX the input's), epilogue, and max_packet_elements (see
    // preferredMaxPacketElements). forward.values_per_step is the forward's and is not read.
    ChannelsLastForwardSpec forward;
    bool input_gradient = true;   // write dX
    bool filter_gradient = true;  // reduce dW, and dBias when the epilogue has a bias operand
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;
    uint32_t values_per_pass = 0;  // V: 1, 2, 4, 8 or 16; 0: preferredValuesPerPass
    // Where the strand keeps its sums of dW. Not set: preferredSumTapsPerGroup. 0: in registers, and a pass adds a
    // step's terms to all of them, then the next step's. 1, 2, 4, 8 or 16: in the strand's own memory, and a pass takes
    // that many taps' sums at a time: loads them, adds their terms of all its steps, stores them. Either way a sum
    // takes the same terms in the same order: the same bits.
    std::optional<uint32_t> sum_taps_per_group;
    // For tests: every pass takes the checked form, also where a pass is whole (the same bits). Not for measuring:
    // the compiler issues that kernel's loads otherwise than the checked pass's of the rule's kernel (see above).
    bool every_pass_checked = false;
};

// The steps every phase is walked for (see ChannelsLastBackwardSpec).
struct ChannelsLastBackwardSteps {
    long long first_step = 0;  // <= 0
    uint64_t steps = 0;
};

// How a lane's threads are laid out.
struct ChannelsLastBackwardLanes {
    uint64_t strands = 0;        // C / P: the threads of a lane that have channels
    uint64_t lane_slots = 0;     // threads per lane: strands, or the next power of two where a block adds its lanes' sums
    uint32_t lanes_per_sum = 1;  // lanes whose sums are stored as one set: a block's (256 / lane_slots), or 1
};

// What a strand may hold for a pass of the backward, in floats: its filter (where it takes dX or sums Z), its window of
// x (where it takes dW or sums Z) and of dZ, and its sums (where it takes dW).
// preferredValuesPerPass halves the pass until it is within this. 255 registers is the device's limit, and a strand
// that holds more keeps the rest on the stack (zip 2066: 155 floats at 16 steps a pass took 232 registers at 31 taps;
// 253 floats at a step a pass took all 255 at 63 taps, with 68 loads from the stack a step). The longer pass still
// wins there: a pass is one round trip to memory and one shift of the windows, whatever its length. Measured on an
// RTX 5090 (zip 2072; N 16, C 512, W 2048 at stride 1, dX and dW; us, BF16 / FP32; floats held at 16 steps a pass):
//
//   steps a pass     1               2               4               8               16             held
//   31 taps                          156.8 / 182.8   130.6 / 166.2   106.1 / 150.1   96.8 / 148.0   155
//   39 taps                                                          118.4 / 154.8   109.4 / 155.8  187
//   47 taps          291.3 / 303.4   191.7 / 210.9   144.5 / 173.9   136.4 / 167.6   136.4 / 171.9  219
//   55 taps                                                          163.1 / 201.7   189.3 / 212.0  251
//   63 taps          568.6 / 679.9   584.7 / 555.0   423.9 / 412.3   355.3 / 315.9   283.9 / 300.3  283
//   63, dilation 2   738.3 / 740.7   579.8 / 521.6   416.0 / 383.0   369.9 / 325.4   279.0 / 309.0  283
//
// (39 and 55 taps are zip 2074's. 63 taps at N 8, C 768: 444.2 / 366.6 at 1 and 224.0 / 237.0 at 16.) A pass of 32
// steps was slower than 16 on every row (zip 2074: 162.4 / 196.1 at 47 taps, 215.7 / 255.2 at 55, 322.3 / 357.4 at
// 63) and the emitter no longer takes it. 55 taps is faster at 8 steps than at 16 and 63 taps the other way: once a
// strand holds more than the registers the time is the compiler's choice of what goes to the stack, not a trend in
// the pass (a multiply-add costs 56 to 58 ps of the device at 39 and 47 taps, 68 at 55 and 87 at 63, at 16 steps).
// Which statements come first does not choose it: with the sums of dW still in registers, adding to them 1, 4 or 16
// taps at a time over the pass's steps, in place of a step at a time, moved no row from 3 to 63 taps by more than
// 2.4 % (zip 2075).
inline constexpr uint32_t kChannelsLastBackwardHeldBudget = 288;

// Where a strand's sums of dW are kept in its own memory (ChannelsLastBackwardSpec::sum_taps_per_group): where it holds
// more than kChannelsLastBackwardSumsHeldLimit floats (the same count, at its pass; kChannelsLastBackwardSumsHeldLimitAt16
// at 16 steps a pass, kChannelsLastBackwardSumsHeldLimitAt16WithoutDx there without dX) and the sums are at least one in kChannelsLastBackwardSumsShare of them; and the taps of a group
// there. Measured on the RTX 5090 in one run, backward
// in microseconds, BF16 / FP32, N 16, C 512, W 2048, same padding, 16 steps a pass (zip 2077):
//   taps            held  sums   registers       memory by 8     memory by 16
//   31               155    32    95.9 / 148.9   103.5 / 160.9   105.8 / 155.6
//   39               187    40   108.7 / 153.7   123.0 / 167.5   120.2 / 162.2
//   47, stride 2     211    48    89.7 / 141.0    97.2 / 147.8    97.8 / 146.0
//   47               219    48   135.5 / 171.2   145.6 / 178.4   141.1 / 175.2
//   51               235    52   163.8 / 191.7   153.0 / 188.5   150.2 / 186.4
//   33, stride 8     240    34    65.9 / 121.3    66.0 / 120.7    65.4 / 118.6
//   55               251    56   189.4 / 212.2   166.3 / 193.0   167.1 / 195.0
//   59               267    60   229.4 / 250.1   189.6 / 222.4   185.1 / 202.9
//   63, stride 2     267    64   148.5 / 185.1   133.8 / 176.2   132.7 / 174.1
//   63               283    64   275.7 / 297.0   219.4 / 229.4   218.5 / 234.5
//   63, dilation 2   283    64   280.8 / 309.9   237.6 / 239.4   243.7 / 241.4
//   63, N 8, C 768   283    64   219.9 / 231.2   174.1 / 192.3   179.0 / 189.9
// In memory the sums cost 2 to 13 % where a strand's registers held them without trouble (to 219 floats) and save 2 to
// 23 % from 235 (but at stride 8), so the limit is between: 220 to 234 floats (49 and 50 taps at stride 1) are not
// measured. By 16 and by 8 are within 3 % of each other on the rows the rule takes, but for 59 taps in FP32, where by
// 8 is 9 % behind in both runs that had it: by 16. The share is one row's: 33 taps at stride 8 holds 240 floats, 153 of them its window
// of x and 34 its sums, and with the sums in memory it is no faster cold and 9 to 10 % slower in L2 in BF16 (47.6 to
// 52.1 and 52.6), so it keeps them in registers; every other measured row past the limit has sums of 22 to 24 % of
// what it holds. The array is the compiler's to keep in memory: with it a strand of 31 taps takes 203 registers in
// place of 243, and one of 55 taps or more still takes all 255.
// The filter in memory as well (a pass summing Z and dX a tap at a time, the tap read there) was measured (zip 2076)
// and is not kept: alone it saves 1 to 22 % from 251 floats and is behind the sums by 8 on 8 of those 10 rows; with
// the sums in memory too it is slower than the sums alone on every one, and the strand still takes all 255 registers.
// The limit is by the pass (zip 2083, one run; backward with dX and dW, N 16 cold / N 4 in L2, BF16 then FP32; the
// sums in registers but where marked):
//   taps   held at 16   16 steps                      held at 8   8 steps
//   47        219       106.0 / 29.5   150.9 / 31.8      203      108.4 / 29.3   150.8 / 30.8   (zip 2081)
//   49        227       127.9 / 31.6   160.1 / 31.6      211      105.9 / 28.7   149.7 / 31.3
//   50        231 m     126.2 / 39.8   170.9 / 44.8      215      111.6 / 30.8   152.4 / 34.1
//   51        235 m     127.5 / 39.8   173.3 / 46.0      219      117.1 / 32.9   150.9 / 33.8
//   52        239 m     130.2 / 40.7   172.3 / 46.9      223      113.9 / 32.1   152.3 / 34.7
//   53        243 m     132.8 / 41.7   173.0 / 47.9      227      149.2 / 35.8   166.1 / 37.4
//   54        247 m     135.8 / 42.6   174.6 / 48.6      231      120.1 / 35.7   157.3 / 37.2
//   55        251 m     136.1 / 43.1   172.0 / 48.5      235      123.8 / 37.6   164.0 / 39.2   (16 steps: zip 2081)
//   57        259 m                                      243      135.2 / 40.2   175.8 / 42.4
//   59        267 m     148.7 / 45.4   176.1 / 49.6      251      146.6 / 50.0   176.9 / 57.6   (16 steps: zip 2081)
//   63        283 m     169.5 / 49.6   189.3 / 52.4      267      317.1 / 95.0   289.3 / 87.8   (16 steps: zip 2081)
// (m: the sums in memory by 16.) At 16 steps the registers hold the sums to 219 floats and not at 227 (49 taps: 1 to
// 21 % behind 8 steps; so the limit there is under 227). At 8 steps they hold them to 243 floats (57 taps):
// 16 steps with the sums in memory take 4 to 36 % longer on every row from 50 to 55 taps but 53 taps at N 16 in BF16,
// which is 12 % behind and unlike its neighbors on both sides; at 251 they are level cold and 10 to 16 % behind in L2,
// and at 267 1.5 to 1.9 times the time. 8 steps with the sums in memory is the slowest form there is (54 taps: 243.3 / 65.9). 247 floats at 8
// steps (58 taps) is not measured and takes 16. Without dX the sums stay in registers at 16 steps at every tap count,
// and 8 steps against 16 there is within 8 % either way (49 to 54 taps): it keeps 16.
// 48 taps (223 floats at 16 steps, 207 at 8) and the rows next to the limits again (zip 2086, one run; the rule's
// form first, then the other; as above):
//   taps   the rule's                                   the other
//   48     16 steps        118.4 / 30.5   153.7 / 32.2   8 steps          108.9 / 29.3   151.4 / 30.9
//   55     8 steps         124.0 / 37.5   163.5 / 38.8   16 steps m       137.0 / 42.8   173.6 / 47.9
//   56     8 steps         130.4 / 38.3   170.4 / 39.5   16 steps m       136.6 / 44.1   173.4 / 48.8
//   57     8 steps         135.2 / 39.8   174.6 / 42.0   16 steps m       145.1 / 44.1   175.2 / 49.3
//   58     16 steps m      144.7 / 45.3   168.1 / 50.2
// 8 steps is ahead at 48 taps on all four (1.5 to 8 %), so the limit at 16 steps is under 223; 47 taps (219) is level
// (above). At 55 to 57 taps 16 steps with the sums in memory take 0.3 to 24 % longer than the rule's 8 on all twelve.
// The limit is by the floats held, so a few filters at a stride move with 48 taps (223 to 225 floats at 16 steps: 51
// taps at stride 2, 49 at stride 3, 45 at stride 4); they are not measured. Without dX the limit at 16 steps is as
// it was: 64 taps hold 224 floats there and keep their sums in registers. At the rule's 8 steps since (zip 2089) 48
// taps are 107.7 / 28.8 and 150.4 / 31.3.
inline constexpr uint32_t kChannelsLastBackwardSumsHeldLimit = 243;               // at 8 steps a pass or fewer
inline constexpr uint32_t kChannelsLastBackwardSumsHeldLimitAt16 = 222;           // at 16 steps a pass, with dX
inline constexpr uint32_t kChannelsLastBackwardSumsHeldLimitAt16WithoutDx = 226;  // at 16 steps a pass, without dX
inline constexpr uint32_t kChannelsLastBackwardSumsShare = 5;
inline constexpr uint32_t kChannelsLastBackwardSumTapsPerGroup = 16;
// The sums of a thread that go through shared memory at a time where a block adds its lanes': 4 KiB a sum.
inline constexpr uint32_t kChannelsLastBlockSumChunk = 16;

struct ChannelsLastBackwardSource {
    std::string source;  // the main kernel
    std::string kernel_name;
    std::string finish_source;  // empty without filter_gradient
    std::string finish_kernel_name;
    uint32_t packet_elements = 0;  // P
    uint64_t strands = 0;          // as ChannelsLastBackwardLanes
    uint64_t lane_slots = 0;
    uint32_t lanes_per_sum = 1;
    uint64_t phases = 0;  // dilation
    ChannelsLastBackwardSteps steps;
    uint32_t values_per_pass = 0;         // V
    uint32_t warm_up_steps = 0;           // steps before a lane's own that it takes dZ of (0 without input_gradient)
    uint32_t lead_steps = 0;              // steps a lane of whole passes starts before its own: warm_up_steps in whole passes
    uint64_t scratch_values_per_sum = 0;  // C * (R + 1) floats of scratch per set, 0 without filter_gradient
    uint64_t finish_threads = 0;          // the threads the finish kernel is launched with, in blocks of 256
    bool bias_gradient = false;
    uint32_t input_packet_bytes = 0;    // x and dX
    uint32_t output_packet_bytes = 0;   // dY
    uint32_t launch_blocks_per_sm = 0;  // channelsLastBackwardBlocksPerSm(input_packet_bytes)
};

// The blocks an SM a backward launch means to fill, where the device holds more of them: its preferred lane
// (channelsLastLaneSteps) is the even split of the steps over that many. 2 where a packet of x is 2 bytes (BF16 or FP16
// a channel at a time), 1 where it is wider.
//
// A lane costs what its own steps do not: the steps it starts early, read for their dZ only, and its set of sums in
// scratch, written here and read by the finish. Fewer, longer lanes read and write less. But a thread moves its
// packets only a pass at a time, a pass waits on its loads, and under some number of threads the bytes wait on the
// threads; that number is the kernel's and does not grow with the tensor.
//
// Measured on an RTX 5090, 170 SMs (zip 2069: THOR_DIRECT_CONV1D_DENSE_BACKWARD_GRID at 1, 0.5, 0.25 and 0.125 of the
// blocks the device holds; N 16, W 2048, C 512 unless said; blocks launched and us, cold):
//
//   2 B   BF16  7 taps           672  71.4    320  70.5    160  84.2     64 156.4
//         BF16  7 taps, C 1024   640 139.3    320 136.6    128 181.8     64 304.4
//         BF16 15 taps                        320  74.6    160  79.6     64 134.1
//   4 B   FP32  7 taps           672 141.8    320 137.7    160 136.1     64 179.4
//         FP32 15 taps                        320 141.2    160 140.4     64 153.5
//         BF16  4 taps, C 1024                320 137.7    160 137.9     64 149.7
//         BF16  3 taps, C 2048   448 269.1                 192 269.8     64 354.3
//   8 B   BF16  3 taps                        328  72.4    168  70.2     80  68.7     40  92.1
//         FP32  4 taps, C 1024                320 270.1    160 270.1     64 267.0     32 354.0
//   16 B  FP32  3 taps                        328 139.1    168 135.9     80 137.0     40 134.4
//
// With the tensors in L2 (BF16): 3 taps 31.2, 32.2 and 45.5 at 328, 168 and 80 blocks; 7 taps 45.4, 47.2 and 66.0 at
// 672, 320 and 160. Small launches, all the device's blocks against half of them (BF16 / FP32): N 1 11.2 / 13.4 ->
// 10.3 / 11.9; C 64 12.2 / 18.1 -> 11.6 / 16.8; N 128 of W 128 35.7 / 71.8 -> 35.5 / 68.3; 3 taps at stride 2
// 59.8 / 116.5 -> 56.4 / 114.9.
//
// So about one block an SM is enough from 4-byte packets up, and 2-byte packets take two; fewer than that waits on the
// threads (and takes half again as long with the tensors in L2), more gains nothing or loses a few percent. 8- and
// 16-byte packets were as fast or faster cold on half a block an SM, but not in L2. Kernels that hold fewer blocks an
// SM than this (23 taps and up) fill what they hold.
[[nodiscard]] uint32_t channelsLastBackwardBlocksPerSm(uint32_t input_packet_bytes);

// The preferred lane (channelsLastLaneSteps) of a launch that means to fill meant_lanes lanes, over `runs` runs of
// run_steps steps each (a run is one phase of one row). A lane does not cross runs, so every run has the same whole
// number of them: the meant lanes' share of a run rounded down, and at least one. Rounded up, the launch is a few
// blocks more than it means to fill, and those few share an SM with another block while the rest have one to
// themselves. Rounded down it can leave SMs without a block, so where that would fill under three quarters of the
// meant lanes (a share of 1.34 to 2 lanes, or 2.67 to 3) a run has one lane more.
//
// Measured on an RTX 5090, 170 SMs (zip 2070: the rule's first rounding, which split every step evenly over the meant
// lanes and so rounded a run's lanes up, against every block the device holds; both runs made the same day, and the
// rows whose launch the rule does not change repeated within 1 % cold and 4.4 % with the tensors in L2, but for one
// at 6.6 %). C 512, 3 taps unless said, where a block is two lanes and the device holds two blocks an SM; the blocks
// the rule launched, then its time over every block's, BF16 / FP32, cold and then in L2:
//
//   176 blocks (22 lanes a run for 21.25)
//     N 16 of W 2048                                  1.01 / 1.04           1.11 / 1.09
//     4 taps; valid padding; dilation 2; 1 tap FP32   1.00 to 1.02 / 1.02 to 1.04      1.07 to 1.14 / 1.01 to 1.12
//   168 and 164 blocks (the meant lanes or a few under)
//     N 2 of W 16384                                  0.98 / 0.97           0.99 / 1.01
//     stride 2                                        0.98 / 0.99           0.87 / 1.03
//     C 256: N 32 of W 1024; N 16 of W 2048           1.03 / 0.97; 1.04 / 0.98         0.92 / 1.02; 0.91 / 0.92
//   192 blocks (3 lanes a run for 2.66)
//     dilation 8                                      1.00 / 1.02           1.00 / 1.07
//     N 128 of W 128                                  1.00 / 1.00           0.96 / 1.04
//   fewer blocks than SMs
//     C 64 (147 blocks)                               0.94 / 0.93           0.89 / 0.88
//     N 1 (103)                                       0.94 / 0.88           0.88 / 0.83
//     N 1, C 1024, 4 taps (166)                       0.84 / 0.86           0.75 / 0.64
//
// The launches a run's lanes round down to were measured in zip 2069 as shares of the device's blocks, against every
// block that day (BF16 / FP32, cold; in L2): N 16 of W 2048 at 168 blocks 0.97 / 0.98; 1.03 / 0.99. N 128 of W 128 at
// 128 blocks (2 lanes a run) 0.99 / 0.95; 0.85 / 0.89. Dilation 8 at 128 blocks 0.98 / 0.97; 1.11 / 0.99. Not measured
// at 128 blocks, which this gives them: C 2048 and C 4096 (192 blocks: 0.98 to 1.00 cold; 64 blocks: 1.32 in BF16,
// 0.98 in FP32).
//
// This rounding against every block (zip 2072, the launches as the stages logged them): N 16 of W 2048 at 168 blocks
// 0.97 / 0.97 cold and 1.05 / 0.98 in L2; C 2048 and C 4096 at 128 blocks 0.98 to 0.99 cold; N 128 of W 128 at 128
// blocks 0.98 / 0.95 and 0.85 / 0.94; dilation 8 at 128 blocks 0.99 / 0.97 and 1.16 / 0.98; N 1 0.93 / 0.85 and
// 0.88 / 0.78. Cold, no row whose launch changed was more than 2.3 % slower than on every block (C 256 in BF16), and
// most were 1 to 5 % faster. In L2 the 3- and 4-tap BF16 rows of C 512 with 32768 steps, whose tensors are the size
// of L2, were 4 to 8 % slower and dilation 8 16 %; the rows that fit L2 (C 256 and stride 2 in BF16, C 64, N 128,
// N 1) were 6 to 35 % faster.
[[nodiscard]] uint64_t channelsLastPreferredLane(uint64_t run_steps, uint64_t runs, uint64_t meant_lanes);

// Throws std::invalid_argument for a spec the generator does not support.
void validate(const ChannelsLastBackwardSpec& spec);

// Whether the backward has this geometry: gcd(stride, dilation) == 1.
[[nodiscard]] bool channelsLastBackwardCovers(const ChannelsLastForwardSpec& forward);

// A dense backward as the kernels that run it, in their order: one, or, where it is split, one for each
// gradient asked for (dX's, then dW's with dBias), which read dZ. Where the epilogue has a derivative a kernel before
// them makes dZ = dY * derivative(Z), in FP32: the forward with dY as a value operand. Else dZ is dY itself.
// One kernel holds the filter, two windows and the sums: 4 R floats, past what a thread has from 58 taps on (its sums are
// then in its memory, and at 63 taps a multiply-add costs it 87 ps for 57 at 47). Each of these holds half of that, like
// the forward.
// dX at stride 1 is the forward itself, on dZ with the filter reversed: at 75 taps in BF16 that took 49.0 us where the
// backward's dX alone took 61.2 (zip 2573; 32 x 512 x 800, cold), and 76.4 for 82.5 in FP32.
struct ChannelsLastBackwardPlan {
    std::optional<ChannelsLastForwardSpec> preactivation_gradient;
    std::optional<ChannelsLastForwardSpec> input_gradient;  // dX as a forward; else it is one of the gradients
    std::vector<ChannelsLastBackwardSpec> gradients;  // none has a derivative where preactivation_gradient is set
};
// Whether the backward is split: past kMaxKernelWidth taps always; and in the 16-bit types without a derivative past
// kOneBackwardKernelMaxTaps taps at stride 1, where dX is a forward's, and at other strides from where one kernel's sums are
// in its memory (preferredSumTapsPerGroup). Measured at stride 1 on an RTX 5090 (32 x 512 x 800; one kernel -> split; us, cold /
// the same tensors every run). With dX by the forward (zip 2576), a bias:
//   taps      BF16                              FP32
//   31        61.3 / 40.0 -> 58.7 / 39.8        107.9 / 96.4 -> 134.8 / 109.4
//   47        72.6 / 55.1 -> 74.9 / 56.5        114.6 / 102.4 -> 138.8 / 117.0
//   51        85.8 / 63.8 -> 74.0 / 56.7        114.0 / 105.5 -> 140.1 / 119.4
//   55        101.4 / 74.3 -> 85.1 / 65.0       134.4 / 126.7 -> 138.6 / 122.6
//   63        109.2 / 109.8 -> 94.0 / 75.5      129.9 / 124.2 -> 141.1 / 126.9
//   75        1462 / 1451 -> 99.2 / 83.5        1498 / 1504 -> 145.7 / 139.7
// and before that, with dX by the backward's kernel (zip 2571):
//             BF16, a bias                      FP32, a bias                      bias and ReLU
//   51 taps   86.0 / 64.7 -> 88.3 / 65.2        114.7 / 106.8 -> 144.6 / 133.7
//   55        101.4 / 70.1 -> 92.6 / 68.8       134.8 / 127.8 -> 145.7 / 136.5
//   59        104.3 / 107.4 -> 102.7 / 78.8     122.5 / 116.4 -> 148.6 / 145.5
//   63        110.2 / 108.5 -> 110.8 / 82.8     130.0 / 123.1 -> 152.0 / 148.5    BF16 147.8 / 134.1 -> 166.8 / 159.5
//                                                                                FP32 158.8 / 156.2 -> 237.1 / 232.8
//   75        1482 / 1453 -> 111.7 / 92.7       1490 / 1483 -> 149.1 / 144.7      BF16 1561 / 1554 -> 180.1 / 178.3
//   95        2419 / 2411 -> 129.4 / 114.7      2374 / 2372 -> 156.8 / 152.6      BF16 3618 / 3671 -> 200.9 / 199.4
// Two kernels read dY twice, which FP32 feels and a tensor in L2 does not.
inline constexpr uint32_t kOneBackwardKernelMaxTaps = 48;
[[nodiscard]] bool channelsLastBackwardSplits(const ChannelsLastBackwardSpec& spec);
// split: true or false in place of that rule.
[[nodiscard]] ChannelsLastBackwardPlan planChannelsLastBackward(const ChannelsLastBackwardSpec& spec, std::optional<bool> split = std::nullopt);

// The backward at stride 1 with the width kept, where the ragged kernels can run it too. Measured on an RTX 5090
// (N 16, C 512, W 2048, 3 taps unless said; this backward's time over the ragged kernels', BF16 / FP32):
//
//   zip 2067 (before this kernel's whole passes ran unchecked)
//     1, 3, 4, 7 taps   0.96 to 1.03 / 0.98 to 1.02     C 64, C 256        0.93 to 0.98 / 0.90 to 1.00
//     C 1024 at 4 and 7 taps, C 2048, C 4096, N 128 of W 128, N 2 of W 16384   0.98 to 1.01 / 0.98 to 1.00
//     N 1               0.99 / 0.92; C 1024 at N 1 1.03 / 0.99             C 3 (N 64, W 1024) 0.60 / 0.70
//   zip 2068
//     15 taps           0.80 / 1.00                     23 taps            0.86 / 0.96
//     31 taps           0.84 / 0.96; N 32 of W 1024 0.89 / 0.94
//     47 taps           0.52 / 0.48
//     63 taps           0.86 / 0.89; C 768, N 8 1.10 / 0.73
//     at dilation 2:    7 taps 0.67 / 0.65, 15 taps 0.30 / 0.30, 31 taps 0.14 / 0.15
//
// This kernel's time does not change with the dilation (zip 2067: 3 taps 72.3, 71.7, 71.6 us at dilation 1, 2, 8 in
// BF16; zip 2068: 31 taps 97.3 and 101.9 at 1 and 2), and the ragged kernels load every tap of every value under one.
//
// So this kernel takes the shape at every width it has (denseBackwardTakesTheDenseKernel): the one row it lost is
// 63 taps at C 768 in BF16. Above 31 taps under a dilation the two are not measured against each other. Neither is
// near the bytes' time above 31 taps (this one 0.11 to 0.43 of it at 47 and 63).

// The widest filter of a dense depthwise convolution the direct kernels take at a stride above 1 or with a padding
// that changes the width: the dense channels-last kernels' widest, since only they run those. A wider
// one is cuDNN's. It was 32 taps while the backward took a step a pass past 43 taps. Measured on an RTX 5090 at stride
// 2 (zip 2074; N 16, C 512, W 2048, same padding; us, BF16 / FP32):
//
//                 forward: dense    cuDNN            backward: dense    cuDNN
//   47 taps       43.0 / 72.9      421.7 / 464.1    90.5 / 140.2       1,329 / 1,785
//   63 taps       45.3 / 70.0      534.7 / 570.5    149.7 / 187.4      1,735 / 2,388
inline constexpr uint32_t kChannelsLastUnkeptMaxTaps = kMaxChannelsLastKernelWidth;

// Whether the direct kernels take a dense depthwise convolution (channels last) of kernel_width taps:
//   - at stride 1 with the width kept (causal or same padding): up to kMaxWideKernelWidth taps, on the dense kernels
//     or on the ragged ones (N uniform rows);
//   - at another stride or padding: up to kChannelsLastUnkeptMaxTaps taps, where the stride and the dilation share no
//     factor (the dense backward's geometry).
// The one rule of the Convolution1d layer and of the DIRECT_CONV1D stage; every other dense convolution is cuDNN's.
[[nodiscard]] bool denseDepthwiseCovers(uint64_t kernel_width, uint64_t stride, uint64_t dilation, bool width_kept);

[[nodiscard]] ChannelsLastBackwardSteps channelsLastBackwardSteps(const ChannelsLastForwardSpec& forward);

// A block adds its lanes' sums where a lane has at most 128 strands and its slots can be a power of two: with at most
// a quarter of them idle, or at most a warp of them (short lanes are many to a block, and each would be a set).
[[nodiscard]] ChannelsLastBackwardLanes channelsLastBackwardLanes(const ChannelsLastBackwardSpec& spec);

// The packet size for the backward, as a value for forward.max_packet_elements (at most the spec's own): the ragged
// backward's measured rule (preferredMaxPacketElements(const RaggedBackwardSpec&)) on this kernel's lanes.
[[nodiscard]] uint32_t preferredMaxPacketElements(const ChannelsLastBackwardSpec& spec);

// The steps a pass takes when the spec leaves it to the rule: 16 past 16 taps; 8 from 5 taps, and at every tap count
// without dX; else 4. Halved while a strand would hold more than kChannelsLastBackwardHeldBudget floats (at stride 1
// it never would), and 8 for 16 where 16 would put the sums of dW in the strand's memory and 8 leaves them in its
// registers (preferredSumTapsPerGroup; 48 to 57 taps at stride 1). Measured on an RTX 5090 (C 512, W 2048, BF16 / FP32 us; N 16 cold, then N 4 in L2):
//   without dX (zip 2079 at 3 taps, zip 2080 the others), at 2, 4 and 8 steps
//     1 tap    44.5 / 84.5   43.7 / 83.1   44.1 / 82.8        6.75 /  8.75   6.61 / 8.39   6.65 / 8.25
//     2 taps   45.2 / 84.9   44.2 / 83.8   44.2 / 83.7        8.03 /  9.27   7.95 / 8.84   7.59 / 8.91
//     3 taps   53.5 / 98.7   45.9 / 84.8   45.2 / 85.4        10.0 /  13.6    8.3 / 10.2    7.7 /  9.4
//     4 taps   51.2 / 96.5   45.4 / 83.8   45.7 / 84.5        8.39 / 12.54   6.53 / 9.25   6.62 / 9.23
//   with dX and dW (zip 2080), at 4, 8 and 16 steps
//     1 tap    65.7 / 130.4  65.9 / 129.6  65.4 / 129.8       7.50 / 10.28   8.49 / 10.21   8.87 / 11.28
//     3 taps   67.4 / 132.7  66.8 / 132.8  66.0 / 131.5       8.40 / 12.39   8.69 / 12.88   9.51 / 14.65
//     7 taps   67.3 / 133.2  67.2 / 132.9  68.2 / 133.1       9.30 / 11.82   9.24 / 10.95   9.41 / 11.87
//   with dX alone (zip 2080), at 4, 8 and 16 steps, N 4 in L2: 1 tap 5.24 / 8.01, 5.70 / 8.06, 6.13 / 9.00; 3 taps
//     5.48 / 9.18, 5.87 / 9.51, 7.64 / 11.62; 7 taps 7.41 / 9.62, 6.92 / 9.67, 7.22 / 10.17.
//   with dX and dW (zip 2081), at 4 and 8 steps
//     4 taps   67.6 / 134.4  67.9 / 135.3                     8.92 / 12.67   8.77 / 12.93
//     5 taps   66.8 / 135.7  67.3 / 136.1                     9.03 / 11.75   8.94 / 11.65
//     6 taps   67.1 / 132.7  66.1 / 132.4                     8.76 / 12.14   8.39 / 10.90
//     8 taps   67.5 / 133.3  66.1 / 133.6                     9.55 / 12.25   9.39 / 11.53
//   with dX alone (zip 2081), at 4 and 8 steps, N 4 in L2: 4 taps 5.96 / 9.50, 6.01 / 9.53; 5 taps 6.37 / 9.33,
//     6.25 / 9.10; 6 taps 7.01 / 10.58, 6.48 / 9.30; 8 taps 7.54 / 10.49, 7.14 / 9.81.
//   with dX and dW at 47 to 63 taps (zip 2081), at 8 and 16 steps; at 8 steps the sums are in registers to 53 taps
//     47 taps   108.4 / 150.8   106.0 / 150.9                 29.3 / 30.8   29.5 / 31.8
//     51 taps   116.6 / 150.0   127.7 / 172.1                 32.5 / 34.0   39.9 / 45.7
//     55 taps   245.7 / 257.3   136.1 / 172.0                 66.5 / 69.8   43.1 / 48.5
//     59 taps   254.3 / 275.0   148.7 / 176.1                 70.6 / 74.1   45.4 / 49.6
//     63 taps   274.1 / 285.8   169.5 / 189.3                 74.8 / 78.0   49.6 / 52.4
// So 8 steps without dX (4 is level with it at 1 and 4 taps). With dX 4 steps to 4 taps, where 8 is level, and 8 from
// 5: level cold, level to 12 % faster in L2, and 18 to 27 % faster at N 16 on the same tensors every run in BF16. At
// 48 to 57 taps (stride 1) 8 steps keep the sums of dW in registers where 16 would not, and that is the faster form
// (kChannelsLastBackwardSumsHeldLimit has the rows); from 58 taps 16 steps with the sums in memory.
[[nodiscard]] uint32_t preferredValuesPerPass(const ChannelsLastBackwardSpec& spec);

// The taps of a group of sums of dW in the strand's memory, or 0 for the sums in registers: in memory where the strand
// holds more than kChannelsLastBackwardSumsHeldLimit floats at its pass (kChannelsLastBackwardSumsHeldLimitAt16 at 16
// steps, kChannelsLastBackwardSumsHeldLimitAt16WithoutDx there without dX) and its sums are at least one in
// kChannelsLastBackwardSumsShare of them.
[[nodiscard]] uint32_t preferredSumTapsPerGroup(const ChannelsLastBackwardSpec& spec);

// Main kernel arguments, in order: x, dy, filter, one pointer per channel operand, dx, float* scratch, dw, dbias, then
// unsigned int active_rows and unsigned int steps_per_lane (at least 1). Blocks of 256 threads (required where
// lanes_per_sum > 1), lanes * lane_slots threads, with lanes = active_rows * phases * ceil(steps.steps /
// steps_per_lane). dx may be null without input_gradient; dw and dbias without filter_gradient, and dbias without a
// bias gradient. With filter_gradient the kernel stores one set of sums per lanes_per_sum lanes: a launch of at most
// lanes_per_sum lanes writes dw and dbias (scratch may be null) and needs no finish; a larger one writes scratch
// (ceil(lanes / lanes_per_sum) * scratch_values_per_sum values, 16-byte aligned).
// Finish kernel arguments: const float* scratch, dw, dbias (null without a bias gradient), unsigned int sets. Blocks
// of 256 threads, finish_threads of them: a block for every 32 channels of every sum.
[[nodiscard]] ChannelsLastBackwardSource emitChannelsLastBackward(const ChannelsLastBackwardSpec& spec);

// ---------------------------------------------------------------------------------------------------------------------
// Dense [N, C, W], backward: depthwise, and grouped (below). With Z the convolution before the epilogue and
// dZ[n, c, wo] = dY[n, c, wo] * derivative(Z[n, c, wo], operands), for a depthwise convolution:
//
//   dX[n, c, p]  = sum over k and wo with wo * stride - pre_padding + k * dilation == p of filter[c, k] * dZ[n, c, wo]
//   dW[c, k]     = sum over n and wo of dZ[n, c, wo] * x[n, c, wo * stride - pre_padding + k * dilation]
//   dBias[c]     = sum over n and wo of dZ[n, c, wo]
//
// Z is recomputed from x (in the forward's order, so it is the forward's value); y is not read.
//
// The main kernel is laid out like the forward: a strand owns output packet q of one channel's rows (for dW and
// dBias) and the stride input packets that start at input packet q * stride (for dX), and walks its lane's batch
// items. Per batch item it gets dZ of the outputs it needs, writes its dX packets, and adds its own outputs' terms
// to R + 1 partial sums in registers.
//
// Its blocks follow the rows. A row of at most 512 strands: a block is whole rows (as many as fit in 256 threads, or
// one row). A longer row is cut into segments of at most 256 strands, a block each.
//
// dW and dBias. When a block's strands have walked their batch items, the block adds its owners' partial sums in
// shared memory, in a fixed order: one sum per channel tap (and per bias) for each of the row's segments.
//   - A launch of one lane whose rows are one segment has every term of a channel's dW and dBias in one block, and
//     the block stores them: one launch.
//   - Otherwise the block stores its sums to `scratch` (per lane, channel and tap one value per segment), and a
//     second, small kernel, the finish, adds them: one warp per channel tap, each thread a run of the tap's sums
//     (lanes, then segments, ascending), the 32 run sums added in order through shared memory.
// No atomics either way: the gradients are bitwise reproducible for a given launch layout.
//
// dX of a strand's inputs needs dZ of the outputs around its own (up to (R - 1) * dilation positions of them). Two
// forms differ in where those come from:
//   SHARED     from the block's shared memory: a thread computes dZ of its own outputs only (the forward's loads, plus
//              one dY packet), stores it to shared memory, and after a __syncthreads() reads its neighbours'. Where a
//              row is cut into segments, each block has halo threads at its ends that compute dZ for the neighbouring
//              segment's edge and own nothing. Needs input_gradient, at least one output outside the strand's own,
//              and rows of one segment or a halo of at most 128 strands. Measured on an RTX 5090: as
//              fast as RECOMPUTE or faster wherever it exists; twice as fast at 31 taps.
//   RECOMPUTE  from global memory: the strand loads the x and dY packets of every output it needs and computes their
//              Z itself. For specs without a SHARED form, and nothing extra to do without input_gradient.
//
// Grouped (cg input and m output channels a group, not both 1). dW[co, ci, k] and dBias[co] are an output channel's, as
// above with x of the group's input row ci: a strand owns an output channel's packet and holds cg * R + 1 partial sums.
// dX of an input channel is a sum over the group's m output channels:
//
//   dX[n, g * cg + ci, p] = sum over o, k and wo (as above) of filter[g * m + o, ci, k] * dZ[n, g * m + o, wo]
//
// so it always takes dZ from shared memory (SHARED), and there is no RECOMPUTE form with the input gradient. A block's
// unit is then a group's row (or segment) in max(cg, m) parts side by side: part p's strands compute dZ of the group's
// output channel p (p < m), and write dX of its input channel p (p < cg) from the m parts' dZ, the output channels
// ascending and each one's taps ascending. Blocks are at most 256 threads, so a span is at most 256 / max(cg, m)
// strands and a halo at most half of that; where a row is longer and its halo does not fit, the form does not exist
// (denseBackwardExists). Without the input gradient the layout is the depthwise one over the output channels.
// Measured on an RTX 5090 (1024 output channels, W 2048, bias + ReLU, dX + dW + dBias): 2 in, 2 out at 3
// taps 1.48 (bf16) and 1.53 TB/s (fp32); 4 in, 4 out at 3 taps 1.12 and 1.54; 4 in, 1 out 1.12 and 1.39; 1 in, 2 out
// at 4 taps 1.55 and 1.54. Beyond 12 filter taps an output channel a strand's registers leave one or two blocks
// resident on an SM: 4 in, 4 out at 7 taps 0.65 and 0.93; 8 in, 8 out at 3 taps 0.64 and 1.06. The largest packet is
// the fastest or within 7% of it wherever the rate is at least 1 TB/s.
// What bounds those rows is the arithmetic, not the registers. A form that held one input row (and, for dX, one output
// channel) at a time, reading its taps there and x a second time for dW, was measured: it doubled or
// tripled the resident blocks everywhere, and was faster only where one block had been resident and the rows were long
// in taps (4 in, 4 out at 7 taps: 0.81 against 0.65 at bf16), level or up to 32% slower elsewhere (8 in, 8 out at
// 3 taps, fp32: 0.72 against 1.06). Two blocks of 216 threads keep an SM's issue slots busy; more of them only add the
// loads. It was removed.
enum class Neighbors { RECOMPUTE, SHARED };

struct DenseBackwardSpec {
    DenseForwardSpec forward;  // geometry, dtypes (dY has the output's, dX the input's), epilogue
    bool input_gradient = true;   // write dX
    bool filter_gradient = true;  // reduce dW, and dBias when the epilogue has a bias operand
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;
    Neighbors neighbors = Neighbors::RECOMPUTE;
    // The most strands a depthwise block holds (at least 256): a row of up to this many packets is one block, longer
    // rows are split into blocks of 256. 512 leaves a thread 128 registers; DenseDirectConv1dBackward drops to 256 when
    // the compiled kernel needs more than that.
    uint32_t max_block_threads = 512;
};

struct DenseBackwardSource {
    std::string source;         // the main kernel
    std::string kernel_name;
    std::string finish_source;  // empty without filter_gradient
    std::string finish_kernel_name;
    uint32_t packet_elements = 0;   // P
    uint64_t packets_per_row = 0;   // strands per channel row: enough for every output packet and every input packet
    uint32_t segments_per_row = 0;  // blocks a row's strands are spread over
    uint32_t threads_per_block = 0; // the block size the main kernel must be launched with
    uint64_t lane_slots = 0;        // threads per lane, a multiple of threads_per_block
    uint64_t scratch_values_per_lane = 0;  // C_out * (filter_taps + 1) * segments_per_row (0 without filter_gradient)
    bool one_lane_finishes = false; // a launch of one lane stores dW and dBias itself: no scratch, no finish
    uint32_t input_packets = 0;     // aligned x packets a strand reads per batch item
    uint32_t gradient_packets = 0;  // aligned dY packets a strand reads per batch item
    uint32_t input_packet_bytes = 0;
    uint32_t output_packet_bytes = 0;
    bool bias_gradient = false;
    uint64_t input_channels = 0;  // C_in
    uint32_t filter_taps = 0;     // of one output channel: channels_per_group * R
};

void validate(const DenseBackwardSpec& spec);

// Whether the SHARED form exists for spec (its neighbors field is not read).
[[nodiscard]] bool sharedNeighborsApply(const DenseBackwardSpec& spec);
// The form to use for spec (its neighbors field is not read).
[[nodiscard]] Neighbors preferredNeighbors(const DenseBackwardSpec& spec);
// Whether a backward kernel exists for spec in some form (its neighbors field is not read): always for a depthwise
// convolution and for a grouped one without the input gradient; with it, where the SHARED form exists.
[[nodiscard]] bool denseBackwardExists(const DenseBackwardSpec& spec);

// For the direct kernels to be the ones to use for a grouped convolution: the most channels a group may have in or
// out, and the most taps a strand may hold of them (max(channels_per_group, outputs_per_group) * R).
inline constexpr uint64_t kPreferredGroupChannels = 8;
inline constexpr uint64_t kPreferredGroupFilterTaps = 28;

// Whether the direct kernels are the ones to use for a dense convolution of this shape, forward and backward (the
// Convolution1d layer's rule; forward's epilogue is not read):
//   - depthwise: always. Near copy speed in both directions at every geometry measured.
//   - grouped: up to 8 channels a group in and out, at most 28 taps (4 in, 4 out at 7 taps; 8 in, 8 out at 3), and a
//     backward that exists with the input gradient. Measured against cuDNN (1024 channels,
//     W 2048, bias + ReLU, forward / backward in TB/s, bf16 then fp32):
//       2 in, 2 out, 3 taps   1.40 / 1.50                 cuDNN 0.32 / 0.25
//       4 in, 4 out, 3 taps   1.27 / 1.10                 cuDNN 0.43 / 0.30
//       4 in, 4 out, 7 taps   1.35 / 0.60, 1.41 / 0.91    cuDNN 0.40 / 0.29, 0.36 / 0.21
//       8 in, 8 out, 3 taps   0.96 / 0.64, 1.22 / 1.06    cuDNN 0.43 / 0.25, 0.62 / 0.30
//     and the library's placement takes 0.6 to 12 s where the kernels' takes 0.04 to 0.3. Up to 12 taps both
//     directions also meet the plan's gates (1.2 and 1.0); past that the backward does not, and is still at least
//     twice the library's rate. At 16 channels a group the library's forward is level at bf16 (0.47 against 0.48) and
//     faster at fp32 (0.65 against 0.53), and the kernels have no backward: the library's from there.
[[nodiscard]] bool directKernelsPreferred(const DenseForwardSpec& forward);

// Main kernel arguments, in order: x, dy, filter, one pointer per channel operand, dx, float* scratch, dw, dbias, then
// unsigned int active_rows, unsigned int rows_per_lane. Blocks of threads_per_block threads, lanes * lane_slots
// threads. dx may be null without input_gradient; dw and dbias without filter_gradient, and dbias without a bias
// gradient. scratch (lanes * scratch_values_per_lane values, 16-byte aligned) may be null when the launch is one lane
// and one_lane_finishes; such a launch needs no finish. dw and dbias may be null in any other launch.
// Finish kernel arguments: const float* scratch, dw, dbias (null without a bias gradient), unsigned int lanes. Blocks
// of 256 threads, one warp per channel tap: C_out * (filter_taps + 1) * 32 threads.
[[nodiscard]] DenseBackwardSource emitDenseBackward(const DenseBackwardSpec& spec);

// ---------------------------------------------------------------------------------------------------------------------
// Packed ragged values, depthwise, backward: dX, dW and dBias from x and dY, with dZ = dY * derivative(Z) and Z
// recomputed from x as for the dense backward. Laid out like the ragged forward: a strand is a packet of P adjacent
// channels of one lane, and walks the lane's values in order.
//
//   WINDOW (dilation 1, as the forward's)  The strand slides two windows, of x and of dZ. Per output t it loads one x
//           packet and one dY packet, computes Z once, stores dX of value t - pre_padding, and adds the output's terms
//           of dW and dBias when the output is the lane's. A lane owns its values as inputs and as outputs and takes
//           them a row at a time; for the dX at a row part's ends the strand starts up to (R - 1 - pre_padding) outputs
//           early and runs pre_padding outputs on (into the next lane's, never past the row), computing their dZ only.
//           With forward.values_per_step = V > 1 a pass takes V outputs: V x packets and V dY packets are loaded
//           before any is used, and the V sums of Z, and then of dX, are taken side by side (see Taps::WINDOW). Both
//           windows have V * ceil((R + V - 1) / V) slots. Every sum keeps its order: bitwise equal to V = 1.
//   GATHER  Per value the strand loads what its gradients need: dY of the outputs that read the value (R of them), x at
//           every tap of those outputs when the epilogue has a derivative, and x at the value's own taps for dW.
//
// dW and dBias. A strand's channels are its own, so its partial sums over its lane are complete per lane: a launch of
// one lane stores dW and dBias itself; otherwise each strand stores its sums to `scratch` (per lane and channel, the R
// taps and the bias) and the finish kernel adds the lanes' in a fixed order (see the dense backward).
struct RaggedBackwardSpec {
    RaggedForwardSpec forward;  // geometry, dtypes (dY has the output's, dX the input's), epilogue, tap form
    bool input_gradient = true;   // write dX
    bool filter_gradient = true;  // reduce dW, and dBias when the epilogue has a bias operand
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;
};

struct RaggedBackwardSource {
    std::string source;         // the main kernel
    std::string kernel_name;
    std::string finish_source;  // empty without filter_gradient
    std::string finish_kernel_name;
    uint32_t packet_elements = 0;   // P
    uint64_t packets_per_row = 0;   // C / P
    uint64_t lane_slots = 0;        // threads per lane
    uint32_t lanes_per_sum = 1;            // lanes whose sums the main kernel adds itself: a block's, or 1
    uint64_t scratch_values_per_sum = 0;   // C * (R + 1) floats of scratch per lanes_per_sum lanes (0 without filter_gradient)
    uint32_t input_loads = 0;       // x packets a strand loads per value (in the middle of a lane, for WINDOW)
    uint32_t gradient_loads = 0;    // dY packets a strand loads per value
    uint32_t input_packet_bytes = 0;
    uint32_t output_packet_bytes = 0;
    bool bias_gradient = false;
    uint32_t values_per_step = 1;   // V
    uint32_t window_slots = 0;      // window taps: packets of x, and of dZ, a strand keeps decoded
};

void validate(const RaggedBackwardSpec& spec);

// Past kMaxKernelWidth taps (isWide(spec.forward)) there is no such kernel: emitRaggedBackward throws, and the
// backward is the kernels of planRaggedWideBackward, below.
//
// Main kernel arguments, in order: x, dy, offsets, filter, one pointer per channel operand, dx, float* scratch, dw,
// dbias, then unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane. Blocks of 256
// threads (required where lanes_per_sum > 1), lanes * lane_slots threads. dx may be null without input_gradient. With
// filter_gradient the kernel stores one set of sums per lanes_per_sum lanes: a launch of at most lanes_per_sum lanes
// writes dw and dbias (scratch may be null); a larger one writes scratch (ceil(lanes / lanes_per_sum) *
// scratch_values_per_sum values; dw and dbias may be null) and needs the finish.
// Finish kernel arguments: const float* scratch, dw, dbias (null without a bias gradient), unsigned int sets of sums.
// Blocks of 256 threads, one warp per channel tap: C * (R + 1) * 32 threads.
[[nodiscard]] RaggedBackwardSource emitRaggedBackward(const RaggedBackwardSpec& spec);

// Lanes whose sums of dW and dBias the main kernel adds itself. Where a lane's slots divide a block of 256 and leave
// room for two lanes or more, the block's lanes hand their sums over in shared memory and the block stores one set:
// scratch and the finish then work per block, not per lane, and a launch of one block needs neither. Otherwise 1.
[[nodiscard]] uint32_t raggedLanesPerSum(const RaggedBackwardSpec& spec);

// The tap form for the backward: WINDOW wherever it applies (measured on zip 1827: faster than GATHER by more than 2 %
// in 123 of 192 timings, slower in 21, none of those above 8 % on anything taking 20 us or more), but WALK, the kernels of
// planRaggedWideBackward, from kWalkBackwardMinTaps taps, for an FP32 dY with a derivative from kWalkBackwardMinTapsFp32, for a 16-bit
// one without from kWalkBackwardMinTapsNoDerivative, and under a dilation as the forward's. Measured as the forward's table above, dX +
// dW + dBias, us:
//   taps               before    BF16                                  FP32
//   7                  window    55.1 / 26.7 -> 103.6 / 35.9           109.0 / 46.5 -> 208.0 / 56.3       (window stays)
//   15                 window    71.7 / 40.4 -> 104.1 / 38.6           112.8 / 51.2 -> 219.1 / 59.2       (window stays)
//   23                 window    80.0 / 48.1 -> 110.4 / 42.5           118.0 / 55.4 -> 215.6 / 61.9       (window stays)
//   31                 window    112.2 / 80.6 -> 202.0 / 79.2          153.8 / 101.2 -> 314.9 / 143.2     (window stays)
//   33                 window    102.4 / 66.0 -> 137.5 / 52.7          124.6 / 67.6 -> 222.3 / 66.5       (window stays in FP32)
//   39                 window    124.2 / 79.6 -> 112.4 / 48.6          147.8 / 83.7 -> 235.0 / 69.2       (window stays in FP32)
//   47                 window    154.0 / 103.9 -> 124.7 / 55.4         160.3 / 103.2 -> 229.2 / 72.6
//   51                 window    211.8 / 131.1 -> 137.6 / 59.1         196.3 / 119.2 -> 232.7 / 74.5
//   63                 window    1751 / 918 -> 141.9 / 66.2            685.4 / 356.9 -> 232.9 / 83.7
//   75                 wide      506.6 / 225.6 -> 149.5 / 76.9         606.1 / 262.8 -> 241.0 / 96.0
//   87, dilation 2     wide      2305 / 925 -> 173.2 / 97.3            2731 / 1055 -> 246.3 / 111.4
//   3, dilation 2      gather    58.1 / 31.0 -> 96.5 / 36.8            118.6 / 50.2 -> 203.8 / 56.3       (gather stays)
//   3, dilation 64     gather    70.1 / 32.1 -> 201.8 / 81.2           219.4 / 50.0 -> 291.5 / 99.5       (gather stays)
//   7, dilation 4      gather    95.9 / 48.1 -> 103.9 / 43.8           184.8 / 89.7 -> 203.8 / 60.7
//   15, dilation 2     gather    190.0 / 95.7 -> 112.9 / 44.4          353.7 / 162.9 -> 216.7 / 62.0
// The window kernel reads each tensor once where walk taps' three kernels write and read dZ in FP32, which on the full rows here
// are 50 MB more beside x, dY and dX: there the window is the faster to 33 taps in BF16 and 51 in FP32, and on batches the L2 holds
// no faster from 33 on in either. It also takes 0.9 s to compile at 33 taps and 5 at 63, walk taps 0.2.
// Without a derivative dZ is dY, the kernels are two and nothing is stored between them (zip 2580, no bias, dX + dW):
//   7                  window    54.6 / 25.7 -> 58.5 / 28.7            112.1 / 47.8 -> 133.2 / 44.8       (window stays)
//   15                 window    65.0 / 36.6 -> 55.4 / 27.3            113.4 / 50.7 -> 136.2 / 46.3       (window stays in FP32)
//   23                 window    68.3 / 42.1 -> 57.6 / 30.7            118.7 / 53.6 -> 138.4 / 46.6       (window stays in FP32)
//   33                 window    82.5 / 53.6 -> 64.5 / 36.6            124.3 / 61.3 -> 143.6 / 49.5
//   39                 window    97.2 / 62.4 -> 64.5 / 38.6            147.1 / 76.8 -> 148.3 / 52.7
//   51                 window    211.9 / 125.1 -> 75.7 / 43.6          210.4 / 127.8 -> 152.4 / 55.4
//   63                 window    948.0 / 470.6 -> 85.1 / 48.0          915.9 / 456.9 -> 152.9 / 59.3
//   7, dilation 4      gather    77.0 / 39.6 -> 67.7 / 35.8            150.0 / 70.6 -> 141.8 / 60.7
//   7, dilation 16     gather    86.7 / 42.9 -> 84.6 / 60.7            296.7 / 61.1 -> 162.4 / 75.9       (gather stays)
inline constexpr uint32_t kWalkBackwardMinTaps = 32;
inline constexpr uint32_t kWalkBackwardMinTapsNoDerivative = 15;
inline constexpr uint32_t kWalkBackwardMinTapsFp32 = 40;
[[nodiscard]] Taps preferredTaps(const RaggedBackwardSpec& spec);

// The packet size for the backward, as a value for forward.max_packet_elements (at most the spec's own). A kernel
// that sums dW hands over P * (R + 1) floats per thread at its end, per lane, or per block where a block adds its
// lanes' (raggedLanesPerSum): the number of threads is the device's, so on a batch of few values the sums are most of
// the memory traffic, and smaller packets mean fewer of them. The rule is the largest packet whose sums come to at
// most 12 floats per thread where the kernel also writes dX and 6 where it does not; a kernel without dW keeps the
// largest packet. Measured on an RTX 5090 (zip 1829; packets of 4, 2 and 1 on 14 geometries, two dtypes and four
// row-length mixes, 96 timings per kind of kernel), time over the best packet size of each timing, geometric mean:
//   dX and dW   this rule 1.007 (worst 1.08)   largest packet 1.049 (worst 1.34)   one channel 1.042 (worst 1.33)
//   dW only     this rule 1.002 (worst 1.05)   largest packet 1.141 (worst 1.82)   one channel 1.021 (worst 1.26)
//   dX only     largest packet 1.011           one channel 1.041
// On short rows alone (two of the four mixes) the largest packet was 9 % and 27 % behind the best.
[[nodiscard]] uint32_t preferredMaxPacketElements(const RaggedBackwardSpec& spec);

// Outputs per pass for the backward: 1 without window taps; 16 above 16 taps and 8 from 9 to 16; up to 8 taps, 4 where
// the kernel writes dX, and without dX 2 up to 4 taps and 8 from 5. Measured on an RTX 5090 (zip 1830, at the packet sizes
// preferredMaxPacketElements picks; 96 timings per kind of kernel). Time over the best setting of each timing,
// geometric mean (worst), then the rule's time over one output per pass, geometric mean:
//   dX and dW   this rule 1.015 (1.12)   one output per pass 1.126 (1.80)   0.90
//   dW only     this rule 1.013 (1.17)   one output per pass 1.090 (1.89)   0.93
//   dX only     this rule 1.007 (1.05)   one output per pass 1.098 (2.29)   0.92
// 512 channels, 31 taps, BF16, full rows, dX and dW: 222.7 us at 1, 178.2 at 2, 142.7 at 4, 123.9 at 8, and 112.5 at 16
// (zip 1832; 6-10 % under 8 for the three kinds of kernel on full and uniform BF16 rows, within 2 % either way on FP32
// and on short rows; the forward gains nothing from 16 and loses 20 % on skewed rows). 9 to 30 taps are not measured.
// That kernel uses 255 registers a thread at 8 and one block of 256 threads per SM; a limit on registers at the linker
// (-maxrregcount=128, two blocks) made it 11 times slower, and no kernel faster by its registers. The dW-only
// kernels at 4 taps are the ones a large batch punishes for more: 262144 values x 1024 channels BF16, 675 us at 1, 648
// at 2, 745 at 4, 772 at 8.
[[nodiscard]] uint32_t preferredValuesPerStep(const RaggedBackwardSpec& spec);

// ---------------------------------------------------------------------------------------------------------------------
// Packed ragged values, depthwise, backward, past kMaxKernelWidth taps: a strand cannot hold the filter, two windows
// and R partial sums, so the gradients are up to three kernels, each one pass over the values with nothing held per
// tap but a chunk's loads:
//
//   dZ   = dY * derivative(Z) to an FP32 scratch [A, C]: the wide forward with dY as a value operand and that product
//          as its result. Not run where the epilogue has no derivative (dZ is dY, read in its own dtype).
//   dX   the wide forward on dZ with the filter reversed (RaggedForwardSpec::reversed_filter) and no epilogue.
//   dW and dBias from x and dZ (RaggedWideFilterGradientSpec): a strand is one channel's chunk of
//          kWideGradientTapChunk taps over one lane of outputs. Per output it loads dZ once and the chunk's taps of x
//          (checked at a row's ends) and adds the products to the chunk's sums; the first chunk's strand also sums dZ
//          for the bias. A block holds every lane of its strands: when the lanes are walked they hand their sums over
//          in shared memory, and the first lane's threads add them in lane order and store dW and dBias. One launch,
//          no scratch, no atomics: bitwise reproducible for a given number of lanes.
//
// dX's sum runs over the filter's taps descending (the reversed forward's ascending); dW's and dBias's over a lane's
// outputs ascending, then the lanes ascending.
struct RaggedWideFilterGradientSpec {
    DataType input_dtype = DataType::FP32;     // x
    DataType gradient_dtype = DataType::FP32;  // dZ as the kernel reads it: FP32 (the scratch), or dY's dtype
    DataType offsets_dtype = DataType::UINT32;
    uint64_t channels = 0;
    uint32_t kernel_width = 0;  // R
    uint32_t dilation = 1;
    uint32_t pre_padding = 0;   // the convolution's
    bool bias_gradient = false;
    // Outputs a strand takes a pass (1, 2, 4, 8 or 16; above 1 at dilation 1 only): V outputs of one row share the
    // loads of their taps, kWideGradientTapChunk + V - 1 values of x and V of dZ for 16 * V multiply-adds; a row's or a
    // lane's last outputs are one more pass over the ones left. Each tap's sum takes its outputs in ascending order
    // either way: bitwise equal to V = 1.
    uint32_t values_per_step = 1;
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;
};

struct RaggedWideFilterGradientSource {
    std::string source;
    std::string kernel_name;
    uint32_t chunks = 0;  // ceil(R / kWideGradientTapChunk)
    uint64_t slots = 0;   // strands a lane: C * chunks
    uint32_t values_per_step = 1;  // V
};

void validate(const RaggedWideFilterGradientSpec& spec);

// Kernel arguments, in order: x, dz, offsets, dw ([C, 1, R]), dbias (null without a bias gradient), then unsigned
// long long active_values, unsigned int num_rows, unsigned int values_per_lane, unsigned int lanes. Blocks of 256
// threads, required; lanes divides 256, values_per_lane * lanes covers the active values, and a block holds 256 / lanes
// strands: ceil(slots * lanes / 256) blocks.
[[nodiscard]] RaggedWideFilterGradientSource emitRaggedWideFilterGradient(const RaggedWideFilterGradientSpec& spec);

// The same gradient by the walk of Taps::WALK: a strand holds a channel's R sums (and the bias') and its window, and lanes
// store a set of sums each, which the finish adds in order (channelsLastBackwardLanes' sets, a lane a set). At most
// kMaxChannelsLastKernelWidth taps; values_per_step at any dilation.
struct RaggedWalkFilterGradientSource {
    std::string source;
    std::string kernel_name;
    std::string finish_source;
    std::string finish_kernel_name;
    uint32_t packet_elements = 0;
    uint64_t lane_slots = 0;              // threads per lane, whole warps
    uint32_t values_per_step = 1;         // V
    uint64_t scratch_values_per_sum = 0;  // C * (R + 1) floats of scratch a lane
    uint64_t finish_threads = 0;          // in blocks of 256
};
// Kernel arguments, in order: x, dz, offsets, float* scratch, dw ([C, 1, R]), dbias (null without a bias gradient), then
// unsigned long long active_values, unsigned int num_rows, unsigned int values_per_lane. A launch of one lane writes dw and
// dbias (scratch may be null) and needs no finish. The finish's: const float* scratch, dw, dbias, unsigned int sets.
[[nodiscard]] RaggedWalkFilterGradientSource emitRaggedWalkFilterGradient(const RaggedWideFilterGradientSpec& spec);

// The kernels of a wide backward, or of one with walk taps. The forward-shaped kernels take gather taps, or walk taps, and
// spec.forward's packet limit; they and the filter gradient take their rule's values a pass (spec.forward.values_per_step
// is not read).
struct RaggedWideBackwardPlan {
    bool walk = false;  // walk taps: the kernels read the filter as it is, and the filter gradient is emitRaggedWalkFilterGradient's
    bool preactivation_gradient = false;            // the epilogue has a derivative: the dZ kernel runs
    RaggedForwardSpec preactivation_gradient_spec;  // emitRaggedForward's: x, the filter by tap, dY as value operand 0
    bool input_gradient = false;
    RaggedForwardSpec input_gradient_spec;          // emitRaggedForward's: dZ as x, the filter by tap, dX as y
    bool filter_gradient = false;
    RaggedWideFilterGradientSpec filter_gradient_spec;
    DataType gradient_dtype = DataType::FP32;       // dZ as dX's and dW's kernels read it
};

// Throws std::invalid_argument unless isWide(spec.forward) or its taps are Taps::WALK.
[[nodiscard]] RaggedWideBackwardPlan planRaggedWideBackward(const RaggedBackwardSpec& spec);

// ---------------------------------------------------------------------------------------------------------------------
// The unfold: a fold's backward, the memory-bound half of a channel-mixing convolution's backward on ragged values.
// With dZ[t, c] = dY[t, c] * derivative (the fold's epilogue's, below):
//
//   dP[u, k * C + c] = dZ[u + pre_padding - k * dilation, c]   where that output is in u's row, else 0
//   dBias[c]         = sum over t of dZ[t, c]
//
// and the convolution's gradients are two GEMMs on dP: dX = dP x W^T and dW = X^T x dP.
//
// Laid out like the fold: a strand is a packet of P adjacent channels of one lane and walks the lane's values. Per
// value t it loads one dY packet (and one packet of what the derivative is taken at), and stores dZ to the R places
// the fold read for output t (tap k: value t - pre_padding + k * dilation of plane k, where that is in the row), and
// zeros to the planes of its own value that no output reads (near a row's ends). Every element of dP is written
// exactly once: (R + 2) * |y| bytes, (R + 1) without a derivative. Past kMaxKernelWidth taps (to kMaxFoldKernelWidth,
// as the fold) the stores are loops over the taps instead of R statements.
//
// The derivative. The fold's sum is not recomputed (that would read the R planes again, and they are a GEMM's output
// that is not kept). It is taken at
//   PREACTIVATION  z [A, C], which the fold stored (RaggedForwardSpec::keep_preactivation): epilogue.derivative
//   RESULT         y [A, C], the fold's output: epilogue.result_derivative, for the epilogues that have one
// An epilogue without a derivative needs neither and the kernel has no such argument.
//
// dBias as the ragged backward's sums: a strand adds its channels' dZ over its lane; where a block holds several
// whole lanes the block adds its lanes' sums; a launch of one set of sums stores dBias itself, a larger one writes
// scratch (one value per set and channel) for the finish kernel to add in a fixed order.
enum class DerivativeFrom { PREACTIVATION, RESULT };

struct RaggedUnfoldSpec {
    // The fold: geometry, dtypes (dY and what the derivative is taken at have its output's, dP its input's), epilogue.
    // fold.fold must be set; keep_preactivation and filter_dtype are not read.
    RaggedForwardSpec fold;
    DerivativeFrom derivative_from = DerivativeFrom::PREACTIVATION;  // read where the epilogue has a derivative
    bool bias_gradient = true;  // reduce dBias, where the epilogue has a bias operand
    DataType bias_gradient_dtype = DataType::FP32;
};

struct RaggedUnfoldSource {
    std::string source;         // the main kernel
    std::string kernel_name;
    std::string finish_source;  // empty without a bias gradient
    std::string finish_kernel_name;
    uint32_t packet_elements = 0;   // P
    uint64_t packets_per_row = 0;   // C / P
    uint64_t lane_slots = 0;        // threads per lane
    uint32_t lanes_per_sum = 1;           // lanes whose sums the main kernel adds itself: a block's, or 1
    uint64_t scratch_values_per_sum = 0;  // C floats of scratch per lanes_per_sum lanes (0 without a bias gradient)
    uint32_t plane_packet_bytes = 0;      // a dP packet
    uint32_t gradient_packet_bytes = 0;   // a dY packet, and one of what the derivative is taken at
    bool derivative = false;      // the kernel has the argument the derivative is taken at
    bool bias_gradient = false;
};

void validate(const RaggedUnfoldSpec& spec);

// Lanes whose sums of dBias the main kernel adds itself, as raggedLanesPerSum.
[[nodiscard]] uint32_t raggedUnfoldLanesPerSum(const RaggedUnfoldSpec& spec);

// A chunk of a wider unfold (fold.tap_chunk; fold.running_sum is not read): dp holds the chunk's planes alone and its
// first tap is a launch argument, as the fold's. Every chunk takes the same dY and derivative; one of them reduces
// dBias.
//
// Main kernel arguments, in order: z or y (only where the epilogue has a derivative), dy, offsets, one pointer per
// channel operand, dp, float* scratch, dbias, then unsigned long long active_values, unsigned int num_rows,
// unsigned int values_per_lane, and unsigned int first_tap (with fold.tap_chunk). Blocks of 256 threads (required where lanes_per_sum > 1), lanes * lane_slots threads.
// With a bias gradient the kernel stores one set of sums per lanes_per_sum lanes: a launch of at most lanes_per_sum
// lanes writes dbias (scratch may be null); a larger one writes scratch (ceil(lanes / lanes_per_sum) *
// scratch_values_per_sum values; dbias may be null) and needs the finish.
// Finish kernel arguments: const float* scratch, a null pointer, dbias, unsigned int sets of sums. Blocks of 256
// threads, one warp per channel: C * 32 threads.
[[nodiscard]] RaggedUnfoldSource emitRaggedUnfold(const RaggedUnfoldSpec& spec);

// ---------------------------------------------------------------------------------------------------------------------
// The filter between its two layouts. A convolution's filter is [C_out, C_in, R]. The GEMM of a channel-mixing
// convolution on ragged values (the fold, above) takes it as [C_in, R * C_out], tap k's matrix in columns k * C_out ...:
//
//   planes[ci, k * C_out + co] = filter[co, ci, k]
//
// No leading dimension or transpose of the GEMM gives one from the other (tap k's matrix has a stride of R inside the
// filter), so it is a copy of C_in * R * C_out elements: a thread per element of the output, reading the other
// layout's element and converting it to the output dtype. With one input channel the planes are a depthwise filter
// [C, 1, R] by tap, [R, C]: what the wide ragged depthwise kernels read (isWide). To kMaxFoldKernelWidth taps.
struct FilterPlanesSpec {
    DataType input_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    uint64_t input_channels = 0;   // C_in
    uint64_t output_channels = 0;  // C_out
    uint32_t kernel_width = 0;     // R
    // true: the filter to its planes; false: planes (a gradient, say) back to the filter's layout.
    bool to_planes = true;
};

struct FilterPlanesSource {
    std::string source;
    std::string kernel_name;
    uint64_t elements = 0;  // C_in * R * C_out: the launch covers that many threads
};

void validate(const FilterPlanesSpec& spec);

// Kernel arguments: the input, the output. One thread per element.
[[nodiscard]] FilterPlanesSource emitFilterPlanes(const FilterPlanesSpec& spec);

}  // namespace ThorImplementation::DirectConv1d
