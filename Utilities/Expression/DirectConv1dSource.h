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
    // statements and result. Only the wide ragged forward takes them (RaggedForwardSpec, past kMaxKernelWidth taps):
    // its backward's first kernel is that forward with dY as a value operand and dY * derivative as its result.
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
    // Tuning, window taps only: the values a strand takes per pass of its loop (1, 2, 4, 8 or 16). See Taps::WINDOW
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
    // A wide filter only (isWide): tap k is weighted by the filter's tap R - 1 - k. With pre_padding set to
    // dilation * (R - 1) minus the convolution's, the kernel run on dZ is the convolution's input gradient.
    bool reversed_filter = false;
    // The wide form (isWide) for a filter of kWideTapChunk to kMaxKernelWidth taps, which would otherwise be held in
    // registers: the backward of such a filter can be the wide form's kernels (wideBackwardPreferred). Not for a fold.
    bool filter_by_tap = false;
};

// A filter wider than the kernels that hold their taps in registers take (kMaxKernelWidth), or one that asks for it
// (RaggedForwardSpec::filter_by_tap), and not a fold: the wide form. A strand holds no tap. Its filter argument is the filter by tap in FP32, [R, C] (tap k of channel c at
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

// The widest filter of the kernels that hold their taps in registers (every kernel but the fold, the unfold and the
// wide ragged depthwise kernels).
inline constexpr uint32_t kMaxKernelWidth = 64;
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

// Threads per lane for the spec: C / P, rounded up to a multiple of the warp size for window taps.
[[nodiscard]] uint64_t laneSlots(const RaggedForwardSpec& spec);

// The tap form to use for the spec's geometry, from measurements (RTX 5090, patch 1818, at the packet sizes
// packetElements picks, on 1000, 1022 and 1024 channels): window taps from 4 taps up, where they ran from 4% slower to
// 12% faster at 4 taps (faster in 17 of 20 rows), 2-17% faster at 8 and 4-53% faster at 31. Gather taps at 2 and 3
// taps (not measured at these packet sizes); wherever window taps do not apply; and where whole warps per lane would
// leave more than a quarter of a lane's threads idle (few channels).
[[nodiscard]] Taps preferredTaps(const RaggedForwardSpec& spec);

// The filter taps a strand holds in registers, P * R, at most. Measured on an RTX 5090 (patch 1816, 1024 channels,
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
//              and rows of one segment or a halo of at most 128 strands. Measured on an RTX 5090 (patch 1822): as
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
// Measured on an RTX 5090 (patch 1841; 1024 output channels, W 2048, bias + ReLU, dX + dW + dBias): 2 in, 2 out at 3
// taps 1.48 (bf16) and 1.53 TB/s (fp32); 4 in, 4 out at 3 taps 1.12 and 1.54; 4 in, 1 out 1.12 and 1.39; 1 in, 2 out
// at 4 taps 1.55 and 1.54. Beyond 12 filter taps an output channel a strand's registers leave one or two blocks
// resident on an SM: 4 in, 4 out at 7 taps 0.65 and 0.93; 8 in, 8 out at 3 taps 0.64 and 1.06. The largest packet is
// the fastest or within 7% of it wherever the rate is at least 1 TB/s.
// What bounds those rows is the arithmetic, not the registers. A form that held one input row (and, for dX, one output
// channel) at a time, reading its taps there and x a second time for dW, was measured (patch 1844): it doubled or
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
//   - depthwise: always. Near copy speed in both directions at every geometry measured (logs of patches 1819, 1822).
//   - grouped: up to 8 channels a group in and out, at most 28 taps (4 in, 4 out at 7 taps; 8 in, 8 out at 3), and a
//     backward that exists with the input gradient. Measured against cuDNN (patches 1841 to 1843; 1024 channels,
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
// in 123 of 192 timings, slower in 21, none of those above 8 % on anything taking 20 us or more).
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

// The kernels of a wide backward. The forward-shaped kernels take gather taps and spec.forward's packet limit; they and
// the filter gradient take preferredValuesPerStep's values a pass (spec.forward.values_per_step is not read).
struct RaggedWideBackwardPlan {
    bool preactivation_gradient = false;            // the epilogue has a derivative: the dZ kernel runs
    RaggedForwardSpec preactivation_gradient_spec;  // emitRaggedForward's: x, the filter by tap, dY as value operand 0
    bool input_gradient = false;
    RaggedForwardSpec input_gradient_spec;          // emitRaggedForward's: dZ as x, the filter by tap, dX as y
    bool filter_gradient = false;
    RaggedWideFilterGradientSpec filter_gradient_spec;
    DataType gradient_dtype = DataType::FP32;       // dZ as dX's and dW's kernels read it
};

// Throws std::invalid_argument unless isWide(spec.forward).
[[nodiscard]] RaggedWideBackwardPlan planRaggedWideBackward(const RaggedBackwardSpec& spec);

// The narrowest filter whose backward is better as the wide form's kernels than as the one kernel that holds its taps,
// two windows and R sums, at dilation 1. Measured on an RTX 5090 (zips 1915 and 1916; 768 channels, 4 x 512 values,
// bias + ReLU, dX + dW + dBias, microseconds in BF16 / FP32 on full rows):
//   taps                      16        24        32        40        48        56          63        65 (wide)
//   the one kernel         28 / 31   30 / 32   42 / 44   57 / 57   77 / 80   203 / 105   347 / 152
//   dW alone + dX alone    35 / 42   37 / 43   51 / 58   59 / 65   69 / 75    92 / 95    102 / 105
//   the wide form's        35 / 39   39 / 42   43 / 47   47 / 52   51 / 57    56 / 63     57 / 64     60 / 69
// and at 41 % of the values active (835 of 2048):
//   the one kernel         24 / 25   25 / 25   35 / 36   48 / 48   66 / 67   164 / 89    238 / 109
//   the wide form's        22 / 23   24 / 26   27 / 29   30 / 32   33 / 35    36 / 38     36 / 37     37 / 40
// (zip 1917 for the wide form below 65 taps). The one kernel runs out of registers from about 48 taps, and its stamps
// reach 2 to 4 s where the wide form's are 0.3 to 0.5. At 32 taps the two are level on full rows (the one kernel 2 to
// 6 % ahead) and the wide form is 1.2 to 1.3 times faster on rows of uneven length; at 24 the one kernel is about 1.3 times
// faster on full rows and level otherwise. 25 to 31 taps are not measured.
inline constexpr uint32_t kWideBackwardMinTaps = 32;

// Whether spec's backward should be the wide form's (spec.forward.filter_by_tap set, or the filter past
// kMaxKernelWidth): from min_taps taps at dilation 1, and always past kMaxKernelWidth.
[[nodiscard]] bool wideBackwardPreferred(const RaggedForwardSpec& forward, uint32_t min_taps = kWideBackwardMinTaps);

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
