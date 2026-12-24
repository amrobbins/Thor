#pragma once

// Source generator for Thor's direct convolution kernels of rank 2 and 3 on dense channels-last tensors, for
// convolutions of few channels a group, which memory bounds and not arithmetic. Depthwise:
//
//   x [N, H, W, C] or [N, D, H, W, C], filter [C, kH, kW, 1] or [C, kD, kH, kW, 1], y [N, H_out, W_out, C] or
//   [N, D_out, H_out, W_out, C]
//
//   y[n, o..., c] = epilogue(sum over taps t... of filter[c, t...] * x[n, o * stride - pre_padding + t * dilation, c])
//
// where a tap outside the tensor reads zero. Any stride, dilation and padding on each axis. And groups of several
// channels (ForwardSpec::channels_per_group and outputs_per_group; the forward, and the gradient of x at strides of
// 1: "Groups of several channels" below). The forward; and the
// backward in two launches (plans/Thor_Convolution_Performance_Log31, section 5): the gradient kernel (GradientSpec),
// which takes dZ = dY * derivative of the epilogue and sums the gradients of the filter and the bias, and the
// gradient of x from dZ, which is the forward's kernel on a spec of its own (inputGradientSpec at strides of 1;
// one kernel of every class of dX's elements at a stride, inputGradientSpecs).
// The rank-1 kernels are DirectConv1dSource.h's (ChannelsLastForwardSpec), whose walk this one
// carries to more axes. Those are depthwise: a dense sequence with groups of several channels runs on these, as rank 2
// with a last axis of one position and one tap (DirectConvNdStage.h; the same elements), where a thread's window is
// the filter's reach along the sequence and one output a step. Checked against the definition on the CPU for the
// forward, the gradient of x (at a stride too) and the gradient kernel (plans/Thor_Convolution_Performance_Log85);
// not yet measured on a device.
//
// One kernel, the window kernel, which runs wherever a thread can hold its filter (preferredForm). And, for a filter
// no one thread holds, the same sums in several window kernels (ForwardForm::Parts, forwardParts): each takes a run
// of the taps of one axis (ForwardSpec::cut_axis: the rule's is the middle axis at rank 3, whose parts keep every
// row of the walk, and the first at rank 2, with the last where the first has no runs) and passes its sums on to the
// next as FP32. That is the forward's, dX's and Z's for dZ (gradientParts).
//
// There was a second kernel to patch 2189, the ring kernel: a block kept the rows its taps reach in a ring in its
// shared memory, so every tap of every output was a load from shared memory. It ran at a copy's rate at 3x3 and from
// 25 taps took 1.8 to 2.9 times the window kernel's time in BF16 (zip 2105; plans/Thor_Convolution_Performance_Log31).
// It was what the filters no window thread holds ran on until their parts were measured against it (RTX 5090; cold
// us, BF16 and FP32):
//   - zip 2154's run (Log56): the forward of 11x11 on 384 channels at 28x28 in two window kernels took 66 and 80
//     where the ring kernel took 346 and 176, on 96 channels 20 and 24 for 94 and 51; 5x5x5 on 64 channels at
//     8x28x28 in three took 47 and 59 for 101 and 80; dX the same within 2 %.
//   - zip 2157's run (Log58), filters a dilation keeps from one thread, on 384 channels at 28x28, down to three taps
//     a kernel: 3x3 at dilation 12 in three kernels 49 and 68 for the ring kernel's 121 and 116; 5x5 at dilation 4 in
//     three 69 and 87 for 144 and 91; 7x7 at dilation 2 in two 57 and 69 for 155 and 108; 7x7 at dilation 3 in four
//     88 and 114 for 553 and 121; 9x9 at dilation 2 in three 81 and 101 for 464 and 155. And the gradient (dZ and
//     the sums) with Z in parts against dZ by the ring kernel: 11x11 on 384 channels 152 and 165 for 406 and 282;
//     5x5x5 112 and 127 for 162 and 151; the five dilated filters 1.2 to 4.1 times as fast.
//   - zip 2160's run (Log61), the forward on 384 channels at 28x28: 13x13 in three kernels 91 and 110 for the ring
//     kernel's 694 and 304; 15x15 in three 107 and 126 for 2786 and 359; 17x17 in five 161 and 187 for 783 and 756.
//   - zip 2183's run (Log66), the axis a filter is cut on, the forward on the first, the middle and the last axis:
//     7x7x7 on 64 channels at 8x28x28 203 and 192, 81 and 91, 299 and 247; 5x5x5 47 and 59, 32 and 36, 90 and 85;
//     3x9x9, which the first does not hold, 73 and 71 on the middle and 200 and 238 on the last, for the ring
//     kernel's 160 and 130; and at rank 2, on the first and the last, 13x13 90 and 109 for 106 and 115, 21x21 261
//     and 303 for 467 and 486, 31x31 759 and 868 for 1678 and 1956; 1x71 on the last 48 and 63 for the ring kernel's
//     122 and 83. dX within 2 % of the forward on every one, and the gradient of 7x7x7 on the middle axis 169 and
//     181 for 399 and 436 on the first.
//   - zip 2189's run (Log68), the layers on the rule's cut, a step against the layer before: 7x7x7 356 and 397 for
//     881 and 881; 5x5x5 142 and 150 for 224 and 248; 3x9x9 314 and 297 for cuDNN's 6170 and 9130; 1x71 211 and 264
//     for cuDNN's 888 and 1154.
// With that the rule left the ring kernel no filter (of 21,180 specs swept, none: Log66), and patch 2190 removed it.
//
// The geometry, the dtypes, the epilogue and a thread's shape are constants of the source. The active batch items
// and the steps a lane are launch arguments.
//
// The window kernel: no shared memory and no barrier; a thread's taps are in its registers.
//   - A thread is one channel (P adjacent ones where a spec sets its shape) and window_outputs adjacent outputs on
//     the last axis, at one output of the middle axis at rank 3, walking the first axis. Adjacent threads are
//     adjacent channels, so a warp's load of one position is one run of the tensor.
//   - It keeps the inputs its taps reach in registers, decoded to FP32: (kernel - 1) * dilation + 1 rows along the
//     walk, the kernel's rows of the middle axis at rank 3, and (window_outputs - 1) * stride + (kernel - 1) *
//     dilation + 1 columns of the last axis. A step sums its outputs from them (each tap a register, so a value it
//     loaded is used by up to kernel-of-the-last-axis outputs and by every later step that reaches its row), stores
//     them, and takes in the rows the next step needs, whose loads it issued before its own sums.
//   - Those rows wait as they were loaded and are decoded where the window takes them in. Written with the decode
//     at the load (to zip 2128), the compiled BF16 kernel had the next row's loads after the step's sums, beside
//     their decodes: of the 81 loads of x in three steps of the 3x3x3 gradient kernel, none had arithmetic between
//     it and its first use, so a thread waited for a row every step with nothing left to do; held, none has fewer
//     than five FP instructions before its first use and the median has 198 (344 with ReLU). The gradient kernel so
//     written against the one written the old way, one batch item a thread (zip 2128, RTX 5090;
//     plans/Thor_Convolution_Performance_Log38): in BF16 0.92 of its time without an activation (geomean of 23
//     rows; 0.78 at 9x9) and 0.96 with ReLU; in FP32, which has no decode, 1.00 and 1.015. Where a load is first
//     used is the compiler's to choose: benchmarks/conv1d_kernel_sass.py counts the loads with nothing between
//     (ldg_uncovered).
//   - The filter's taps of its channels are in registers too. The window, the rows on their way in, the filter and
//     the sums together are at most kWindowValueLimit FP32 values a thread: larger filters have no window kernel.
//   - The step loop is written out once for every place the oldest row can be among the rows it keeps (as many
//     times as the window has rows where the stride is 1), so no value moves between registers.
//   - An input is loaded once by every thread whose window holds it: about (outputs + kernel - 1) / outputs times
//     on the last axis, and kernel times on the middle axis at rank 3.
//   - Every load is of a position of the block's own batch item, or is not made (zero): nothing outside the active
//     batch items is read, and nothing outside their outputs written.
// Measured (zip 2105): what a shape costs is its registers. The compiled kernels took 10 to 25 registers more than
// the values counted here, and a device with 64 K registers an SM keeps six blocks of 64 threads up to 170 of them:
// 3x3x3 in BF16 at seven outputs (166 registers) took half the time of eight (180, four blocks an SM). Within that,
// more outputs a thread were faster (5x5: two, four, seven outputs 1.33, 1.14, 1.00 of the time), and more channels a
// thread never were by more than a run's noise, with two to four times the registers.
//
// Groups of several channels (cg = channels_per_group input channels and m = outputs_per_group output channels a
// group, not both 1; plans/Thor_Convolution_Performance_Log69):
//
//   x [N, spatial..., C_in], filter [C_out, kernel..., cg], y [N, spatial_out..., C_out], C_in = C_out / m * cg
//
//   y[n, o..., co] = epilogue(sum over taps t... and ci < cg of
//                             filter[co, t..., ci] * x[n, o * stride - pre_padding + t * dilation, (co / m) * cg + ci])
//
// It is the window kernel, a thread of which is one output channel:
//   - its window holds the cg input channels of its group at every position (a position's cg channels are adjacent:
//     one load of up to 16 bytes, or a few), and it holds its own cg values of every tap of the filter, which are
//     adjacent too. The m threads of a group are adjacent threads and load the same positions.
//   - a thread's values are then cg times a depthwise thread's (windowValues), so it takes fewer outputs, and a
//     filter is taken in parts sooner: 3 x 3 at 4 channels a group is one kernel at 4 outputs a thread, at 8 two
//     kernels of 3 and 4 outputs, at 16 three kernels of one output.
//   - the order of a sum: one chain of fmaf for each input channel over the kernel's taps in the filter's order,
//     every chain begun by fmaf from 0 (the first channel's from the partial sum, in a part that has one), then the
//     chains added, the channels ascending. So cg chains an output run side by side, as a depthwise thread of cg
//     channels' do, where one chain over the taps and channels would be cg times as long. A part stores that sum,
//     so a filter in parts is not the bits of one kernel on any axis: a different count of runs is a different
//     order.
//   - the gradient of x is the same kernel on a spec of its own (inputGradientSpec): a group of m channels of dZ in
//     and cg channels of dX out, its filter the forward's read by input channel (filter_transposed).
//   - the gradient kernel is the same walk: a thread an output channel, Z by the forward's chains, dZ of its own
//     outputs, and channels_per_group sums a tap (dW[co, t..., ci] = sum of dZ[.., co] * x[.., the group's ci]) with
//     the bias' one, so its values grow with the group as the forward's do and its kernels are fewer outputs or
//     more parts (gradientValues, gradientParts). The finish writes an output channel's taps * channels_per_group
//     elements of dW, which are adjacent.
//   - the gradient of x at a stride is the lattice's kernel with a group's m channels of dZ in (inputGradientSpecs):
//     a part's sum is a chain an input of the group over the part's taps, each begun by fmaf from 0, the chains
//     added. Measured in zip 2211 (at inputGradientSpecs).
// Measured, the gradient kernel (dZ, dW and dBias with ReLU) and with dX the backward (zip 2198's run, compile cache
// off; plans/Thor_Convolution_Performance_Log72; cold us, BF16 and FP32; the shapes below; cuDNN's is the layer's
// whole backward):
//   - 2 a group: one kernel at 7 outputs (137 values, 168 and 178 registers) 31.6 and 50.0; with dX 48.9 and 83.5
//     for cuDNN's 711 and 1016.
//   - 4 a group: one kernel at 4 outputs (193 values, 218 and 248 registers) 46.7 and 56.1; with dX 70.8 and 90.2
//     for cuDNN's 105 and 645.
//   - 8 a group: a forward kernel of Z, dZ's kernel and two of the sums 88.0 and 114.5; with dX 126.3 and 167.9 for
//     cuDNN's 96.1 and 491. The forward is 40.0 and 54.3, which is about what Z and dZ's kernel take of it.
//   - 16 a group: two forward kernels, dZ's and three of the sums 282 and 360; with dX 394 and 507 for cuDNN's 112
//     and 383.
//   - 3 x 3 x 3 at 4 a group: 123 and 128; with dX 183 and 196 for cuDNN's 1812 and 2857.
//   - one group of 3, 8, 12 and 16 channels: 6.3 and 6.3, 22.4 and 22.9, 42.8 and 40.7, 46.6 and 49.9; with dX 8.8
//     and 8.6, 27.4 and 28.0, 54.6 and 49.8, 58.2 and 62.7 for cuDNN's 27.0 and 36.1, 28.4 and 56.3, 43.5 and 53.8,
//     29.2 and 53.5.
//   - 8 a group on 32, 64 and 128 channels, the forward: two kernels 10.1 and 10.3, 13.1 and 16.2, 22.0 and 28.6;
//     one kernel of one output 14.1 and 12.5, 24.0 and 21.1, 41.1 and 36.6 (on 8 channels, zip 2196: two kernels 5.2
//     and 5.5, one 3.8 and 4.1).
// So the backward at 8 a group in BF16 is behind cuDNN's where Z is summed again in kernels of its own, which is
// what GradientSpec::derivative_from_result is there to measure.
// Measured (zip 2194's run, RTX 5090; plans/Thor_Convolution_Performance_Log70; the forward with bias and ReLU, cold
// us, BF16 and FP32; 3 x 3 on 256 channels at 28 x 28, batch 32, beside the layer on cuDNN, whose forward is the
// convolution and then the epilogue's kernel):
//   - 2 a group: one kernel at 7 outputs a thread 17.7 and 33.9 (4 outputs 19.2 and 33.8, 6 outputs 17.2 and 34.0;
//     two kernels 21.8 and 34.1), cuDNN 360 and 375.
//   - 4 a group: one kernel at 3 outputs (128 values) 30.3 and 33.3, at 4 (148 values) 24.3 and 34.4, at 6 (188
//     values, 173 and 188 registers) 25.0 and 34.4; two kernels 28.4 and 35.6; cuDNN 38.8 and 353.
//   - 8 a group: one kernel at 1 output (176 values) 79.3 and 70.0; two kernels of 3 and 4 outputs 40.7 and 54.3;
//     three of 4 outputs 44.8 and 61.0; cuDNN 41.1 and 234.
//   - 16 a group: three kernels of 1 output 121 and 179; cuDNN 40.4 and 173.
//   - 3 x 3 x 3 at 4 a group on 128 channels at 8 x 28 x 28, batch 8: three kernels of 4 outputs 64.0 and 71.6; cuDNN
//     1398 and 1274.
//   - one group of 3, 8, 12 and 16 channels at 28 x 28: 2.1 and 2.1, 3.8 and 4.1, 12.2 and 10.1, 14.4 and 18.0;
//     cuDNN 7.0 and 6.5, 6.3 and 10.1, 7.6 and 14.6, 8.0 and 14.5.
//   - stems at stride 2: 3 x 3, 3 to 32 channels at 112 x 112, 14.7 and 17.0 for cuDNN's 12.5 and 25.5; 7 x 7, 3 to
//     64 at 224 x 224, in seven kernels 866 and 986 for cuDNN's 130 and 256 (every kernel reads and writes a partial
//     sum of y's elements, 5.3 times x's here).
//   - dX (strides of 1) within 3 % of the forward at 2, 4 and 8 a group.
// So the FP32 rows at 2 and 4 a group wait for memory (1.5 TB/s of x, the filter and y), more outputs a thread are
// faster to 188 values, and one output a thread loses to two kernels: the rule for groups (kGroupPartOutputs, and
// preferredWindow's values) is from these rows.
//
// A step's loads (ForwardSpec::load_ahead; loadAhead): a window thread takes in a row of x a step, and a step's sums
// do not read the row the next step takes in, so the text loads that row before the sums and decodes it after them:
// the load is on its way while the sums are made. Whether the compiled kernel does so is the compiler's choice. Read
// off the device code of zip 2251's kernels (RTX 5090; plans/Thor_Convolution_Performance_Log95), the instructions
// between a step's load of x and the first use of its value, BF16 at 4 a group:
//   forward, 3 taps      dense 28, 10 and 38 (a pass of three steps)   ragged 0, 0 and 0    ragged 1.40 of dense, warm
//   forward, dilation 8  dense 28, 10 or 38                            ragged 8 or 9        1.17
//   gradient, 3 taps     dense 43 to 68                                ragged 0             1.39
// On ragged rows the compiler makes a row's test a branch (it is the same for every thread of a block) and puts the
// load after it, or holds a predicated load back, in both cases beside the load's use: a thread waits there for the
// load with nothing to do. With load_ahead of 2 the text loads the row of the step after next, and a step's end
// decodes what the step before it loaded (held as it was loaded, q): a step's sums are then between a load and its
// use wherever the compiler puts the load in its step. The cost is the registers of a row of x as loaded. The rule:
// 2 on ragged rows and on dense sequences of groups of several channels at stride 1 (rank 1, where a step takes in
// one position of a thread's group), and 1 on every other dense spec, whose text is as it was.
// Measured (zip 2254's run, RTX 5090, cold; the six sequence cases at 4, 8 and 16 a group, BF16 and FP32;
// plans/Thor_Convolution_Performance_Log96):
//   - ragged rows, two steps against one, the forward, the gradient of x and the gradient kernel at three mixes of
//     lengths: 96 rows, geometric mean 0.905; 70 rows 3 % or more faster and 9 slower, all nine at 16 a group and
//     eight of them the filter of 7 taps, in two kernels, whose registers went past 128 or 170 (to 1.24). The three
//     kernels above are 0.98, 0.98 and 1.01 of their dense twins.
//   - dense rows at two steps by setting: the forward 0.90 of one step and the gradient kernel 0.93, 12 rows each,
//     0.77 to 1.03.
//   - in the listings every load but a pass's last then has a step's sums before its use (29 to 71 instructions at
//     4 a group); the last, copied to q at the loop's end, is read 4 to 23 instructions after it.
// The dense rule, from two steps by setting against one on 120 dense rows of each pass (zip 2256's run: the named
// depthwise layers, the sweeps of ranks 1 to 3; plans/Thor_Convolution_Performance_Log97), by the geometric mean of
// two steps over one, BF16 and FP32:
//   sequences of groups (6 rows each)   the forward 0.88 and 0.92 (0.77 to 1.03), the gradient kernel 0.90 and 0.95
//                                       (0.83 to 1.01); their backward as a stage runs it 0.90 (0.75 to 1.00)
//   depthwise at rank 2 (27 rows each)  0.98 and 1.00, and 0.99 and 0.98 (0.87 to 1.04)
//   groups at rank 2 (16 rows each)     1.02 and 1.00 (to 1.24), and 0.98 and 0.98 (to 1.28)
//   rank 3 (5 rows each)                the forward 1.06 and 0.99 (to 1.15), the gradient kernel 0.98 and 1.00
// Past rank 1 a step takes in a row of positions, and holding one more of them as loaded takes kernels past a step
// of registers (3 x 3 at stride 2 on 256 channels at 8 a group: 140 to 182 registers, 12 blocks an SM to 8, 1.24 of
// the time) or out of them (gradient kernels at 255 registers with 16 to 88 bytes of a thread's values in memory).
//
// Ragged rows (ForwardSpec::ragged; groups of several channels at rank 1; the owner's decisions of 17 Dec,
// plans/Thor_Convolution_Performance_Log85): the forward, and with it the gradient of x, on packed values, x [A, C_in]
// and y [A, C_out] with the device row offsets [rows + 1], as DirectConv1dSource.h's ragged kernels take them. Stride 1
// and each row keeps its length:
//
//   y[t, co] = epilogue(sum over taps k and ci < cg of
//                       filter[(co / m) * cg + ci, k * m + co % m] * x[t - pre_padding + k * dilation, (co / m) * cg + ci])
//
// where a tap outside t's row reads zero. It is the window kernel of a sequence (rank 2 with a last axis of one
// position and one tap), with the packed values as its walk:
//   - a lane is steps_per_lane consecutive values, whatever rows they are of. A thread finds the row holding its
//     lane's first value by binary search in the offsets, and takes the lane a row at a time: for each row's values
//     in the lane it loads the window as a dense lane does for its first step, with the row's ends where the
//     tensor's are, and walks them (steps and ends counted from the lane's first value: kRaggedWalkReach). So a row's first value costs it a window (the filter's reach in loads) where
//     another costs one load, nothing is read outside a row that has a value in the lane, and the cost follows the
//     active values. Rows of no values are passed over.
//   - the filter is the ragged mixing layer's own, the GEMM's layout [C_in, R * m] (element [ci, k * m + j]: tap k
//     from input channel ci to output j of its group), which is filter_transposed's order: a thread's cg * R values
//     are cg runs of R values a stride of m apart, loaded once.
//   - a filter no one thread holds is taken in parts on the walk (forwardParts), their partial sums [A, C_out] in
//     FP32, as a dense group's is (and as there not one kernel's bits: a part stores its chains added).
//   - the gradient of x is the same kernel on dZ (inputGradientSpec): the rows are x's, and the filter is read in
//     its own order from its last tap (a thread, an input channel, has its m * R values in one run).
//   - the gradient kernel (GradientSpec on such a forward; emitGradient, gradientParts) is the same walk with dY: a
//     thread stores dZ a value and keeps its sums through its lane, every row of it, so a set of sums is a lane's.
//     Its finish writes dW as the forward reads its filter: by input channel for the GEMM's layout
//     (DirectConvText::TapsOfFilter::group_inputs). Z in parts and the sums in parts as a dense group's.
// The active values, the rows and the steps a lane are launch arguments; nothing of the geometry but the walk's
// length is. Measured (RTX 5090, zip 2248; plans/Thor_Convolution_Performance_Log92; 512 channels, 3 taps, 16 rows,
// cold us): the forward on 32,768 values at 4, 8 and 16 a group 61, 64 and 116 in BF16 and 95, 95 and 128 in FP32,
// where the same kernel on the dense tensor of those elements is 53, 66 and 95 and 94, 95 and 138, and the ragged
// mixing layer's GEMM and fold 645, 389 and 337 and 892, 592 and 593; the gradient of x within 2 % of the forward
// (16 a group in BF16: 93); the gradient kernel (zip 2249) 110, 102 and 182 in BF16 and 138, 138 and 173 in FP32,
// where its dense twin is 80, 103 and 170 and 138, 147 and 178. Those are of the text that tested a row against
// its row's ends with two compares of 64 bits; since patch 2250 a thread counts from its lane's first value and the
// test is one compare of 32 bits (kRaggedWalkReach): 0.998 of the time over 96 rows by the geometric mean (zip 2251's
// run, log 94), and since patch 2252 a row is loaded two steps ahead ("A step's loads" above: 0.905).
// The ragged mixing layer's stage (DirectConv1dStage.h's, RaggedExpression::mixConv1d) runs on these kernels in place
// of its GEMMs and folds by RaggedMixConv1dDirect.h's rule.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/DirectConv1dSource.h"
#include "Utilities/Expression/KernelStitcher.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation::DirectConvNd {

using Epilogue = DirectConv1d::Epilogue;

inline constexpr uint32_t kMinRank = 2;
inline constexpr uint32_t kMaxRank = 3;
// The most threads a block has (ForwardSpec::window_block_threads).
inline constexpr uint32_t kMaxBlockThreads = 1024;
// The most taps a filter has (the product of its sizes). A filter no one thread holds is taken in window kernels of
// about 50 to 75 taps each (forwardParts), so what the taps bound is the kernels a layer stamps: 31 x 31 is 16 a
// forward.
inline constexpr uint32_t kMaxTaps = 1024;
// The most input channels a group has for a spec to be one of the kernels' (ForwardSpec::channels_per_group): a
// thread holds them at every position of its window. Its output channels are a thread each, any count (a stem's 3
// in and 64 out); the gradient of x has the two the other way round, so it exists up to this many outputs a group.
// What a layer sends the kernels is a rule of its own, by what measures well.
inline constexpr uint32_t kMaxGroupChannels = 16;
// The window kernel: the most FP32 values a thread holds (windowValues), what the rule prefers (see the measurements
// above: 142 values were 166 registers and 155 were 180), the outputs a thread takes where the rule chooses (it takes
// the count in this range that wastes the fewest of the last axis' outputs, then the larger), and a block's threads
// where the spec does not set them. Blocks, zip 2108's run: 32 threads against 64 are 0.99 of the time (geometric mean
// of 46 rows; 0.85 to 1.04), 128 are 1.01 and 256 are 1.13 in BF16 (7x7 and 3x3x3: 1.3). Small blocks let the
// launch's lanes fill the device more exactly.
inline constexpr uint32_t kWindowValueLimit = 200;
// Ragged rows (ForwardSpec::ragged): a thread counts its lane's values and its row's ends from the lane's first value,
// and tests a row against the ends in 32 bits, the ends kept within this many values of the lane's first. That is
// every row a test is of: a launch's lane is at most half of it (the launchers'), and a filter's taps with the zeros
// before a row reach under a quarter of it (validate), so a window with its parts' offsets under half.
inline constexpr uint64_t kRaggedWalkReach = 1ULL << 30;
inline constexpr uint32_t kWindowPreferredValues = 144;
inline constexpr uint32_t kWindowPreferredOutputsLow = 4;
inline constexpr uint32_t kWindowPreferredOutputsHigh = 8;
inline constexpr uint32_t kWindowMaxOutputs = 16;
// A lattice kernel (the gradient of x at a stride) takes two channels a thread where its values are then within this.
// Such a kernel writes four times what it reads at a stride of 2, and with two channels a warp's store is one run of
// 64 channels. Measured (zip 2136, RTX 5090; plans/Thor_Convolution_Performance_Log43), cold, against one channel:
// 3x3 at stride 2 (80 values, 96 registers) 0.89 and 0.94 of the time on 144 channels at 56x56 (BF16 and FP32), 0.94
// and 1.02 on 96 channels, 0.97 to 1.02 on the other two rows; 5x5 at stride 2 (136 values, 168 and 224 registers)
// 0.99 and 1.07; 3x3x3 at stride 2 (164 values) 2.0 in BF16. Four channels (160 values) were no better than two.
inline constexpr uint32_t kLatticeTwoChannelValues = 96;
inline constexpr uint32_t kWindowBlockThreads = 32;

// Window is one kernel. Parts is the window kernel several times, each over some of the filter's taps (forwardParts):
// forwardLayout and emitForward are of one kernel, so of one of its parts. A spec whose rule is Parts (preferredForm)
// is run through forwardParts like one that sets it.
enum class ForwardForm { Window, Parts };

struct ForwardSpec {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    uint64_t channels = 0;  // C_out: the output channels. Depthwise: input channels == output channels == groups
    // The input channels of a group, 1 ... kMaxGroupChannels, and its output channels; both 1: depthwise. The groups
    // are channels / outputs_per_group (which divides channels), and x has inputChannels(spec) channels. With either
    // past 1 a thread is one output channel with its group's inputs (the head's "Groups of several channels"):
    // max_packet_elements is not read, and there is no lattice.
    uint32_t channels_per_group = 1;  // cg
    uint32_t outputs_per_group = 1;   // m
    // One entry a spatial axis, outermost first: {H, W} or {D, H, W}.
    std::vector<uint64_t> input_size;
    std::vector<uint64_t> output_size;
    std::vector<uint32_t> kernel;
    std::vector<uint32_t> stride;
    std::vector<uint32_t> dilation;
    std::vector<uint32_t> pre_padding;  // zeros before the axis, 0 ... dilation * (kernel - 1)
    Epilogue epilogue;
    // The filter is read from its last tap to its first on every axis: the sums of the gradient of x
    // (inputGradientSpec).
    bool filter_flipped = false;
    // Groups of several channels: the filter is another convolution's, with this one's groups the other way round
    // (channels_per_group of its outputs to outputs_per_group of its inputs a group), read by its input channel:
    // output channel co of group g takes, for input channel ci and tap t,
    //   filter[((g * channels_per_group + ci) * taps + t) * outputs_per_group + co % outputs_per_group].
    // The gradient of x's (inputGradientSpec sets it, with filter_flipped).
    bool filter_transposed = false;
    // The window kernel writing several sums an output position (inputGradientSpecs sets it; strides and dilations of
    // 1). y's spatial size is grid, and each part writes its own elements of it: a part's output o of an axis is
    // element o * step + offset, a sum of its own taps, each one value of the window (window_tap, an index into
    // kernel with the first axis outermost) times one tap of a filter of filter_taps taps a channel (filter_tap; a
    // tap of the filter is in at most one part). A part without taps writes zeros. With groups of several channels a
    // window value is the group's channels_per_group inputs there and a tap one value of each (by filter_transposed
    // where it is set), a part's sum a chain of each, added. A thread's window is loaded once
    // for all the parts, the positions no part reads left out. output_size is the most outputs a part has on each
    // axis, (grid - offset) / step rounded up; a part with fewer leaves the last alone.
    struct Lattice {
        struct Part {
            std::vector<uint32_t> offset;
            std::vector<uint32_t> window_tap, filter_tap;
        };
        std::vector<uint64_t> grid;
        std::vector<uint32_t> step;
        uint32_t filter_taps = 0;
        std::vector<Part> parts;
    };
    std::optional<Lattice> lattice;
    // Packed ragged rows (the head's "Ragged rows"): x is [A, inputChannels] and y [A, channels], with the device row
    // offsets [rows + 1] of offsets_dtype (UINT32 or UINT64; offsets[0] is 0 and offsets[rows] the active values).
    // Groups of several channels at rank 1: two axes, the last of one position and one tap; strides and dilations of
    // the last axis 1; the walk's stride 1, any dilation, and pre_padding[0] the zeros before each row. The walk's
    // length is a launch's: input_size[0] and output_size[0] are 1 and are not read. The filter is the GEMM's layout
    // where filter_transposed is set (the ragged mixing layer's forward) and [C_out, R, cg] where it is not. No
    // lattice.
    struct Ragged {
        DataType offsets_dtype = DataType::UINT32;
    };
    std::optional<Ragged> ragged;
    // The forward also stores every output's sum as it is, before the channel operands and the epilogue, in a second
    // tensor of this dtype with y's elements in y's order: the pre-activation a training forward keeps for a backward
    // that takes an epilogue's derivative there (one whose result does not give it: GELU, Swish) and does not sum Z
    // again itself (the gradient kernels that read it: derivativeAtTheKeptSums). One more store an output and no other
    // work; of a filter's parts, the kernel that ends the filter stores it, with y. Every launch stores them: a forward
    // whose sums nothing reads runs the kernel of the spec without them (RaggedMixConv1dDirect.h; DirectConvNdStage.h).
    // On ragged rows (the ragged mixing layer's forward) and on dense ones (a DIRECT_CONVND stage's, of any rank); not
    // on a lattice, and not a gradient's forward. Whether a backward reads them: keptSumsAreRead.
    std::optional<DataType> kept_sums;
    // One kernel or parts; not set: preferredForm. Tuning: Window asks for one kernel of a filter whatever the rule
    // says (it is none where no thread holds the filter), Parts for parts of a filter one kernel holds. window_outputs
    // and window_block_threads are set with a form.
    std::optional<ForwardForm> form;
    // Tuning: the most channels a thread takes (1, 2, 4 or 8). The window kernel takes one where the rule chooses
    // its shape (preferredWindow); with window_outputs set it takes exactly what this allows.
    uint32_t max_packet_elements = 8;
    // The window kernel. Tuning: the outputs a thread takes on the last axis, 1 ... kWindowMaxOutputs; 0:
    // preferredWindow.
    uint32_t window_outputs = 0;
    // The window kernel. Tuning: a block's threads, a multiple of 32 up to kMaxBlockThreads; 0: kWindowBlockThreads.
    uint32_t window_block_threads = 0;
    // The window kernel. Tuning: how many steps before a step's sums the rows of x it takes in are loaded, 1 or 2; 0:
    // loadAhead's rule (the head's "A step's loads").
    uint32_t load_ahead = 0;
    // The window kernel as one of the kernels a forward is taken in (forwardParts sets these): part_taps taps of the
    // axis part_axis from first_part_tap, each with every tap of the other axes (0 taps: the whole filter). Its window
    // is those taps' positions and its thread holds those taps of the filter: on the first axis their rows of the
    // walk; on another every row of the walk, and of that axis the run's middle rows or columns. A kernel that does
    // not start at the axis' first tap begins every sum from the FP32 partial sum the kernel before it stored, and
    // one that does not end at its last stores its sums as they are in place of the epilogue's result. Not with a
    // lattice.
    // The order of a sum's taps. Cut on the first axis, it is the filter's order, as one kernel sums them: the same
    // bits. Cut on another, it is the parts': that axis' runs in turn, each run's taps in the filter's order. Those
    // are the same terms in another order, so not the bits of one kernel or of a cut on the first axis, and a
    // different count of runs is a different order again (a gradient's Z by its own runs is not bit for bit the
    // forward's y unless the runs are the same).
    // The gradient kernels of some taps have these as well (gradientParts): those of the sums, which have no partial
    // sum; and dZ's where Z is taken in parts, which has the filter's last taps of the axis and begins Z from the
    // partial sums.
    uint32_t first_part_tap = 0;
    uint32_t part_taps = 0;
    // The axis a part's run is of (forwardParts and gradientParts set it with part_taps).
    uint32_t part_axis = 0;
    // Tuning: the axis a filter that is taken in parts is cut on (the form of parts, the spec's or the rule's, and a
    // gradient's Z and sums); unset: the rule's. The rule, as measured (plans/Thor_Convolution_Performance_Log66): at
    // rank 3 the middle axis, whose parts keep every row of the walk and take in a row of them a step, where a part
    // of some of the first axis' taps takes in a plane; then the first axis, then the last. At rank 2 the first
    // axis, and the last where the first has no runs (a row of taps no thread holds: 1 x 71). An axis is taken where
    // its kernels' threads each take kPartOutputs outputs; where none does, the one whose threads take the most. A
    // gradient's kernels are cut on its forward's axis.
    std::optional<uint32_t> cut_axis;
    // Such a kernel takes first_part_tap at its launch, so that its source does not hold which taps are its own.
    // forwardParts, gradientParts and gradientZParts set it on the kernels of a filter that are alike (a forward's
    // parts of as many taps with the same use of the partial sums; the sums' kernels of as many taps), which are then
    // one source and one compiled kernel. A kernel like no other has its taps as constants: it has nothing to share,
    // and the forward kernels measured for the filters in two or three parts are those. Measured in one run against
    // every kernel's taps in its source and every kernel's at its launch (plans/Thor_Convolution_Performance_Log64):
    // the first's times (0.97 to 1.04 of them over a filter's forward and gradient kernels, geometric mean 1.00) with
    // a 31 x 31 filter's forward and gradient kernels compiled in 0.5 s for 3.9, and the second's without the 12 %
    // its argument cost the 5x5x5 forward.
    bool part_tap_at_launch = false;
    // form == Parts. Tuning: the kernels the forward is taken in, from 2 to the taps of the axis it is cut on; 0:
    // forwardParts' rule. window_outputs and window_block_threads are then every part's.
    uint32_t part_count = 0;
};

// A thread's shape and what follows from it.
struct ForwardLayout {
    uint32_t rank = 0;
    uint32_t packet_elements = 0;  // P: the output channels a thread takes (1 with groups of several channels)
    uint64_t channel_packets = 0;  // C / P
    uint32_t input_elements = 0;   // the input channels of a position a thread holds: P, or channels_per_group
    uint32_t warm_rows = 0;        // rows a lane loads before its first step: (the taps it takes on the first axis - 1) * dilation + 1
    uint32_t taps = 0;             // the filter's taps a thread holds
    uint32_t block_threads = 0;    // window_block_threads, or kWindowBlockThreads
    uint64_t blocks_per_lane = 0;  // the blocks of one batch item's lane: ceil(lane_threads / block_threads)
    uint32_t window_outputs = 0;   // the outputs a thread takes on the last axis
    uint32_t window_columns = 0;   // the input positions of the last axis its taps reach
    uint32_t window_values = 0;    // FP32 values a thread holds (windowValues)
    uint64_t groups = 0;           // ceil(last axis' outputs / window_outputs)
    uint64_t lane_threads = 0;     // threads of one batch item's lane: (middle axis' outputs) * groups * packets
};

struct ForwardSource {
    std::string source;
    // On ragged rows (ForwardSpec::ragged) the kernel takes the offsets after x, and in place of active_rows the
    // active values and the rows: (x, offsets, filter, operands..., y[, partial][, kept sums], unsigned long long
    // active_values, unsigned int num_rows, unsigned int steps_per_lane[, first_part_tap]).
    std::string kernel_name;
    ForwardLayout layout;  // a part's: taps and warm_rows are of the taps it takes
    uint32_t input_packet_bytes = 0;   // what x is aligned to: one load's bytes
    uint32_t output_packet_bytes = 0;
    uint32_t filter_taps = 0;     // the whole filter's taps (a lattice's filter_taps): filter holds filterElements(spec)
    uint32_t first_tap = 0;       // a part's first tap among them
    // A part's taps among the filter's (DirectConvText::TapsOfFilter): layout.taps adjacent ones from first_tap where
    // tap_run is 0 (a part on the first axis), else runs of tap_run of them, tap_period from a run's first to the next's.
    uint32_t tap_run = 0;
    uint32_t tap_period = 0;
    bool tap_at_launch = false;   // a part alike others of its filter: its launch's last argument is first_part_tap
    uint32_t first_part_tap = 0;  // the spec's (ForwardSpec::first_part_tap): what such a launch gives, which the source does not hold
    bool reads_partial = false;   // a part that does not start at the filter's first tap
    bool writes_partial = false;  // a part that does not end at the filter's last: it stores no y
    bool keeps_sums = false;      // ForwardSpec::kept_sums, in the kernel that stores y: it takes the sums' tensor after y and partial
    uint32_t kept_sums_packet_bytes = 0;  // what that tensor is aligned to: one store's bytes
};

// Throws std::invalid_argument for a spec the kernel does not have.
void validate(const ForwardSpec& spec);

// Whether the kernel of this spec (a forward, or one part of a forward in parts) reads or writes the partial sums:
// ForwardSource::reads_partial or writes_partial of emitForward(spec), without the source.
[[nodiscard]] bool holdsPartialSums(const ForwardSpec& spec);

// Whether sums a training forward kept in `kept` (ForwardSpec::kept_sums) are read by its backward in place of Z summed
// again from x and the filter: where the kept dtype keeps at least the precision of both (the owner's rule of 19 Dec
// for a stored value against a recompute: sums of BF16 kept in BF16 are read; a narrower copy, FP32 operands' sums in
// BF16, is not). False for a dtype the kernels do not take. The significand bits are counted as ExecutionPlanner.cpp
// counts them for the same rule of a materialized value.
[[nodiscard]] bool keptSumsAreRead(DataType kept, DataType input, DataType filter);

// x's channels: channels / outputs_per_group * channels_per_group (depthwise: channels).
[[nodiscard]] uint64_t inputChannels(const ForwardSpec& spec);
// The elements of the filter a spec reads: channels * taps * channels_per_group, the filter [C_out, kernel..., cg]
// (with filter_transposed the other convolution's, which is as many: inputChannels * taps * outputs_per_group; on
// a lattice the taps are the lattice's filter_taps).
[[nodiscard]] uint64_t filterElements(const ForwardSpec& spec);

// Output channels a thread takes: the largest power of two that divides C, keeps the input and output packets
// within 16 bytes and is at most max_packet_elements. 1 with groups of several channels.
[[nodiscard]] uint32_t packetElements(const ForwardSpec& spec);

// The window kernel's shape.
struct Window {
    uint32_t packet_elements = 0;
    uint32_t outputs = 0;
};
// FP32 values a thread of the window kernel holds with P channels and `outputs` outputs: the window, the rows a
// step takes in (they are loaded before the step's sums), the filter and the sums. A part's (part_taps) are of the
// taps it takes: their rows and themselves, and where it goes on from the part before, the next step's partial sums
// with the rows on their way in. With groups of several channels (P is 1) the window, the filter and the sums are
// of channels_per_group channels, and the partial sums of one.
[[nodiscard]] uint64_t windowValues(const ForwardSpec& spec, uint32_t P, uint32_t outputs);
// The shape the rule gives a window spec whose window_outputs is not set: one channel a thread, and of
// kWindowPreferredOutputsLow ... kWindowPreferredOutputsHigh outputs within kWindowPreferredValues the count that
// wastes the fewest outputs of the last axis, the larger of equals. Where kWindowPreferredOutputsLow outputs are
// past kWindowPreferredValues: the most outputs within it; where one is: the most outputs (at most
// kWindowPreferredOutputsLow) within kWindowValueLimit. A lattice kernel then takes two channels a thread where the
// channels and max_packet_elements allow them and its values at two are within kLatticeTwoChannelValues.
// A part (part_taps) has kGradientPreferredValues where a whole kernel has kWindowPreferredValues (forwardParts),
// and so has a kernel of groups of several channels (4 a group at 3 x 3: 4 outputs at 148 values where 3 are 128;
// measured, this file's head).
// Throws std::invalid_argument where one output does not fit.
[[nodiscard]] Window preferredWindow(const ForwardSpec& spec);
// What a spec whose form is not set runs on: one window kernel where a thread can hold the filter (one channel and
// one output within kWindowValueLimit), and for a part or a lattice, which are one kernel each; else window kernels
// of the filter's parts (Parts; forwardParts' rule), however few taps a part has (3 x 3 at dilation 12 is three
// kernels of three taps: measured, this file's head). A filter no cut holds (10 x 10 x 10: one tap of an axis with
// every tap of the others is more than a thread holds) has no kernel: forwardParts throws. Of the spec's geometry
// and dtypes: its form and a form's tuning are not read.
// With groups of several channels: one kernel where its threads take kGroupPartOutputs outputs (or all of the last
// axis'); else the filter's parts where every part's threads take more outputs than the one kernel's would, and
// the one kernel where they do not.
[[nodiscard]] ForwardForm preferredForm(const ForwardSpec& spec);
// The spec whose forward is the gradient of forward's x from dZ, the gradient of its sums before the epilogue:
//   dX[n, i..., c] = sum over taps t... of filter[c, t...] * dZ[n, i + pre_padding - t * dilation, c]
// Its x is dZ (forward's output size and dtype), its y is dX (forward's input size and dtype), its filter is
// forward's read flipped, and it has no epilogue; the form and the tuning are the rule's. Every stride of forward
// must be 1 (std::invalid_argument otherwise: with a stride it is not one forward, inputGradientSpecs).
// With groups of several channels a group's dX is a sum over its output channels too,
//   dX[n, i..., g * cg + ci] = sum over o < m and taps t... of
//                              filter[g * m + o, t..., ci] * dZ[n, i + pre_padding - t * dilation, g * m + o]
// which is a convolution of m input and cg output channels a group whose filter is forward's by input channel
// (filter_transposed): the spec has forward's two counts the other way round, and inputChannels(forward) channels.
// Throws std::invalid_argument too where forward's outputs a group are past kMaxGroupChannels (a stem's).
[[nodiscard]] ForwardSpec inputGradientSpec(const ForwardSpec& forward);

// The steps before its sums a window kernel loads a step's rows of x (ForwardSpec::load_ahead, or the rule where it is
// 0: 2 on ragged rows and on dense sequences of groups at stride 1, else 1; the head's "A step's loads").
[[nodiscard]] uint32_t loadAhead(const ForwardSpec& spec);
// The same for any stride: the forward kernels whose outputs together are dX, each run on dZ and the forward's
// filter into the same dX. One (inputGradientSpec's) where every stride is 1. With a stride s on an axis, the
// elements of dX there fall into s classes by their index modulo s, and element j * s + p sums only the taps t with
// (p + pre_padding - t * dilation) a multiple of s, each times dZ at j + (p + pre_padding - t * dilation) / s: a
// class is a sum over a window of dZ at stride 1 that writes every s-th element of dX, and the classes of every
// axis together (four for a stride of 2 on two axes: 1x1, 1x2, 2x1 and 2x2 taps of a 3x3 filter padded by one) are
// the parts of a ForwardSpec::Lattice over the window they share. No tap is multiplied that is not in the gradient,
// a class without a tap (a stride past the filter) is written as zeros, and dZ is read once.
// One kernel of all the classes where a thread holds their window and every tap of the filter (one output within
// kWindowValueLimit); else a kernel a class, each reading dZ. Measured (zip 2135, RTX 5090;
// plans/Thor_Convolution_Performance_Log41): a kernel a class took 1.02 to 1.09 of the forward's time on the same
// tensors where they are large in BF16, and 1.3 to 2.6 of it where the launches are what a row costs (576 channels
// at 14 x 14, 3 x 3 x 3 in eight launches) or dZ is past the L2 (FP32 at 112 x 112).
// With groups of several channels a lattice's thread is one channel of dX with its group's m channels of dZ at every
// position of the window and m values of every tap (inputGradientSpec's counts and filter_transposed; a lattice
// names its taps, so nothing is flipped), and the choice is the depthwise one: one kernel where a thread holds it.
// 3 x 3 at a stride of 2: one kernel at 2, 4 and 8 channels a group (7, 7 and 3 outputs), four at 16 (no thread holds
// the classes together); 3 x 3 x 3 at 4 a group, one kernel of 2 outputs.
//
// Measured (zip 2211, RTX 5090, cold us, BF16 / FP32; `kernels` sets either way):
//   3 x 3 at stride 2, 256 channels from 56 x 56, N 32     one kernel       a kernel a class
//     2 a group                                             47.7 /  98.5     41.0 / 86.0
//     4 a group                                             47.8 / 103.0     43.2 / 87.1
//     8 a group                                             47.9 / 103.5     53.1 / 88.4
//     16 a group                                            none             110.4 / 118.5
//   3 x 3 x 3 at stride 2, 128 channels, 4 a group, N 8     16.9 /  21.2     28.7 / 26.1
// So neither is the faster everywhere. The one kernel is the same time at 2, 4 and 8 a group and about 0.85 of the
// tensors' copy rate, as a depthwise filter's is; a kernel a class is at the copy rate on the large rows (0.85 to
// 0.90 of the one kernel, but 1.11 at 8 a group in BF16) and 1.7 and 1.2 times it at rank 3, where the tensors are
// small and the kernels eight. Patch 2210's first rule (the forward's of its kernels) took the slower at rank 3.
// Open: why the one kernel is under the copy rate, and whether a depthwise filter's is the same (log 79).
// Throws std::invalid_argument as validate does (a stem's outputs a group are past kMaxGroupChannels).
enum class StridedGradientKernels { Rule, Together, AClass };
[[nodiscard]] std::vector<ForwardSpec> inputGradientSpecs(const ForwardSpec& forward, StridedGradientKernels kernels = StridedGradientKernels::Rule);

// The values the gradient kernel's outputs rule prefers a thread within, where the forward's has
// kWindowPreferredValues. Measured (zip 2114, RTX 5090; plans/Thor_Convolution_Performance_Log34): more outputs a
// thread were the faster wherever the SM held as many blocks, and that is most of the way to the limit, since the
// kernels with an activation compiled to 12 to 51 registers more than their values. 3x3x3 with ReLU: seven outputs
// (184 values, 225 to 234 registers) took 0.67 to 0.93 of four outputs' time (139 values, 176 to 182), both at 8
// blocks an SM. 7x7 with ReLU: four outputs (191 values) 58 us where two took 79 and one 140. 198 is the most values
// the rule takes (9x9 without an activation, three outputs, 229 to 241 registers). At the rule (zip 2116; Log35): the
// 18 rows without an activation whose outputs it took from four to seven or eight (7x7, 3x3x3) ran in 0.63 to 0.98
// of four outputs' time in the same run, 0.87 by the geometric mean. 199 values (3x3x3 with ReLU at eight outputs, 248
// to 254 registers) were no faster than seven outputs: 75 us for 74 in BF16, 110 for 100 in FP32.
inline constexpr uint32_t kGradientPreferredValues = 198;

// The gradient kernel: the window kernel's walk over x once more, for what the backward needs of it.
//   - Where the epilogue has a derivative (an activation), a thread sums Z of its outputs from its window as the
//     forward does, the same bits, and takes dZ = dY * derivative(Z). Without one dZ is dY: no filter is read, nothing
//     is summed for Z, and dZ is not stored (the gradient of x reads dY).
//   - store_dz: dZ is stored, in dY's dtype, for the gradient of x (inputGradientSpec's x).
//   - filter_gradient: a thread adds dZ * x of every tap of its outputs to taps + 1 sums in its registers (the last
//     the bias', the sum of dZ), over its lane, and stores them as one set (DirectConvText::gradientSumsFinishSource:
//     scratch[(set * (taps + 1) + sum) * C + channel]); the finish kernel adds the sets in a fixed order. dW and
//     dBias are the same bits for the same launch. No atomics. The sets are scratch written and read again, 8
//     (taps + 1) bytes a thread a lane, which at 7x7 on 1024 channels was 92 MB beside 154 MB of x, dY and dZ (zip
//     2114; Log34); a thread that takes several batch items (rows_per_set, below) stores one set for them.
// A thread is one channel. Its values: the window and the rows on their way in, dY of its outputs and of the next
// step's (loaded a step ahead, as the rows are), with a derivative the filter and the sums of Z, with filter_gradient
// the taps + 1 sums; within kWindowValueLimit, the outputs by preferredWindow's rule on that count with
// kGradientPreferredValues for what it prefers. A filter whose one-output thread is past the limit is taken in parts
// (gradientParts): Z by forward kernels of the filter's earlier taps and this kernel over its last, which stores dZ;
// and the sums by this kernel over some of the filter's taps at a time.
// A step makes no load after a store and no branch among its sums. Measured before that (zip 2111, RTX 5090;
// plans/Thor_Convolution_Performance_Log33): with each output's dY loaded after the store of the one before's dZ, a
// step waited for its loads one after another (3x3 with ReLU in L2: eight outputs a thread 54 us where four took 29
// and the forward 15); with each output's terms under its own check, the kernel took 75 to 80 registers more than
// its values (7x7: 134 values, 214 registers). As it is now (zip 2114; Log34): the FP32 rows with ReLU that wait for
// memory at 1.1 to 1.5 TB/s of x, dY and dZ, and with the gradient of x ahead of cuDNN's layer backward on all 40 rows
// that have one.
struct GradientSpec {
    // The forward whose gradients these are: geometry, dtypes (dY and dZ have the output's), epilogue. Of its tuning,
    // window_outputs and window_block_threads are the gradient kernels' (and the forward kernels' of Z's parts). form:
    //   - not set, or Window: gradientParts' rule;
    //   - Parts, with a derivative: Z in window kernels of parts of the filter, part_count of them or the rule's count,
    //     whether or not one thread holds it (tuning).
    ForwardSpec forward;
    bool store_dz = true;
    bool filter_gradient = true;
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;  // written where the epilogue has a bias operand
    // The sums of some of the filter's taps are forward.part_taps taps of the axis forward.part_axis from
    // forward.first_part_tap (gradientParts sets them). Without a derivative: such a kernel sums no Z, so its window is
    // those taps' positions alone, and what it is given as dY is the dZ it sums. Its sets hold its own taps' sums and
    // the bias', and its finish writes its taps of dW; the bias' sum is written by the kernel that has the filter's
    // last tap of that axis.
    // With a derivative those fields are of dZ's kernel where Z is taken in parts (gradientParts sets them too): the
    // filter's last taps, no sums (filter_gradient false) and store_dz. Its sums of Z begin from the FP32 partial
    // sums the forward kernels of the earlier taps left (gradientZParts), the same chain of fmaf as one kernel's.
    // Tuning, for gradientParts: the kernels the sums are taken in, from 2 to the taps of the axis the filter is cut on
    // (forward.cut_axis, or the rule's), whether or not one kernel holds them (dZ, with a derivative, is then a kernel of its own);
    // 0: the rule (one kernel where a thread holds them, else kPartOutputs').
    uint32_t sum_parts = 0;
    // The derivative is taken at the forward's stored result, which the kernel is given beside dY, and no Z is summed:
    // no filter is read and no forward kernels run before it. For the epilogues whose result gives their derivative
    // (Epilogue::result_derivative: none past the bias, max(z, 0), tanh, ...); with filter_gradient (dZ alone from dY
    // and the result reads no x: an elementwise kernel, not this one). max(z, 0) differs from the derivative at Z only
    // where a positive Z is stored as 0 (a 16-bit underflow), which takes 0.
    // Where the sums are several kernels (gradientParts), with store_dz the first stores dZ and those after it sum
    // from that; without it each takes dZ from dY and the result.
    // Where a caller can give the result, derivativeFromResultByRule says whether to set this.
    // What the kernel is given need not be the result: with derivativeAtTheKeptSums' epilogue it is the forward's kept
    // sums (ForwardSpec::kept_sums, in the output's dtype as the result is), and the derivative the epilogue's own.
    bool derivative_from_result = false;
};

struct GradientSource {
    std::string source;
    std::string kernel_name;
    // As the window kernel's; window_values is the gradient kernel's count, and taps and warm_rows are of the taps
    // the kernel sums (ForwardSpec::part_taps).
    ForwardLayout layout;
    bool sums_z = false;        // the epilogue has a derivative, taken at Z: the kernel reads the filter and sums Z
    bool reads_result = false;  // the epilogue has a derivative, taken at the forward's result (derivative_from_result)
    bool stores_dz = false;     // store_dz and a derivative
    bool reads_partial = false; // dZ's kernel where Z is taken in parts: Z's sums begin from the partial sums before it
    bool bias_gradient = false; // filter_gradient, the epilogue has a bias operand, and the filter's last walk tap is the kernel's
    uint64_t sets_per_lane = 0; // sets of sums a lane's threads store: layout.lane_threads / C
    // The sums a thread stores beside the bias': its taps (layout.taps), times channels_per_group with groups of
    // several channels. A set is (sums + 1) * C floats of scratch.
    uint32_t sums = 0;
    std::string finish_source;  // empty without filter_gradient
    std::string finish_kernel_name;
    uint64_t finish_threads = 0;  // in blocks of kGradientFinishBlockThreads
    // These four are in the filter's elements of one output channel: taps, times channels_per_group with groups of
    // several channels (a tap's elements are adjacent).
    uint32_t filter_taps = 0;     // the whole filter's taps: what filter and dW hold a channel
    uint32_t first_tap = 0;       // the kernel's first tap among them
    uint32_t tap_run = 0;         // its taps among them, as ForwardSource's: what its finish writes of dW
    uint32_t tap_period = 0;
    bool tap_at_launch = false;   // a kernel alike others of its filter: its launch's last argument is first_part_tap, its finish's first_tap
    uint32_t first_part_tap = 0;  // the spec's (forward.first_part_tap): what such a launch gives, which the source does not hold
    uint32_t input_packet_bytes = 0;   // x is aligned to it; dY and dZ to output_packet_bytes
    uint32_t output_packet_bytes = 0;
};
inline constexpr uint32_t kGradientFinishBlockThreads = 256;
// The rule for how many kernels take a filter that one does not hold (gradientParts' sums, forwardParts): the fewest
// whose threads each take at least this many outputs of the last axis (or all of the axis' outputs). The one-kernel
// gradient at one and two outputs a thread took 2.4 and 1.4 times the time of four (7x7 with ReLU, zip 2114; Log34),
// more than another walk over the tensors costs. The sums alone, measured (zip 2147's run, RTX 5090; Log54; BF16 and
// FP32 us): 11x11 on 384 channels in the rule's two kernels 68 and 85, in three 82 and 101, in four 84 and 118;
// 5x5x5 on 64 channels in the rule's three 64 and 68, in two (one output a thread in the first) 113 and 98, in five
// 66 and 96; 9x9 on 384 channels, which one kernel holds, 57 and 56 in one, 57 and 74 in two, 67 and 95 in three.
// The forward's parts by the same rule: forwardParts.
inline constexpr uint32_t kPartOutputs = 4;
// The same for groups of several channels, and there also what one kernel's threads take for the filter to be one
// kernel (preferredForm). Measured (zip 2194's run; this file's head): 8 a group at 3 x 3 in two kernels of 3 and 4
// outputs a thread took 0.51 and 0.78 of one kernel's time at 1 output (BF16 and FP32), and 0.91 and 0.89 of three
// kernels' at 4 outputs; 4 a group in one kernel at 3 outputs took 1.07 and 0.94 of two kernels' at 7.
inline constexpr uint32_t kGroupPartOutputs = 3;
// The most batch items the launch rule gives a thread (DirectConvNdGradient::launchFor): a sum in a register is then of
// at most this many walks' terms. And the rounds of the device a launch has before the rule gives a thread several:
// of a launch at one lane a batch item; of one at several lanes that keeps them; and of one at several lanes that
// takes one lane for it.
inline constexpr uint32_t kGradientMaxRowsPerSet = 16;
inline constexpr uint32_t kGradientRowsMinRounds = 2;
inline constexpr uint32_t kGradientLanesMinRounds = 3;
inline constexpr uint32_t kGradientOneLaneMinRounds = 5;

// Throws std::invalid_argument for a spec gradientParts does not take: forward's own (validate), the form of parts
// without a derivative, nothing to do (no derivative and no filter_gradient), store_dz
// without a derivative, gradient dtypes that are not values, an epilogue bias_operand that names no operand, or some
// of the filter's taps (forward.part_taps) with a derivative that are not dZ's kernel of Z's last part; and
// derivative_from_result of an epilogue whose result does not give its derivative, without filter_gradient, or with
// the form of parts.
void validate(const GradientSpec& spec);
// FP32 values a thread of the gradient kernel holds with `outputs` outputs. With groups of several channels the
// window, the taps, Z's chains and the taps' sums are of channels_per_group inputs. With derivative_from_result no
// taps and no chains: the result an output in their place.
[[nodiscard]] uint64_t gradientValues(const GradientSpec& spec, uint32_t outputs);
// The kernel (kernel_name: thor_direct_convnd_window_gradient):
//   void <kernel_name>(const X* x, const F* filter, <one const E* per epilogue operand>, const Y* dy, Y* dz,
//                      float* sums, unsigned int active_rows, unsigned int steps_per_lane, unsigned int rows_per_set)
// filter and the operands are not read without a derivative, dz is not written unless stores_dz, sums not without
// filter_gradient (those may be null).
// dZ's kernel of Z's last part (reads_partial; kernel_name: thor_direct_convnd_window_dz_part) has Z's partial sums
// where the others have their sums:
//   void <kernel_name>(const X* x, const F* filter, <one const E* per epilogue operand>, const Y* dy, Y* dz,
//                      const float* partial, unsigned int active_rows, unsigned int steps_per_lane,
//                      unsigned int rows_per_set)
// partial has dz's elements, in dz's order (the forward parts' partial, emitForward), loaded a step ahead with the
// window's rows and dY. It may be dz where dz is FP32: a thread has loaded an element before it stores it.
// On ragged rows (forward.ragged; kernel_name thor_direct_convnd_ragged_gradient and ..._ragged_dz_part) each takes
// the offsets after x and, in place of its last three arguments, the active values, the rows and the steps a lane:
//   void <kernel_name>(const X* x, const O* offsets, const F* filter, <operands>, const Y* dy, Y* dz, float* sums,
//                      unsigned long long active_values, unsigned int num_rows, unsigned int steps_per_lane)
// A thread keeps its sums through its lane's rows and stores one set: blocks are lanes * layout.blocks_per_lane and
// sets lanes * sets_per_lane, with lanes the launch's of the active values.
// A kernel of the sums of some taps that is alike others of its filter (forward.part_tap_at_launch, which
// gradientParts sets; emitForward) has first_part_tap after rows_per_set, and its finish first_tap after sets
// (GradientSource::tap_at_launch; first_part_tap and first_tap are what the launches give).
// The walk is inside a loop over batch items: a thread takes its lane of
// rows_per_set (at least 1) of them one after another, the last threads of what is left of active_rows, and stores
// one set of sums for them. Its blocks are ceil(active_rows / rows_per_set) * lanes * layout.blocks_per_lane, its
// sets ceil(active_rows / rows_per_set) * lanes * sets_per_lane.
// It is one text. From zip 2125 to zip 2128 it was two, one without the loop for the launches of one item a set,
// because the walk was slower inside the loop (zip 2119: the 3x3x3 kernels 1.3 to 1.5 times as long in BF16 at one
// item). That was the loads: ten of a third step's 27 were each behind a branch the compiler kept, with the decode on
// the line after the load, and a thread waited for each in turn (Log37). With the loads held (the window kernel's
// list above) the branches are still there and the waits are not, and this text at one item a set is the faster of
// the two in BF16 and level in FP32 but for six ReLU rows at 3 to 8 % (the branches' address arithmetic; Log38).
// The finish kernel: DirectConvText::gradientSumsFinishSource's.
// Throws std::invalid_argument as validate does, for a spec that is several kernels (the form of parts), and where
// no thread holds the kernel.
[[nodiscard]] GradientSource emitGradient(const GradientSpec& spec);
// The gradient kernels a gradient is taken with, in the order they run: spec itself where one kernel's thread holds
// it all. With groups of several channels the forward's rule is each kernel's (kGroupPartOutputs, preferredForm):
// one kernel of all of it where its threads take that many outputs; else dZ and the sums apart, each one kernel
// where its threads take that many or no cut's threads take more, else in parts; and Z's runs are the forward's own
// wherever dZ's kernel holds the last of them (a grouped part stores its chains added, so that is what keeps Z the
// forward's bits on any axis). Not measured for groups yet: the rule is the forward's, by its rows.
// Else several walks over x:
//   - with a derivative, dZ first, by the kernel without sums. It needs store_dz. The window kernel where a thread
//     holds the filter (9 x 9 with an activation is 81 taps and 82 sums beside a window of ten rows; a kernel holds
//     one of them). Else Z in parts (11 x 11, 5 x 5 x 5), as forwardParts takes a forward: the window kernel of the
//     filter's last run of taps (forward.part_taps), which begins Z from the partial sums of the runs before it;
//     those are forward kernels, not in this list (gradientZParts), and run first. How many runs: the fewest whose
//     threads each take kPartOutputs outputs, the forward kernels' by forwardParts' count of a thread's values and
//     the last's by the gradient kernel's (11 x 11: two, of six and five rows of taps; 5 x 5 x 5: three). The runs
//     are of the axis the forward is cut on (ForwardSpec::cut_axis), and on another axis than the first they are
//     the forward's own wherever dZ's kernel holds the last of them, so that Z is the forward's sum bit for bit;
//   - then, with filter_gradient, the sums by kernels without a derivative, which read that dZ as their dY (the
//     epilogue's operands and its bias stay, so the sum of dZ is the bias'): one where a thread holds the filter's taps
//     and their sums, else one for each run of the taps of the axis the forward is cut on (ForwardSpec::part_taps;
//     where that axis has no runs of them, of the rule's cut over the axes), the runs as even as they come with the
//     longer first. How many: sum_parts, or the fewest whose threads each take kPartOutputs
//     outputs (11 x 11: two, of six and five rows of taps; 5 x 5 x 5: three, of two, two and one), or where none do,
//     those with the most outputs a thread.
// Each of those kernels reads x and dZ whole, so the sums of 5 x 5 x 5 are three walks.
// With derivative_from_result there is no Z and no kernel for dZ: the list is the sums' kernels by the same rule, each
// given dY and the result. With store_dz the first has the derivative and stores dZ, and the others are kernels
// without one, which sum from that; without store_dz every one has it.
// Settings (tuning): forward.form of Parts for Z (GradientSpec::forward), and sum_parts.
// Throws std::invalid_argument as validate does, and where no such kernels hold the filter (a derivative and sums
// without store_dz; a filter no cut holds).
[[nodiscard]] std::vector<GradientSpec> gradientParts(const GradientSpec& spec);
// Whether spec's gradient takes its derivative at the forward's result by rule, for a caller that can give the result
// (spec's own derivative_from_result is not read): where the epilogue's result gives its derivative, the filter's
// gradient is taken, and at Z the gradient would be more than one kernel (forward kernels of Z, or a kernel for dZ
// apart from the sums'). False where one kernel takes dZ and the sums at Z, and where the spec sets Z's parts.
// Measured (zip 2200's run, RTX 5090, compile cache off; plans/Thor_Convolution_Performance_Log73; the gradient kernel
// with ReLU at the result over at Z, cold, 124 rows of depthwise and grouped shapes in BF16 and FP32):
//   - several kernels at Z (64 rows: 9 x 9 and larger and dilated depthwise filters, 5 x 5 x 5, groups from 8 a group,
//     the 7 x 7 stem): every row faster at the result, 0.63 of the time in BF16 and 0.70 in FP32 by the geometric
//     mean (0.41 to 0.90). 9 x 9 on 384 channels 81 and 109 us for 121 and 134; 3 x 3 at 8 a group on 256
//     66 and 91 for 88 and 114; at 16 a group 117 and 182 for 284 and 362.
//   - one kernel at Z (60 rows): the result slower on 44 and faster on 10, 1.08 and 1.19 by the geometric mean (0.69 to
//     1.43): Z comes from a window the kernel loads anyway, and the result is one more tensor to read where the
//     kernel waits for memory (3 x 3 on 384 channels 49 and 99 us for 37 and 76). The faster rows are 7 x 7 in BF16
//     (the kernel takes 7 outputs a thread where at Z it takes 4) and small tensors.
//   - what the result costs: the grouped kernels without a derivative (no result read, no dZ stored) are 15 to 31 us
//     under the kernels at the result on the 256-channel rows of 2 to 8 a group, and within 1.5 us on one group of 3
//     to 16 channels.
[[nodiscard]] bool derivativeFromResultByRule(const GradientSpec& spec);
// An epilogue whose derivative at the pre-activation is the one its result gives (Epilogue::result_derivative), taken
// at the result the kernel sums again in place of a stored one: for a backward whose derivative is by definition the
// result's (a ragged mixing stage's, RaggedMixConv1dDirect.h) where its kernels take it at Z. The two are one
// function for every epilogue whose result gives its derivative but max(z, 0), whose own derivative splits a tie
// (0.5 at z == 0) where the result's is 0; with this it is 0 there at Z as well. What stays different from a stored
// result is a positive value that a 16-bit store rounds to 0, which this takes as positive. An epilogue without a
// derivative or without a result's is returned as it is.
[[nodiscard]] Epilogue derivativeAtZAsTheResults(Epilogue epilogue);
// An epilogue for the gradient kernels that read a stored value beside dY (GradientSpec::derivative_from_result)
// where that value is the forward's kept sums (ForwardSpec::kept_sums) and not its result: what such a kernel takes as
// the result's derivative (result_derivative and its statements, over "{y}") is the epilogue's own derivative at the
// sums it reads ("{acc}" there). For the epilogues whose result does not give their derivative (GELU, Swish, ...), so
// that a backward given the sums a training forward kept reads them where derivativeFromResultByRule says a stored
// value is read, in the same kernels, and sums no Z again. The derivative at Z, for the kernels that sum it, is as it
// was. What differs from Z summed again is the sums' rounding to the output's dtype where that is 16 bits. An epilogue
// without a derivative is returned as it is.
[[nodiscard]] Epilogue derivativeAtTheKeptSums(Epilogue epilogue);
// The forward kernels that run before gradientParts(spec)'s first and leave it the partial sums of Z: window kernels
// of the filter's runs of taps but the last, in their order (emitForward's parts; each stores its sums and applies no
// epilogue; a thread is one channel, as the gradient kernel's is). Empty where Z is one kernel's (or there is none:
// no derivative, or derivative_from_result) and for a spec that is itself one of gradientParts' kernels. The partial sums are a float for every
// element of dZ: in dZ where it is FP32, else in a buffer. Throws as gradientParts does.
[[nodiscard]] std::vector<ForwardSpec> gradientZParts(const GradientSpec& spec);

// The kernels a forward is taken with, in the order they run: spec itself for one kernel (form == Window, the
// spec's or the rule's; a part; a lattice). For form == Parts, the spec's or the rule's
// (preferredForm), window kernels of runs of the taps of the axis the filter is cut on (ForwardSpec::cut_axis: the
// spec's, or the rule's; ForwardSpec::part_taps), the runs as even as they come with the longer first: part_count
// of them, or the fewest whose threads each take kPartOutputs outputs, or where none do, those with the most
// outputs a thread. A part's outputs a thread, where window_outputs does not set them, are preferredWindow's rule
// within kGradientPreferredValues. 11 x 11 is two kernels, of six and five rows of taps and seven outputs a thread
// at 28 wide; 5 x 5 x 5 three, of two, two and one of its middle axis' taps (the count below was measured with the
// first axis' planes). Measured (zip 2154's run, RTX 5090; Log56; cold us, BF16
// and FP32): 11x11 on 384 channels in the rule's two kernels 66 and 80, in three 68 and 94; at four outputs a thread
// in place of the rule's seven 71 and 79; 5x5x5 on 64 channels in the rule's three 47 and 59, in five 54 and 76.
// Every kernel reads x whole, and all but the first read, all but the last write, an FP32 sum for every element of
// y: in y itself where y is FP32, else in a buffer of that many floats.
// Throws std::invalid_argument as validate does, and for form == Parts where no cut holds the filter (cut_axis'
// where it is set): no thread holds one tap of the axis with every tap of the others.
[[nodiscard]] std::vector<ForwardSpec> forwardParts(const ForwardSpec& spec);

// The layout of spec's kernel (the rule's shape, or the one it sets). Throws std::invalid_argument where a thread
// holds more than kWindowValueLimit values (a set shape, or a filter no thread holds), and for a forward in parts,
// the spec's form or the rule's (the layouts are its parts').
[[nodiscard]] ForwardLayout forwardLayout(const ForwardSpec& spec);

// The kernel (kernel_name: thor_direct_convnd_window_forward):
//   void <kernel_name>(const X* x, const F* filter, <one const E* per epilogue operand>, Y* y,
//                      unsigned int active_rows, unsigned int steps_per_lane)
// launched on active_rows * ceil(output_size[0] / steps_per_lane) * layout.blocks_per_lane blocks of
// layout.block_threads threads. x and y aligned to their packets.
// A part (part_taps set; kernel_name: thor_direct_convnd_window_part) has the partial sums after y:
//   void <kernel_name>(const X* x, const F* filter, <one const E* per epilogue operand>, Y* y, float* partial,
//                      unsigned int active_rows, unsigned int steps_per_lane)
// partial has y's elements, in y's order. A part that reads_partial loads its outputs' sums from it (a step ahead,
// with the window's rows); one that writes_partial stores them there and does not touch y or read the operands; the
// last stores y. partial may be y where y is FP32: a thread has loaded an element before it stores it.
// With part_tap_at_launch the part has `unsigned int first_part_tap` after steps_per_lane, and its source is of how
// many taps it takes and of its use of the partial sums, not of which taps. forwardParts sets that on the parts of a
// filter that are alike, which are then one source and one compiled kernel (ForwardSource::first_part_tap is what
// each one's launch gives); so are a gradient's kernels of the sums of as many taps and their finishes
// (gradientParts), and Z's forward kernels where they are the forward's own. A part like no other keeps its taps as
// constants. A 31 x 31 layer's 80 kernels for training (16 forward, 15 of Z, dZ's, 16 of the sums and their
// finishes, 16 of dX) are 11 sources, a 21 x 21 layer's 35 are 10. Measured (RTX 5090, BF16;
// plans/Thor_Convolution_Performance_Log62 and Log63): with a source a part (65 and 29) those layers took 12.0 and
// 6.2 s to place for training, and with 11 and 10 sources 0.72 and 0.82 s. That run (patch 2163's) had the argument
// on every part, and its 5x5x5 forward, three kernels that share nothing, took 57.6 us where the constants' kernels
// had taken 51.5: so the argument is only where it shares a kernel.
// Throws std::invalid_argument for a forward in parts, the spec's form or the rule's: that is several kernels
// (forwardParts).
[[nodiscard]] ForwardSource emitForward(const ForwardSpec& spec);

// The forward for the kernel stitcher (KernelStitcher.h): the kernel emitForward gives, whose stores, and the places
// before a step's sums, before the walk and after it, other kernels may join. Its ports are x (its window: no
// elementwise input), filter, the epilogue's channel operands e0, e1, ... and the elementwise output y, each of a
// tensor of the same name; the caller renames the tensors. `rows`: the batch items the tensors hold.
// Its loop has its own launch rule (DirectConvNdForward::fusable has both).
struct FusableForward {
    KernelStitcher::KernelSource kernel;
    ForwardLayout layout;
};
[[nodiscard]] FusableForward emitFusableForward(const ForwardSpec& spec, uint64_t rows);
// Whether the forward has that form: dense rows, one kernel for the whole filter, no lattice and no kept sums.
[[nodiscard]] bool isFusableForward(const ForwardSpec& spec);

}  // namespace ThorImplementation::DirectConvNd
