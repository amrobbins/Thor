#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"

namespace ThorImplementation {

/**
 * How TAKE_ALONG_AXIS's gradient reads its tensors. The gradient and the indices are [outer, index_count, inner] and the
 * result, the gathered input's gradient, is [outer, source_length, inner]: the gather axis with everything before it
 * folded into outer and everything after it into inner.
 */
struct TakeAlongAxisBackwardGeometry {
    uint64_t outer = 0;
    uint64_t index_count = 0;    // J: the indices' length on the gather axis
    uint64_t source_length = 0;  // K: the gathered input's length on the gather axis
    uint64_t inner = 0;
    uint64_t output_numel = 0;  // outer * source_length * inner
};

/** indices_dims with a gather axis inside them (not UINT64_MAX: the caller resolves "last"), and a non-zero source_length. */
[[nodiscard]] TakeAlongAxisBackwardGeometry takeAlongAxisBackwardGeometry(const std::vector<uint64_t>& indices_dims,
                                                                          uint64_t axis,
                                                                          uint64_t source_length);

/**
 * The three ways the gradient is computed. All give the same bits for the same arguments.
 * - Compare: one launch. Each thread owns 16 bytes of the result and compares its elements' k with the index_count
 *   indices of their fibers. A fiber (one (o, i), along the gather axis) costs source_length * index_count compares:
 *   right for short index axes (top-k of a few, beams, a label pick).
 * - FiberWalk: the result is zeroed, then each thread owns one fiber and walks its index_count entries in j order,
 *   adding each gradient to the sum of the element its index names. No two threads share an element, so there are no
 *   atomics and the sums are in j order. A fiber costs source_length + index_count, however its indices repeat: right
 *   for long index axes.
 *   - An FP32 result is summed in place: two launches, no scratch.
 *   - A narrower result cannot hold an FP32 running sum, so the sums are kept in scratch (FP32, one per entry of the
 *     indices) and a third launch stores each, converted once. While it runs, an element holds the number of its
 *     first entry, so the index axis must fit the element: at most 65535 entries for FP16 / BF16 and 255 for FP8.
 *   Each step of the walk reads, adds to and stores an element of the result somewhere in its fiber.
 * - BlockSums: the fiber walk with those elements in a block's shared memory. One launch, in which a block of 128
 *   threads owns as many consecutive fibers as have their FP32 sums fit 48 KB of shared memory (12288 /
 *   source_length of them, at most 128), walks each in one thread, and then stores all their sums, converted once.
 *   Nothing is zeroed first, there is no scratch, and the index axis may be any length for any result type. Needs
 *   source_length <= 12288; the fewer fibers fit a block, the fewer walk at once. The launch asks the driver to give
 *   the kernel as much shared memory a multiprocessor as the device has, so that as many blocks as can be are on one
 *   at once.
 *   - A last-axis gather (inner == 1): a fiber's elements are consecutive in the result, so a block's are, and
 *     outside the block the memory is only read and written in order: four entries a load, 16-byte stores.
 *   - Any other axis (inner > 1): a block's fibers are consecutive inner positions of one outer position, so its
 *     part of the result is rows of that many elements, inner apart, and each of its entries is a load of its own
 *     (a warp's are consecutive). With an inner of at least a 64-byte line of the result (16 FP32, 32 FP16 / BF16
 *     or 64 FP8 elements) a block's rows are whole lines: the fibers that fit rounded down to lines, or, where fewer
 *     than a line fit (source_length over 768 for FP32, 384 for FP16 / BF16, 192 for FP8), a line of fibers and
 *     only as many of their elements as fit, the launch in tiles along the gather axis and each tile's blocks
 *     reading all the entries. Its time does not depend on how the indices are spread.
 */
enum class TakeAlongAxisBackwardPath { Compare, FiberWalk, BlockSums };

/**
 * The path launchTakeAlongAxisBackward takes. Compare unless both of these hold:
 * - index_count >= 4, source_length >= 64 and index_count * source_length >= 512;
 * - output_numel >= 2^20, or output_numel >= 2^16 with index_count * source_length >= 2^14.
 * Then BlockSums
 * - for a last-axis gather with source_length <= 12288 (a block holds a fiber or more);
 * - for a gather along another axis whose inner is at least a 64-byte line of the result, in at most 32 tiles: any
 *   source_length up to 12288 for FP32 and FP16 / BF16, 6144 for FP8;
 * - for one whose inner is shorter than a line, where a block owns at least 2 fibers and 512 elements, in rows
 *   that are whole 16-byte stores or the whole inner;
 * otherwise FiberWalk if the result is FP32 or index_count fits its elements (above), else Compare.
 *
 * Measured on an RTX 5090 (the census's paired rows, 2026-12-08, logs 93 and 95): against Compare the walk wins by
 * 1.2x at each of the first bounds and by more past them, and by 1.4x to 1.6x on results of 2^16 and 2^18 elements
 * whose fibers are 256 long with 64 indices; on smaller results with shorter fibers the two are within a microsecond.
 * BlockSums against the FiberWalk, from the sixth and seventh censuses' _block rows (2026-12-09, logs 100 and 101):
 * ahead on every last-axis shape measured. By 1.3x to 2.1x with source_length up to 512; by 1.1x (FP32) and 2.6x
 * (BF16) at 1024 with 8192 fibers of 1024 indices; by 1.2x to 1.3x at 2048 and 4096 on results of 2^22 and 2^23
 * elements, and by 3.0x at 2048 on one of 2^25, where the walk's element accesses no longer stay in the device's
 * cache. And from the eighteenth (2026-12-09, log 112), FP32: [2048, 6144], 2 fibers a block, by 64: 1.2x; by
 * 1024: 1.75x. [1024, 8192] and [1024, 12288], one a block, by 64: 1.4x and 1.3x. And from the nineteenth
 * (2026-12-10, log 113), one a block by 1024: [1024, 8192]: 2.1x. [1024, 12288]: 1.8x. [4096, 12288], a result past
 * the device's cache: 2.3x.
 * Along a middle axis (inner 512), from the twelfth census (2026-12-09, log 106): BlockSums ahead of the FiberWalk
 * on every shape, whether each fiber has its own indices or every inner position of an outer position shares them
 * (the walk's best case). BF16 [64, 256, 512] by 32: 3.6x and 2.1x; by 8: 1.5x. BF16 [512, 256, 512] by 32, a
 * result past the device's cache: 9.9x. BF16 [128, 819, 512] by 64, in 3 tiles: 7.2x and 1.3x. FP32 [64, 819, 512]
 * by 64, in 2 tiles: 2.8x. And from the thirteenth (log 107), all BF16: [8, 256, 512] by 32, a result of 2^20
 * elements: 3.9x. [32, 2048, 512] by 64, in 6 tiles: 2.0x and 1.4x. [16, 4096, 512] by 64, in 11 tiles: 1.8x.
 * [2048, 256, 16] by 32, an inner shorter than a line: 3.7x. And from the fourteenth (log 108), all BF16: by 1024
 * indices, where a launch in tiles walks every entry once a tile, [32, 2048, 512] in 6 tiles: 2.9x and 1.6x;
 * [16, 4096, 512] in 11 tiles: 3.1x and 2.0x. [4096, 256, 8] by 32, an inner of 8: 3.1x. [1024, 819, 24] by 64, 8
 * fibers a block of an inner of 24: 2.5x. And from the fifteenth (log 109), BF16 by 64 and 32: [8, 8192, 512] in
 * 22 tiles: 1.3x (with a grid that log 109 found slower; see the kernel). [8192, 256, 4], an inner of 4: 1.6x. And
 * from the sixteenth (log 110), BF16: [8, 8192, 512] by 64 in 22 tiles: 1.6x. [4, 12288, 512] by 64 in 32 tiles:
 * 1.6x. [16384, 256, 2] by 32, an inner of 2: 1.15x. And from the seventeenth (log 111), BF16, many indices in
 * many tiles: [8, 8192, 512] in 22 tiles by 256: 2.2x; by 1024: 2.6x and 2.0x. [4, 12288, 512] in 32 tiles by 1024,
 * shared: 2.4x. Not measured, and with the walk: an FP8 result in more than 32 tiles; blocks that would be stored
 * an element at a time on an inner shorter than a line.
 */
[[nodiscard]] TakeAlongAxisBackwardPath chooseTakeAlongAxisBackwardPath(const TakeAlongAxisBackwardGeometry& geometry,
                                                                       DataType grad_source_dtype);

/**
 * The bytes of scratch launchTakeAlongAxisBackward needs for these arguments: 4 for each entry of the indices when
 * it takes the FiberWalk into a result narrower than FP32, else 0 (Compare and BlockSums need none). Ask where the
 * launch will run: a detail::ScopedTakeAlongAxisBackwardPath changes the answer.
 */
[[nodiscard]] uint64_t takeAlongAxisBackwardScratchBytes(const TakeAlongAxisBackwardGeometry& geometry, DataType grad_source_dtype);

/**
 * TAKE_ALONG_AXIS's gradient with respect to its input:
 *
 *     grad_source[o, k, i] = the sum, in j order, of grad[o, j, i] over the j with indices[o, j, i] == k
 *
 * in FP32 from +0, so an element no index names is +0 and repeated indices add in the same order on every run (no
 * atomics). An index of source_length or more, which the forward reads as 0, adds nothing. Nothing need be zeroed
 * first and every element of grad_source is written.
 *
 * grad is FP32 / FP16 / BF16 / FP8; grad_source is one of those too, not necessarily the same; indices are UINT32 or
 * UINT64. The path is chooseTakeAlongAxisBackwardPath's. grad_source does not overlap grad or indices, and need not
 * be on a 16-byte boundary (it is zeroed, or stored, an element at a time then).
 *
 * scratch is takeAlongAxisBackwardScratchBytes bytes on a 4-byte boundary, overlapping nothing; it is written and
 * need not be kept. It may be null when that is 0.
 *
 * On a last-axis gather a FiberWalk reads four entries a load when grad, indices and scratch each start on a 16-byte
 * boundary, and BlockSums (32 entries loaded together, 16 of 64-bit indices) when grad and indices do (Thor's
 * tensors and stage scratch do); one at a time otherwise. Entries read four a load into FP32 sums (BlockSums', or an
 * FP32 result's on the FiberWalk) are also added four at a time: their elements read together, repeats among the
 * four resolved in order, and stored together.
 */
void launchTakeAlongAxisBackward(const void* grad,
                                 DataType grad_dtype,
                                 const void* indices,
                                 DataType index_dtype,
                                 void* grad_source,
                                 DataType grad_source_dtype,
                                 const TakeAlongAxisBackwardGeometry& geometry,
                                 void* scratch,
                                 cudaStream_t stream);

/**
 * How launchTakeAlongAxisBackward launches for a set of arguments, and its kernel's compiled attributes. On the
 * FiberWalk path the grid, the block and the attributes are the walk's (one thread a fiber, in blocks of 32 to 256
 * threads: smaller for fewer fibers, to spread them over the device); zero_fill_grid_x is the grid of the
 * launch that zeroes the result before it, which elements_per_thread and packet_stores describe; and finish_grid_x is
 * the grid of the launch that stores a narrower result's sums after it (0 for an FP32 result).
 * On the BlockSums path they are its one launch's: blocks of 128 threads, each owning block_fibers fibers with
 * dynamic_shared_bytes of shared memory for their sums; elements_per_thread and packet_stores describe its stores;
 * blocks_per_multiprocessor is how many such blocks the occupancy calculation puts on a multiprocessor at once, with
 * all the shared memory the device has (the launch asks for that; what the driver gives is not reported anywhere).
 * Along an axis that is not the last, grid_x is the blocks of block_fibers inner positions over every outer position,
 * and tiles, the grid's second axis, the blocks of block_rows elements of the gather axis that each of those is in
 * (1, and block_rows the whole source_length, where a line of whole fibers fits a block).
 */
struct TakeAlongAxisBackwardLaunchReport {
    TakeAlongAxisBackwardPath path = TakeAlongAxisBackwardPath::Compare;
    uint32_t grid_x = 0;
    uint32_t tiles = 1;                // BlockSums along an axis that is not the last: the grid's second axis
    uint32_t block_x = 0;
    uint32_t zero_fill_grid_x = 0;     // FiberWalk only
    uint32_t finish_grid_x = 0;        // FiberWalk into a result narrower than FP32 only
    uint32_t block_fibers = 0;         // BlockSums only: the fibers a block owns
    uint32_t block_rows = 0;           // BlockSums only: the elements of each of those fibers a block owns
    uint64_t scratch_bytes = 0;        // takeAlongAxisBackwardScratchBytes
    uint32_t elements_per_thread = 0;  // result elements a storing thread owns: 16 bytes of them
    bool narrow_positions = false;     // the thread's placement is 32-bit (Compare and FiberWalk only)
    bool packet_stores = false;        // grad_source is on a 16-byte boundary: 16-byte stores
    bool packet_entries = false;       // FiberWalk or BlockSums on a last-axis gather: a thread reads four entries a load
    int registers_per_thread = 0;
    int local_bytes_per_thread = 0;
    int static_shared_bytes = 0;
    int dynamic_shared_bytes = 0;      // BlockSums only: block_fibers * block_rows FP32 sums
    int blocks_per_multiprocessor = 0; // BlockSums only: resident blocks a multiprocessor, by the occupancy calculation
};

/**
 * What launchTakeAlongAxisBackward would launch for these arguments (the data pointers other than grad_source, whose
 * alignment decides the stores, do not matter); nothing is launched. For benchmarks (the fused-kernel census) and
 * diagnostics. Refuses what the launch refuses.
 */
[[nodiscard]] TakeAlongAxisBackwardLaunchReport describeTakeAlongAxisBackwardLaunch(DataType grad_dtype,
                                                                                   DataType index_dtype,
                                                                                   const void* grad_source,
                                                                                   DataType grad_source_dtype,
                                                                                   const TakeAlongAxisBackwardGeometry& geometry);

namespace detail {

/**
 * Makes launchTakeAlongAxisBackward, describeTakeAlongAxisBackwardLaunch and takeAlongAxisBackwardScratchBytes take
 * this path whatever chooseTakeAlongAxisBackwardPath says, in every thread, until the scope ends. Every path is
 * correct wherever it can run: BlockSums where it cannot (source_length over 12288) is the FiberWalk, and a FiberWalk
 * whose index axis does not fit a narrow result's elements is Compare (the report says which ran). For tests, and
 * for the census rows that time the paths on one shape. Not nested.
 */
class ScopedTakeAlongAxisBackwardPath {
   public:
    explicit ScopedTakeAlongAxisBackwardPath(TakeAlongAxisBackwardPath path);
    ~ScopedTakeAlongAxisBackwardPath();
    ScopedTakeAlongAxisBackwardPath(const ScopedTakeAlongAxisBackwardPath&) = delete;
    ScopedTakeAlongAxisBackwardPath& operator=(const ScopedTakeAlongAxisBackwardPath&) = delete;
};

/**
 * The same launch with each thread's position decoded in 64 bits, as a gradient of more than 2^32 elements needs, on a
 * gradient of any size. For tests: the public launch takes 32 bits wherever they fit.
 */
void launchTakeAlongAxisBackwardWithWidePositionsForTests(const void* grad,
                                                          DataType grad_dtype,
                                                          const void* indices,
                                                          DataType index_dtype,
                                                          void* grad_source,
                                                          DataType grad_source_dtype,
                                                          const TakeAlongAxisBackwardGeometry& geometry,
                                                          void* scratch,
                                                          cudaStream_t stream);

}  // namespace detail

}  // namespace ThorImplementation
