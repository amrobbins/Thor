# Thor fused-kernel census

`thor_fused_kernel_census` is the cache-controlled benchmark used to audit Thor's production fused-expression kernels before changing dispatch or code generation.

## Build and run

Build the Release target:

```bash
cmake --build build-release --target thor_fused_kernel_census
```

Run the full census:

```bash
./build-release/thor_fused_kernel_census | tee fused-kernel-census.csv
```

Useful focused runs:

```bash
./build-release/thor_fused_kernel_census --family=ragged
./build-release/thor_fused_kernel_census --family=ragged_broadcast
./build-release/thor_fused_kernel_census --family=ragged_mixed
./build-release/thor_fused_kernel_census --family=ragged_fp32_compute
./build-release/thor_fused_kernel_census --family=broadcast
./build-release/thor_fused_kernel_census --family=mixed
./build-release/thor_fused_kernel_census --family=indexed
./build-release/thor_fused_kernel_census --family=take_along_axis_backward
./build-release/thor_fused_kernel_census --family=dense_transcendental
./build-release/thor_fused_kernel_census --case=product_bf16
./build-release/thor_fused_kernel_census --list-cases
```

The default cache-control target is 8x device L2. `--l2-multiple=N`, `--max-rotation-slots=N`, `--warmup-rounds=N`, and `--samples=N` are available for diagnostics, but final comparisons should use the defaults unless there is a specific reason to change them.

## Cache methodology

Each case owns a rotating pool of independently allocated and independently stamped input/output tensors. The pool is sized so that the **reuse distance** before any slot is revisited -- the bytes touched by the other slots in between -- reaches at least 8x L2. The current slot itself is not counted toward that reuse distance.

Each timing event surrounds exactly **one** production fused-kernel launch. The benchmark advances to the next allocation slot between samples, rather than timing a long train of launches and averaging it; this avoids folding host submission gaps into the measured GPU duration.

For small cases, creating enough stamped slots can become unreasonable. The default rotation is capped at 64 slots. If the reuse distance is still smaller than the requested L2 multiple, the benchmark performs a separate device-read pass over an 8x-L2 eviction buffer and synchronizes **before** recording each timing event. The eviction kernel warp-reduces every lane's loaded data into an observable sink so the compiler cannot discard most of the intended reads. Cache eviction is never included in target duration.

This controls accidental **inter-launch** cache residency without defeating legitimate **intra-kernel** cache reuse. In particular, broadcast operands are allowed to remain hot while one fused kernel is executing.

## Byte metrics

The CSV intentionally reports more than one bandwidth metric:

- `effective_bytes` / `effective_gb_s`: one root payload read per output element plus the output write. This preserves the familiar logical/effective interpretation. Broadcast operands are therefore charged once per output element even when one small operand is legitimately reused from cache.
- `compulsory_bytes` / `compulsory_gb_s`: unique target tensor bytes that can be touched once per launch, including the output write and structural metadata that the kernel actually reads. This is the useful lower-bound traffic metric for broadcast cases.
- `model_logical_bytes`: Thor's existing authored logical-work accounting. It is included as a separate model-level diagnostic and should not be interpreted as physical DRAM traffic.

A broadcast case can legitimately report `effective_gb_s` above physical DRAM bandwidth. `compulsory_gb_s` and the cache-control mode make that result interpretable rather than treating the logical number as measured DRAM traffic.

## Dispatch/vectorization metadata

Each row records the actual compiled fused stage:

- `launch_kind`
- `selected_path`
- `explicit_compute_dtype` (`resolved` unless the census deliberately forces a root arithmetic dtype)
- `expected_elements_per_thread` for targeted ordained-path cases
- `elements_per_thread`
- `packet_scalars`
- `input_packet_bytes`
- `output_packet_bytes`
- `max_packet_bytes`
- launch grid/block dimensions
- `registers_per_thread`, `local_bytes_per_thread`, and `static_shared_bytes` queried from the compiled CUDA function
- `device_runtime_extent`
- `runtime_extent_source`
- `pool_touched_bytes` and `reuse_distance_bytes` (plus their L2 ratios), so the cache-control claim is visible in every row

For normal flat kernels, `packet_scalars == elements_per_thread`. For fused tiled transpose, `packet_scalars` reports the tiled-transpose pack width instead.

`input_packet_bytes` is the nominal contiguous value span implied by that packet width for each non-metadata input dtype. It is deliberately described as *nominal*: broadcast operands may load one value and reuse it across a packet, while indexed operands may still issue scalar/indexed loads. `output_packet_bytes` is a direct measure of the output value span owned by one packet/thread.

This means the census should make regressions such as these obvious:

```text
BF16 dense flat:              packet_scalars=8  -> output_packet_bytes=16
FP32 dense flat:              packet_scalars=4  -> output_packet_bytes=16
BF16->FP32 mixed flat:        packet_scalars=4  -> BF16 input span=8, FP32 output=16
```

### Explicit FP32-compute ragged family

`--family=ragged_fp32_compute` is the focused benchmark for the production hole where low-precision storage is promoted to FP32 for arithmetic. Its portable sm89/sm120 packet rule is deliberately storage-based:

```text
BF16/FP16 storage -> BF16/FP16 storage, FP32 compute:
    8 logical elements/thread
    <=16 B per materialized tensor/thread

Any FP32 storage input or output, FP32 compute:
    4 logical elements/thread
    <=16 B per materialized tensor/thread
```

The family includes product-scale unary cases for BF16 and FP16 in both directions across an FP32 storage boundary, product-scale two-input and deeper low-precision-storage cases, medium and launch-limited controls, and partial-tail controls. Targeted rows set `expected_elements_per_thread`; the census aborts before timing if production dispatch does not match that ordained width. `max_packet_bytes` should remain `16` for these ordinary portable cases.

A useful focused run is:

```bash
./build-release/thor_fused_kernel_census --family=ragged_fp32_compute | tee ragged-fp32-compute-census.csv
```
BF16 broadcast, row width % 8 == 0:  packet_scalars=8 -> output_packet_bytes=16
FP32 / BF16+FP32 broadcast, width % 4 == 0: packet_scalars=4 -> FP32 span=16
BF16 broadcast, awkward width: packet_scalars=2  -> output_packet_bytes=4
BF16 packed ragged aligned:   packet_scalars=8  -> output_packet_bytes=16
BF16 ragged broadcast aligned: packet_scalars=8 -> output_packet_bytes=16
BF16 ragged broadcast awkward: packet_scalars=1 -> output_packet_bytes=2
BF16/FP32 ragged mixed flat:   packet_scalars=4  -> BF16 span=8, FP32 span=16
BF16 storage + FP32 compute:    packet_scalars=8  -> BF16 input/output span=16
BF16 storage -> FP32 storage with FP32 compute: packet_scalars=4 -> BF16 span=8, FP32 span=16
BF16/FP32 ragged broadcast:    packet_scalars=4  -> BF16 span=8, FP32 span=16
Forward `STRIDED_VIEW` is compiled as a runtime storage alias, not retained as an indexed fused node.
Its reported packet width therefore reflects the ordinary flat/specialized-broadcast kernel selected for the alias layout.
Genuinely index-aware controls such as `TAKE_ALONG_AXIS` remain labeled as indexed gathers.
Indexed gather/awkward view:    packet_scalars=1  -> scalar fallback
```

Those are observations to verify from the current compiler, not benchmark hard-coded expectations. Future optimizations should change the emitted metadata naturally.

## Census coverage

The default suite covers:

- homogeneous BF16, FP16, and FP32 flat unary, binary, and deeper fused trees;
- a compute-bound packed (vector2) chain of exp, ln, sqrt, exp2, log2, exp10, log10 and tanh in FP16 and BF16 compute, which the packed lane form computes per lane in FP32 (`--family=dense_transcendental`);
- aligned and awkward-tail dense shapes;
- BF16/FP32 mixed storage/output combinations;
- row, column, outer, and scalar-tensor broadcasts;
- mixed-dtype broadcast;
- packed device-runtime-extent ragged valuewise kernels, including homogeneous and mixed dtype;
- mixed ragged packetization controls at small, medium, awkward, and product-transformer scales;
- explicit FP32-compute ragged controls proving that BF16/FP16 storage still owns vector8 packets when both sides remain low precision, while any FP32 storage boundary uses vector4; the product-scale matrix covers BF16/FP16 -> same dtype, BF16/FP16 -> FP32, and FP32 -> BF16/FP16;
- exact product-transformer scale `T = 128 * 819 = 104832` at widths 80, 128, 256, 384, and 512;
- ragged broadcast at those product-transformer widths, including explicit BF16/FP16-storage + FP32-compute aligned cases and BF16/FP32 mixed row/scalar/output-dtype variants;
- non-transformer ragged-broadcast sweeps at `T = 512`, `8192`, and `16385`, including packet-aligned widths 8, 24, 64, 80, 96, 128, and 192;
- explicit row-boundary rejection cases at widths 7, 15, 79, 81, 127, and 129 where `T = 8192` makes total numel divisible by 8 even though one ragged value is not packet aligned;
- scalar-broadcast controls at small, medium, and odd-`T` ragged extents, plus medium-`T` per-row scalar and two-broadcast-operand patterns;
- representative non-transformer FP16 aligned, scalar-broadcast, and awkward-width cases alongside the broader BF16 sweep;
- small, medium, awkward, and product-scale packed-ragged shapes;
- index-aware forward strided views whose innermost physical span is contiguous, including BF16/FP16/FP32, first-half and second-half views, product-scale and medium-scale shapes;
- exact ragged-transformer SwiGLU-style sibling views over `[T,2H]` storage (`[T,H]` value and gate halves);
- strided-alias controls for aligned and misaligned view offsets, awkward row widths, non-unit inner stride, and unusual outer row stride;
- a genuine `TAKE_ALONG_AXIS` gather control that remains index-aware;
- a `TAKE_ALONG_AXIS` runtime gather control that must remain on the scalar/index-mapped path;
- `TAKE_ALONG_AXIS`'s gradient (the `take_along_axis_backward` family, see below) at shapes from real models;
- representative fused tiled-transpose cases as a regression control for the previous performance suite.

The timed plans are required to contain exactly one production `FusedKernel` stage (for `take_along_axis_backward`,
exactly one `TakeAlongAxisBackward` stage). If a case starts lowering through another operation family or multiple stages, the census fails rather than silently timing a different workload.

## TAKE_ALONG_AXIS's gradient (`take_along_axis_backward`)

The gradient of `source.takeAlongAxis(indices, axis)` for `source` is its own stage and kernel
(`TakeAlongAxisBackwardKernel.cu`), not a fused one. Each case compiles the forward, then the backward the way autodiff
builds it (`FusedEquation::compileBackward({"source"}, "dy")`), stamps it with `source`, `indices` and `dy`, and times
its one `TakeAlongAxisBackward` stage. `source` is bound because the backward binds every forward input; it is never
read, so its compulsory bytes are 0.

The kernel has three paths that give the same bits (`TakeAlongAxisBackwardPath`). K is the source's length on the
gather axis, J the indices' length on it, and a fiber is one line of the tensor along that axis.

- **Compare** (one launch): every result element compares the J indices of its fiber, so a fiber costs K x J. For short
  index axes.
- **FiberWalk** (zero the result, then one thread a fiber walks its J entries in order): a fiber costs K + J, however
  its indices repeat. For long index axes.
  - An FP32 result is summed in place: two launches.
  - A narrower result keeps its FP32 sums in scratch, four bytes an entry of the indices (the stage's `StageScratch`),
    and a third launch stores each sum converted once. J must fit an element: 65535 for FP16 / BF16, 255 for FP8.
- **BlockSums** (one launch): the fiber walk with the sums in shared memory. A block of 128 threads owns as many
  consecutive fibers as fit 48 KB of FP32 sums (12288 / K, at most 128), walks each in one thread, and stores them
  all converted once. No zeroing launch, no scratch, any J for any result type. Needs K <= 12288.
  - On the last axis a block's elements are consecutive: outside the block, memory is only read and written in
    order, four entries a load and 16 bytes a store.
  - Along another axis (the `block_sums_rows` kernel) a block's fibers are consecutive inner positions of one outer
    position, so its part of the result is K rows of that many elements, and each entry is a load of its own (a
    warp's are consecutive). With an inner of at least a 64-byte line of the result, a block's rows are whole
    lines: the fibers that fit rounded down to lines, or, where fewer than a line fit (K over 768 for FP32, 384 for
    FP16 / BF16, 192 for FP8), a line of fibers and only as many of the K rows as fit, the launch in tiles along
    the gather axis and each tile's blocks reading all the entries. In the twelfth census (log 106) that was 1.13x
    (BF16, 3 tiles) and 1.07x (FP32, 2 tiles) ahead of blocks owning the few whole fibers that fit, whose rows are
    parts of lines; those are no longer built.

`chooseTakeAlongAxisBackwardPath` leaves Compare when J >= 4, K >= 64, K x J >= 512 and the result has at least 2^20
elements (or 2^16 with K x J >= 2^14). It then picks BlockSums for a last-axis gather with K <= 12288 (a block holds a
fiber or more); for a gather along another axis whose inner is at least a 64-byte line of the result in at most
32 tiles (any K up to 12288 for FP32 and FP16 / BF16, 6144 for FP8); and for one with a shorter inner where a block
owns at least 2 fibers and 512 elements, in rows that are whole 16-byte stores or the whole inner. Else FiberWalk
if the result is FP32 or J fits its elements, else Compare. The bounds come from the `_compare` / `_walk` /
`_block` rows below, run on an RTX 5090. On
the last axis past K = 4096 BlockSums was ahead by 1.2x to 2.3x in the eighteenth and nineteenth censuses: `k6144`
(2 fibers a block) by 64 and by 1024; `k8192` and `k12288` (one a block) by 64 and by 1024, and `t4096_k12288`,
whose result is past the device's cache. Along a
middle axis BlockSums was ahead of the FiberWalk on every shape of the twelfth to seventeenth censuses, by 1.15x to
9.9x: up to 32 tiles, by 64 indices and by 1024, with each fiber's own indices and with shared ones, and on an
inner of 2, 4, 8, 16 and 24. By 64 indices its time is the same for either pattern and at the memory rate. By 1024
in tiles it is 360 to 490 GB/s: a launch in tiles walks every entry once a tile, and that is its time; the walk's
is 1.6x to 3.1x longer.

A launch in tiles runs tile by tile: the tile is the grid's second axis, `grid_y`. The fifteenth census ran with the
tiles of a block of fibers next to one another in a one-axis grid instead; its rows in tiles were 4% to 39% slower
than the fourteenth's, and none faster, so the grid went back (log 109).

A BlockSums walker loads 32 entries together (16 with 64-bit indices), in 16-byte loads of indices and gradients:
each group of loads costs it about one trip to memory, however early it is issued, so the groups are as few as the
registers allow. It walks the entries four at a time: the four elements
read together, repeats among the four resolved in order, the four results stored together. A last-axis FiberWalk into
an FP32 result adds its packets the same way.

The BlockSums launch asks the driver for as much shared memory a multiprocessor as the device has
(`cudaSharedmemCarveoutMaxShared`), so that as many blocks as can be are on one at once.

The walk's threads go out a warp a block under 65,536 fibers and 256 a block from there, and on a last-axis gather
each reads four entries a load.

- **Indices** (`CensusIndexPattern`), the same for every slot:
  - `Random`: each entry drawn independently, so fibers repeat elements and leave others unnamed;
  - `DistinctPerFiber`: each fiber the first J of its own permutation of the K elements (what top-k and argsort give);
  - `DistinctSharedAcrossInner`: one such draw per outer position, shared by every inner position (whole tokens of
    `[B, S, H]` selected along S), so neighbouring fibers store to neighbouring elements;
  - `OneElement`: every entry names element 0, the most a fiber can repeat.
- **`dy`** is random in [-1, 1]: the walk skips an exact-zero gradient, so zeros would flatter it. Other inputs stay
  zero.
- **Row metadata:** from `describeTakeAlongAxisBackwardLaunch`, the kernel's own description of the launch it makes.
  `kernel_name` is `take_along_axis_backward<...>`, `take_along_axis_backward_fiber_walk<...>`,
  `take_along_axis_backward_block_sums<...>` or, along an axis that is not the last,
  `take_along_axis_backward_block_sums_rows<...>`. A BlockSums row's `selected_path` is
  `block_sums_last_axis_f<n>_sm<m>` for n fibers a block (n x K x 4 bytes of dynamic shared memory, which
  `static_shared_bytes` does not count) and m such blocks on a multiprocessor at once by the occupancy calculation
  (the device's limit, not what ran), then `_entry_packets` and the store as below; its grid is blocks of 128
  threads. Along another axis it is `block_sums_inner_runs_f<n>_sm<m>`, or `..._f<n>_r<rows>_t<tiles>_sm<m>` for a
  launch in tiles (`grid_y`) of that many of the K rows, whose blocks hold n x rows x 4 bytes. Otherwise
  `selected_path` is
  `last_axis` (inner == 1) or `inner_runs`, then `_packet_store` or `_element_store`, and `_wide_positions` when a
  thread's placement needs 64 bits, with `fiber_walk_` in front on that path and `_entry_packets` after the axis when
  the walk reads four entries a load. On the FiberWalk path the grid, block, registers, local and shared bytes are the
  walk's (one thread a fiber; `block_x` is 32 under 65,536 fibers, so they spread over the device, else 256), and the
  store columns describe the zeroing launch.
- **Bytes:** `compulsory_bytes` counts the indices, the gradient and the result once; `compulsory_gb_s` is the rate
  against memory, and the J = 1 rows show what the device reaches. `effective_bytes` charges J index reads per result
  element plus the gradient and the result once. That is the Compare path's work; it is kept for both paths so their
  rows compare, and on a FiberWalk row it reads as the compare work the walk replaced.

Rows on the path the kernel chooses:

| case | shape | what it stands for |
|---|---|---|
| `label_pick_bf16_t4096_v32000`, `_v50257` | `[4096, V]`, J = 1, last axis | a loss picking each token's label logit |
| `moe_top2_fp32_t104832_e64`, `moe_top8_...` (UINT32 and UINT64) | `[104832, 64]`, J = 2 / 8, distinct | a router gathering its top-k scores |
| `last_token_bf16_b128_s819_h512` | `[128, 819, 512]`, J = 1, axis 1 | last-token pooling (inner = 512) |
| `token_select_bf16_b128_s819_h512_k64` | `[128, 819, 512]`, J = 64, axis 1, shared across H | keeping 64 whole tokens of 819 |
| `token_select_random_bf16_b128_s819_h512_k64` | the same, every entry independent | scattered elements (what the walk stored one at a time), and some repeats |
| `permutation_fp32_t8192_w256`, `_w1024`, `permutation_bf16_t8192_w1024` | `[8192, W]`, J = K = W, distinct | a gather by a whole permutation (argsort) |
| `random_fp32_t8192_w256`, `_w1024`, `random_bf16_t8192_w1024` | `[8192, W]`, J = K = W, independent | about a third of the entries repeat an element |

The `random_fp32_t8192_w256` / `_w1024` and `token_select_random_...` rows hold independent draws of indices,
which the rows named `permutation_fp32_...` and `token_select_bf16_...` do not.

Rows named `take_along_axis_bw_both_<shape>_compare`, `..._walk` and `..._block` force one path each on the same shape:
`[T, K]` gathered by J on the last axis, and `[B, K, 512]` along the middle axis. The middle-axis shapes come with
each fiber's own indices and, named `_shared`, with one draw for all the inner positions of an outer position (the
walk's best case). `b8_k256`, `b64_k256` and `b512_k256` are results of 2^20 elements, one inside the device's
cache and one past it, a line of whose fibers fits a block whole; the `k819` shapes are in 3 tiles (BF16) and 2
(FP32). `b32_k2048` and `b16_k4096` are in 6 and 11 tiles, by 64 indices and by 1024; `b8_k8192` is in 22 and
`b4_k12288` in 32, by 64 indices and by 256 and 1024. `b2048_k256_h16`, `b4096_k256_h8`, `b8192_k256_h4`, `b16384_k256_h2` and `b1024_k819_h24`
have an inner shorter than a line, with 16, 8, 4, 2 and 8 fibers a block.
The last-axis `t..._k2048` and `t..._k4096` shapes are past K = 1024, where a BlockSums block owns
6 and 3 fibers: two on results of 2^22 and 2^23 elements, and `fp32_t16384_k2048_j256` on one of 2^25, with four times
the fibers (there the FiberWalk's element accesses no longer stay in the device's cache, and it is 3x behind). `fp32_t8192_k1024_j64`, `_j256` and `_j1024` are one shape at three index counts: the differences between
their rows are the cost of the steps alone.

A BlockSums launch runs in waves: a multiprocessor holds two 48 KB blocks (three of 32 KB), so 340 (or 510) blocks
run at once on an RTX 5090, each for the same time, and the launch takes as many waves as its blocks need, the last
one however few blocks it has. `[8192, 1024]` is 683 blocks: two waves and 3 blocks. `fp32_t8160_k1024_j1024` is the
same gather with 680: 76.7 us against 99.0 in the nineteenth census (log 113), 23% of the time for 0.4% of the
fibers. Two full waves are at the memory rate (1,307 GB/s); the third, of 3 blocks, costs its walk.

Smaller blocks do not make a wave larger. The twentieth census (log 114) forced BlockSums into blocks of 40 KB of
sums where the launch's own are 48 KB: three of those would fit the 128 KB of shared memory NVIDIA's tuning guide
gives a multiprocessor of this architecture, and two fit the 100 KB the occupancy calculation answers with. Two ran:
`bf16_b16_k4096_h512_j1024`, whose time is its waves, took 265.7 us in 13 tiles against 242.8 in 11 (188 expected of
three at once, 268 of two). `[8192, 1024]` by 1024 went from 99.8 to 94.9 us and `[16384, 2048]` by 256 from 123.7
to 117.4, which is its last wave filling; by 64 it did not move. The rows and the scope's option that made them are
gone again.

- With distinct indices they sit around the choice's bounds (J 4 / 8 / 32, K 64 / 128 / 512 / 4096, K x J 512, and
  2^16, 2^18 and 2^20 result elements, the small ones with long fibers and with short) and well inside them. A bound is
  right where the two rows of a pair cross.
- The `..._random` and `..._one_element` pairs are a BF16 result's repeats: independent draws, every entry naming one
  element, and more indices than source elements. The walk's time should not depend on them.

## Embedding lookups (`embedding_forward`)

One `EmbeddingLookup` stage a row, alone or with its epilogue fused; `selected_path` is the kernel the stage prepared
(`describePreparedEmbeddingForward`):

| path | kernel |
|---|---|
| `tiny_g<n>` | rows of up to 32 elements, `n` lanes a row |
| `exact_e<n>` | rows a whole number of warp chunks, `n` elements a lane in one 16-byte vector |
| `row_packets` | any other width, without an epilogue (the packet is chosen at each launch) |
| `row_packets_epilogue_p<bytes>` | any other width with an epilogue, packets of that many bytes |
| `elementwise_epilogue` | an output that repeats the lookup within a row (a width-1 table broadcast along the last axis) |

`tiny` and `exact` add `_epilogue` when they carry one. Every epilogue computes in FP32 and rounds once to the output.

- **Compulsory bytes:** the table counts the rows read (one a token), not the whole table.
- **Rows:**
  - lookups alone, at widths 16, 768 and 1000;
  - `positions`: `lookup * sqrt(D) + positions[S, D]` over indices `[B, S]`, in BF16, FP16 and FP32, at 768 and 1000 (an exact and a row-packets width);
  - `repeated`: `lookup[T, D] + x[R, T, D]`, an output larger than the lookup, where each output row reads its lookup row back (`THOR_EMBEDDING_LOOKUP_TOKEN`).

## Fused fast-path gate regression invariant

The benchmark-backed fused fast paths are enforced during equation compilation, not only by this census.
`CudaSourceEmitter::fusedGateRequiredFlatElementsPerThread()` and
`fusedGateRequiredSpecializedBroadcastElementsPerThread()` independently classify the ordinary layouts that
have an ordained packet width. `EquationCompiler` compares that requirement with the dispatch-selected width
before NVRTC compilation and throws a "Fused fast-path gate" error if dispatch has silently narrowed the stage.

The current gate covers:

- dense homogeneous BF16/FP16 flat: at least 8 scalars/thread;
- dense FP32 and benchmarked BF16/FP16↔FP32 mixed flat: at least 4 scalars/thread;
- packed-ragged homogeneous BF16/FP16 storage flat: at least 8 scalars/thread, including explicit FP32 compute;
- packed-ragged FP32-storage and benchmarked BF16/FP16↔FP32 storage-boundary flat: at least 4 scalars/thread;
- packet-aligned dense or ragged homogeneous BF16/FP16 storage specialized broadcast: at least 8 scalars/thread, including explicit FP32 compute;
- packet-aligned dense or ragged FP32-storage and FP32 mixed specialized broadcast: at least 4 scalars/thread.

Dense and ragged specialized broadcast share one packet family (a dense group is a ragged group whose active
extent is its full capacity). Dense broadcast with a row width that is not a packet multiple, strided
broadcast operands, or FP8 storage keeps the vector2 / scalar broadcast emitters and is outside the gate.

The gate intentionally does not impose a wider path on genuine gathers/scatters, transpose/index-aware
operations, awkward broadcast row cycles, runtime-scalar/unbenchmarked layouts, or BF16↔FP16-only mixed
traffic. Those remain explicit exceptions rather than silently weakening the ordinary fast-path invariant.
