# thor_library_support_probe

Tracks where cuBLASLt and cuDNN stop: the combinations Thor guards or works around because a library rejects them or
gets them wrong. Run it after every CUDA library update to see which gaps closed and whether anything Thor relies on
broke.

## Running

From build-release:

```
cmake --build . --target thor_library_support_probe && ./thor_library_support_probe --csv=library-support.csv --baseline=../benchmarks/library_support/sm120.csv
```

- `--sections=cublaslt,attention`: run only some sections.
- `--case=TEXT`: only cases whose name contains TEXT.
- `--verbose`: the library's full message for each rejected case.
- `--gpu=N`: the GPU to probe.

When the run is the new reference, copy its CSV over the baseline (`benchmarks/library_support/sm<NN>.csv`, one per
GPU architecture: the libraries' support differs by architecture).

## Reading the output

One row per case: `status section thor case [err] [reason]`.

| status | meaning |
|---|---|
| `ok` | the library ran it and the result matches a CPU reference |
| `wrong` | the library ran it and the result does not match (`err`: max error / max(1, max reference)) |
| `ran` | the library ran it; no reference (dropout: the mask is the library's own) |
| `rejected` | the library refused it; `reason` is its message, condensed |
| `thor_guard` | a Thor check the probe does not bypass stopped it first |
| `error` | anything else (a CUDA error) |

`thor` says what Thor does with the case today: `allowed` (Thor uses it), `guarded` (Thor refuses it) or `workaround`
(Thor gets there another way). The summary lists:

- **gaps the library now covers**: a `guarded` / `workaround` case that is now `ok` (or `ran`). The guard or
  workaround can go, after the usual tests and a speed check.
- **regressions**: an `allowed` case that is not `ok`.

With `--baseline`, the cases whose status changed are printed last.

## What it covers

**cuBLASLt** (called directly, not through Thor's wrapper):
- the data-type table Thor admits (`CublasKernelRequirement.h`, `isSupportedCublasLtOperationType`) against what
  cuBLASLt runs, including the combinations the table refuses (E5M2 x E5M2, mixed FP16 / BF16, FP8 into FP32 C with a
  BF16 D);
- FP8 in every layout, for every output type Thor admits (Thor hands cuBLASLt any layout as it is stored);
- FP8 shapes in TN and NN (cuBLASLt's column-major terms; its M is Thor's N): odd N, odd K, padded leading dimensions
  of A, B and D, and odd M packed and padded back to 16-byte rows. cuBLASLt has no algorithm for an odd K or an odd M,
  and Thor refuses both;
- epilogues, run and checked (bias, ReLU, GELU, GELU aux, dReLU, dGELU, with bias gradient) for FP32, FP16, BF16 and
  FP8, in TN, and for FP8 in NN too (the layout Thor's epilogue GEMMs run in). Thor runs FP8 epilogues into a BF16 or
  FP16 D, not into an FP8 or FP32 D. The dReLU aux is a bit mask with a leading dimension that is a multiple of 128
  bits;
- FP8 under the scale shapes that are not tensorwide (`--case=scales=`), in TN and NN. Thor's FP8 GEMMs are tensorwide
  today and its direction is 128-element 1-d blocks of K with FP32 scales (`VEC128_32F`), which cuBLAS documents for
  compute capability 9.0 only, into FP16 / BF16 / FP32 and not into FP8. The cases: `vec128 unit` (does the device's
  cuBLASLt take the shape at all, into which outputs, with a K that is not whole blocks); `vec128 pow2` and
  `vec128 fp32` (a scale a block, powers of 2 or not), each as `at[block][outer]` (scale of outer i and block b at
  i + outers * b, cuBLAS's "M-major") and `at[outer][block]` (at i * blocks + b): the one that reads `ok` is the
  layout; and, with unit scales, an outer vector and 128 x 128 blocks for one operand. On the RTX 5090 (12.0, cuBLASLt
  13.1.0) every one of these is rejected;
- FP8 under MXFP8's shape, 32 elements of K with a UE8M0 scale (`VEC32_UE8M0`, `--case=vec32_ue8m0`), which the RTX
  5090 takes: unit scales over K (whole tiles of 128, whole blocks, neither), M and N (past one tile, multiples of 4
  only), the outputs (BF16, FP32, FP16, E4M3) and the inputs (E5M2, mixed); and `pow2` scales in three layouts,
  `tiled` (cuBLAS's documented tiles: 512 bytes for 128 outer indices by 4 blocks, `tiledScaleOffset` in the source),
  `at[outer][block]` and `at[block][outer]`: the one that reads `ok` is the layout. On the RTX 5090 that is `tiled`,
  which Thor has as `thor::rounding::ue8m0ScaleOffset` (`Utilities/Common/Rounding.h`), and the probe now takes it
  from there. Further: M and N at multiples of 4, 8, 16 and 32 apart; E5M2 x E4M3; `garbage-outside` (0xFF, not the
  documented zeros, in the tiles' bytes outside the matrix); and `thor-quantized`, data whose magnitude changes by
  the block, quantized by Thor's rule (`ue8m0ScaleOf` of each block's amax) and read by the GEMM: `D` is against the
  product of what was stored, `quantization` is how far that is from the product of the values. `garbage=k-padding`
  and `garbage=outer-padding` put 0xFF in one kind of the tiles' bytes outside the matrix only (the GEMM reads the
  first kind where K is not whole tiles of 128, and not the second); `predict=` rows were written for the reading that
  every leading dimension must be a multiple of 16 bytes, which the RTX 5090 corrected: the rule is on each stored
  matrix's row count (times its element size, a multiple of 16 bytes), and padding the leading dimension does not
  help; NT and TT run with unit scales and Thor-quantized data (the layouts of a column-wise copy stored as its tensor
  is), and `k-rule` rows test that K is free in NT.

`--sections=cublaslt_time` (not in the default sections) times GEMMs in TN, at 1024^3, 4096^3 and a layer's shapes
(1024 features in, 4096 out, 8192 rows: its forward, K the features in, and its weight gradient, K the rows): TF32;
and BF16, FP8 tensorwide, and FP8 under 32-element UE8M0 scales quantized by Thor's rule, each into BF16 and into
FP32 (what an FP32 D, twice the bytes written, costs). Each row
gives the fastest of the algorithms the heuristic returned (best of ten runs each), the heuristic's first, and the
error of 256 elements of D against the CPU's.

**cuDNN attention** (Thor's `CudnnScaledDotProductAttention`, with the support-surface guards bypassed), each guard in
`CudnnAttentionDescriptor::validateForward` / `validateBackward`, checked against a CPU reference (forward, and dQ /
dK / dV / dBias for backward):
- controls Thor ships (FP16 / BF16, GQA, causal masks, dense bias with dBias, ALiBi on a causal diagonal, padding,
  paged KV decode, sequence-broadcast bias forward);
- ALiBi without a causal diagonal, with a right bound, with padding;
- bottom-right masks with bias, ALiBi or dropout;
- sequence-broadcast bias backward with cuDNN given the broadcast bias itself (Thor materializes it to dense first);
  dBias is the dense [B,Hq,Sq,Skv] one, in the I/O type, which is all Thor's wrapper takes;
- paged KV with bias, with dropout, and backward;
- FP8: head dim above 128, Q length 1, bias, dropout, ALiBi, sliding window, paged KV, backward.

## Not covered yet

- cuDNN convolution: engines that return wrong answers (Thor validates every chosen plan for this) and FP8
  convolution.
- cuDNN norms: LayerNorm backward with mixed dY / x types, RMSNorm backward with a fused activation.
- Ragged attention (row partitions): with bias backward, with paged KV, in FP8.

The older probes, `CudnnAttentionFrontendFp8Probe` (thor_tests) and the Python `test_attention_experimental_cudnn_*`
tests, go once ragged attention is in here. Most of the Python ones no longer reach cuDNN: backward ones stop at
Thor's rule that a backward is stamped with its forward, and three paged-KV ones stop at the Python API's checks.
