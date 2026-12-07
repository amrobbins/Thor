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
  bits.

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
