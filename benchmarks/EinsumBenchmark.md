# Thor einsum benchmark

`thor_einsum_benchmark` times the production einsum (`Einsum::stamp`) on a suite of equations of the kinds deep
learning models write, in FP32, BF16 and FP16, and puts next to each the ways it could have run instead. It is the
starting point of the 2026-11-29 einsum pass; the planner's cost weights date from an FP32 calibration made when
reductions, copies and fused kernels were much slower than today.

## Families

| family | cases |
| --- | --- |
| `gemm` | one GEMM in the four operand orders, and with a swapped output (`mk,kn->nm`) |
| `projection` | `bsd,df->bsf` and its two gradients; multi-head projections in the `hdk` / `dhk` / `hkd` weight layouts |
| `attention` | scores and values with heads outside the sequence (`bhqd`) and interleaved (`bqhd`), decode (`q = 1`), `bmm` |
| `degenerate` | row dots (`bd,bd->b`, K = 32 / 128 / 256 / 4096), `K = 4 / 16`, matrix-vector, outer and elementwise products, a pre-reduced GEMM |
| `layout` | GEMMs whose output or one operand is permuted across its innermost axis (`bmk,bkn->nbm`, `kbm,bkn->bmn`, `bmk,nbk->bmn`) |
| `unary` | transposes, head split / merge, a rotation, reductions over each axis, diagonal, batched trace |
| `multi` | matrix chains of 3 / 4 / 5, a bilinear form, linear attention, a small tensor network |

`--profile=large` (default) is the size of a training step; `--profile=small` the same equations at launch-bound sizes.

## Columns

- `path`, `stages`: the execution path and the stamped stages in order (`Matmul*16` is sixteen grouped matmuls).
- `us`: production, microseconds per einsum.
- `min_mib`, `tbps`: the bytes an einsum has to move (every input read once, the output written once) and those bytes
  over `us`.
- `tflops`: the selected plan's matmul FMAs, two FLOPs each, over `us`.
- `bound_us`: `min_mib` at the device copy rate, or the FMAs at the dtype's large-GEMM rate, whichever is longer. Both
  rates are measured at the start and printed.
- `gemm_us` (one GEMM pair): the same batch, M, N and K on dense canonical operands (`zmk,zkn->zmn`). Production over
  it is the cost of the pair's layout work: operand and output permutations, groups, pre-reductions. With M = N = 1
  both are Thor's batched dot product (BatchedDot.h), not cuBLASLt.
- `generic_us`: the whole-equation broadcast product and reduction (`stampGenericReference`), when its FP32 broadcast
  tensor is at most `--max-generic-mib` (1024). Production is checked against it. (For a unary einsum it is the same
  path as production.)
- `best_tree_us`, `best_tree` (three and four operands): every binary contraction tree, each pair run as an einsum of
  its own (an intermediate keeps its labels in operand order), and the fastest. `((0,1),2)` contracts operands 0 and
  1 first. A tree is skipped (`trees_skipped`) when its largest intermediate is over 16 times the einsum's own bytes or
  over `--max-tree-intermediate-mib` (1024): such a tree is never the fastest. Every tree timed is checked against
  production.
- `fused_us`, `copy_us` (unary permutations): the permutation as Expression's fused gather (the strided view times one,
  so not a pure copy; einsum's copies around a GEMM were this gather through 1759 and are DenseCopy stages from 1760)
  and as a direct DenseCopy (`planCopyToDense`).
- `transpose_us`, `transpose_stages` (a permutation of the last two axes only, `transpose`): Expression's transpose op,
  whose output takes the emitter's tiled shared-memory transpose, and the stages it stamped.
- `estimated_units`: the planner's cost of its selected tree (multi-operand cases).
- `verified`: what production was checked against (`generic`, `trees`, `permutation`); a difference over 0.001 (FP32)
  or 0.06 (16-bit) of the reference's RMS stops the run.

After the rows, `# findings` lists every case where another way took at most 0.95 of production's time, and every GEMM
pair whose time is over 1.25 of its canonical GEMM or of `bound_us`, whichever is longer (a pre-reduction reads more
than its GEMM).

## Timing

Each case stamps `sets` copies on inputs of their own, enough that the sets together are at least `--cold-mib` (256)
and at most `--max-sets` (8), so a launch does not find its inputs in L2 from the launch before. A sample runs all
sets back to back, `passes` times (about `--sample-us`, 2000 us, of GPU time), between two events; the time is the
median of `--samples` (9) samples over the launch count. The generic and tree variants run on production's sets (the
same inputs), fewer only when their temporaries would put the sets over `--max-case-mib`.

## Runs

```
cmake --build . --target thor_einsum_benchmark
./thor_einsum_benchmark --csv=einsum-large.csv
./thor_einsum_benchmark --profile=small --csv=einsum-small.csv
./thor_einsum_benchmark --families=multi --verbose-plan
./thor_einsum_benchmark --cases=row_dot,small_k --dtypes=bf16
```

Other options: `--max-tree-operands=N` (4; 5 enumerates 105 trees), `--no-generic`, `--no-gemm`, `--no-trees`,
`--no-verify`, `--max-generic-mib=N`, `--max-case-mib=N` (6144), `--warmup=N`, `--device=N`.

The target is `EXCLUDE_FROM_ALL`.
