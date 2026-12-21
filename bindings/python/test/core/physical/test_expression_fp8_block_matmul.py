"""Block-scaled FP8 GEMMs from Python: thor.physical.Fp8MatmulRecipe, Expression.quantize_fp8_blocks and
Expression.fp8_block_matmul. Each FP8 GEMM is checked against the product of the quantized values, computed here by
Thor's block rule (Utilities/Common/Rounding.h): blocks of 32 along K, each with the least power-of-2 scale under which
its largest magnitude fits E4M3 (448), each element stored as E4M3 rounded to nearest, even."""

import math
import subprocess

import numpy as np
import pytest
import thor
from thor.physical import DeviceType, Expression as ex, Fp8MatmulRecipe, PhysicalTensor, Placement, Stream, numpy_dtypes

E4M3_LARGEST = 448.0


def _gpu_compute_capability(gpu_num: int = 0) -> tuple[int, int] | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--id={gpu_num}", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
            check=True,
        )
        major_s, minor_s = (result.stdout or "").strip().splitlines()[0].strip().split(".", 1)
        return int(major_s), int(minor_s)
    except Exception:
        return None


def _gpu_runs_fp8_block_scales(gpu_num: int = 0) -> bool:
    # Blackwell's 32-element UE8M0 block scales: compute capability 10 and up.
    capability = _gpu_compute_capability(gpu_num)
    return capability is not None and capability[0] >= 10


def _e4m3(x: float) -> float:
    """x as E4M3 (3 mantissa bits, normals down to 2^-6, subnormal step 2^-9), rounded to nearest even, saturated."""
    a = abs(x)
    if a == 0.0:
        return 0.0
    _, exponent = math.frexp(a)  # a = m * 2^exponent, m in [0.5, 1)
    step = 2.0 ** (max(exponent - 1, -6) - 3)
    return math.copysign(min(round(a / step) * step, E4M3_LARGEST), x)


def _scale_exponent(amax: float) -> int:
    """The least s with amax <= 448 * 2^s (ue8m0ScaleOf), within the UE8M0 byte's range."""
    if amax == 0.0:
        return -127
    s = math.frexp(amax / E4M3_LARGEST)[1]
    while E4M3_LARGEST * 2.0 ** (s - 1) >= amax:
        s -= 1
    while E4M3_LARGEST * 2.0 ** s < amax:
        s += 1
    return max(-127, min(127, s))


def _held(m: np.ndarray, blocks_along_rows: bool) -> np.ndarray:
    """What a block-scaled copy of the matrix m holds, dequantized: blocks of 32 along its rows (32 columns of a row
    share a scale) or down its columns."""
    work = np.array(m if blocks_along_rows else m.T, dtype=np.float64)
    held = np.empty_like(work)
    outers, k = work.shape
    for outer in range(outers):
        for first in range(0, k, 32):
            block = work[outer, first : first + 32]
            s = _scale_exponent(float(np.max(np.abs(block))))
            held[outer, first : first + 32] = [_e4m3(float(v) * 2.0 ** -s) * 2.0 ** s for v in block]
    return held if blocks_along_rows else held.T


def _bf16_matrix(rows: int, columns: int, seed: int) -> np.ndarray:
    """BF16 values whose magnitudes change along both axes, so blocks either way take scales of their own."""
    rng = np.random.default_rng(seed)
    unit = rng.uniform(-1.0, 1.0, (rows, columns))
    exponents = (np.arange(rows)[:, None] // 7 + np.arange(columns)[None, :] // 5) % 9 - 4
    return (unit * np.exp2(exponents)).astype(numpy_dtypes.from_thor(thor.DataType.bf16))


def _to_gpu(values: np.ndarray, dtype: thor.DataType, stream: Stream) -> PhysicalTensor:
    descriptor = PhysicalTensor.Descriptor(dtype, list(values.shape))
    host = PhysicalTensor(Placement(DeviceType.cpu, 0), descriptor)
    host.numpy()[...] = values
    device = PhysicalTensor(Placement(DeviceType.gpu, 0), descriptor)
    device.copy_from_async(host, stream)
    return device


def _to_host(tensor: PhysicalTensor, stream: Stream) -> np.ndarray:
    host = PhysicalTensor(Placement(DeviceType.cpu, 0), PhysicalTensor.Descriptor(thor.DataType.fp32, list(tensor.dimensions)))
    host.copy_from_async(tensor, stream)
    stream.synchronize()
    return np.array(host.numpy(), dtype=np.float64, copy=True)


def _normalized_error(got: np.ndarray, want: np.ndarray) -> float:
    assert got.shape == want.shape
    assert np.all(np.isfinite(got))
    return float(np.max(np.abs(got - want)) / max(float(np.max(np.abs(want))), 1e-30))


def test_fp8_matmul_recipe_defaults_fields_equality_and_repr():
    recipe = Fp8MatmulRecipe()
    assert (recipe.forward, recipe.lhs_gradient, recipe.rhs_gradient) == (True, True, True)

    forward_only = Fp8MatmulRecipe(lhs_gradient=False, rhs_gradient=False)
    assert (forward_only.forward, forward_only.lhs_gradient, forward_only.rhs_gradient) == (True, False, False)
    assert repr(forward_only) == "Fp8MatmulRecipe(forward=True, lhs_gradient=False, rhs_gradient=False)"

    recipe.lhs_gradient = False
    recipe.rhs_gradient = False
    assert recipe == forward_only
    assert recipe != Fp8MatmulRecipe()
    assert not (recipe == "not a recipe")


def test_quantize_fp8_blocks_takes_only_an_fp8_element_dtype():
    x = ex.input("x")
    assert isinstance(ex.quantize_fp8_blocks(x), ex)
    assert isinstance(ex.quantize_fp8_blocks(x, element_dtype=thor.DataType.fp8_e5m2), ex)
    with pytest.raises(ValueError, match="FP8_E4M3 or FP8_E5M2"):
        ex.quantize_fp8_blocks(x, element_dtype=thor.DataType.bf16)
    with pytest.raises(TypeError):
        ex.quantize_fp8_blocks(x, element_dtype="fp8")


def test_fp8_block_matmul_takes_a_recipe_or_none():
    a = ex.input("a")
    b = ex.input("b")
    assert isinstance(ex.fp8_block_matmul(a, b), ex)
    assert isinstance(ex.fp8_block_matmul(a, b, recipe=Fp8MatmulRecipe(rhs_gradient=False)), ex)
    with pytest.raises(TypeError):
        ex.fp8_block_matmul(a, b, recipe=True)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "transpose_a, transpose_b",
    [(False, False), (False, True), (True, False)],
)
def test_fp8_block_matmul_is_the_product_of_the_quantized_operands(transpose_a: bool, transpose_b: bool):
    if not _gpu_runs_fp8_block_scales(0):
        pytest.skip("32-element UE8M0 block scales need compute capability 10 or later.")
    # Each stored matrix's columns are a multiple of 16 (Fp8BlockStore and cuBLASLt): M is A's column count when A is
    # transposed. Otherwise M stays off a multiple of 16, as rows may be.
    m, k, n = (48 if transpose_a else 40), 64, 48
    a_np = _bf16_matrix(k if transpose_a else m, m if transpose_a else k, 1)
    b_np = _bf16_matrix(n if transpose_b else k, k if transpose_b else n, 2)

    equation = ex.compile(
        ex.fp8_block_matmul(ex.input("a"), ex.input("b"), transpose_a, transpose_b, output_dtype=thor.DataType.fp32),
        device_num=0,
    )
    stream = Stream(gpu_num=0)
    inputs = {"a": _to_gpu(a_np, thor.DataType.bf16, stream), "b": _to_gpu(b_np, thor.DataType.bf16, stream)}
    assert "Fp8BlockStore" in equation._debug_stage_kinds(inputs)
    stamped = equation.stamp(inputs, stream)
    stamped.run()
    got = _to_host(stamped.output(), stream)

    a64 = a_np.astype(np.float64)
    b64 = b_np.astype(np.float64)
    # The operand's K runs along its rows unless it is transposed: A [M, K] along rows, B [K, N] down its columns.
    a_held = _held(a64, blocks_along_rows=not transpose_a)
    b_held = _held(b64, blocks_along_rows=transpose_b)
    op = lambda x, t: x.T if t else x
    stored = _normalized_error(got, op(a_held, transpose_a) @ op(b_held, transpose_b))
    unquantized = _normalized_error(got, op(a64, transpose_a) @ op(b64, transpose_b))
    assert stored <= 1e-4, (stored, unquantized)
    assert unquantized <= 0.12, (stored, unquantized)


@pytest.mark.cuda
def test_a_matmul_of_quantized_operands_is_the_fp8_block_matmul():
    if not _gpu_runs_fp8_block_scales(0):
        pytest.skip("32-element UE8M0 block scales need compute capability 10 or later.")
    a_np = _bf16_matrix(40, 64, 3)
    b_np = _bf16_matrix(64, 48, 4)
    stream = Stream(gpu_num=0)
    inputs = {"a": _to_gpu(a_np, thor.DataType.bf16, stream), "b": _to_gpu(b_np, thor.DataType.bf16, stream)}

    results = []
    for product in (
        ex.matmul(ex.quantize_fp8_blocks(ex.input("a")), ex.quantize_fp8_blocks(ex.input("b")), output_dtype=thor.DataType.fp32),
        ex.fp8_block_matmul(ex.input("a"), ex.input("b"), output_dtype=thor.DataType.fp32),
    ):
        stamped = ex.compile(product, device_num=0).stamp(inputs, stream)
        stamped.run()
        results.append(_to_host(stamped.output(), stream))
    np.testing.assert_array_equal(results[0], results[1])
    expected = _held(a_np.astype(np.float64), True) @ _held(b_np.astype(np.float64), False)
    assert _normalized_error(results[0], expected) <= 1e-4
