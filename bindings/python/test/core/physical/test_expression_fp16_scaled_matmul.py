"""GEMMs on tensor-scaled FP16 copies from Python: thor.physical.Fp16MatmulRecipe, Expression.quantize_fp16_tensor_scaled
and Expression.fp16_scaled_matmul. Each GEMM reads FP16 copies of its FP32 operands, each copy under one power-of-2 scale
for the whole tensor, and is checked against the product of the FP32 values on operands plain FP16 cannot hold."""

import numpy as np
import pytest
import thor
from thor.physical import DeviceType, Expression as ex, Fp8MatmulRecipe, Fp16MatmulRecipe, PhysicalTensor, Placement, Stream

# Two operands' FP16 rounding is about 3e-4 of the product (thor_fp16_tensor_scale_benchmark).
FP16_PRECISION = 1e-3


def _to_gpu(values: np.ndarray, stream: Stream) -> PhysicalTensor:
    descriptor = PhysicalTensor.Descriptor(thor.DataType.fp32, list(values.shape))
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


def _rms_error(got: np.ndarray, want: np.ndarray) -> float:
    assert got.shape == want.shape
    assert np.all(np.isfinite(got))
    return float(np.linalg.norm(got - want) / max(float(np.linalg.norm(want)), 1e-300))


def test_fp16_matmul_recipe_is_the_fp8_recipes_class():
    assert Fp16MatmulRecipe is Fp8MatmulRecipe
    recipe = Fp16MatmulRecipe(lhs_gradient=False, rhs_gradient=False)
    assert (recipe.forward, recipe.lhs_gradient, recipe.rhs_gradient) == (True, False, False)
    assert recipe == Fp8MatmulRecipe(lhs_gradient=False, rhs_gradient=False)


def test_fp16_scaled_matmul_takes_a_recipe_or_none():
    a = ex.input("a")
    b = ex.input("b")
    assert isinstance(ex.quantize_fp16_tensor_scaled(a), ex)
    assert isinstance(ex.fp16_scaled_matmul(a, b), ex)
    assert isinstance(ex.fp16_scaled_matmul(a, b, recipe=Fp16MatmulRecipe(rhs_gradient=False)), ex)
    with pytest.raises(TypeError):
        ex.fp16_scaled_matmul(a, b, recipe=True)
    # A quantized operand is read by a quantized forward, and FP8 blocks by an FP8 matmul.
    gradients_only = Fp16MatmulRecipe(forward=False)
    with pytest.raises(ValueError):
        ex.fp16_scaled_matmul(ex.quantize_fp16_tensor_scaled(a), b, recipe=gradients_only)
    with pytest.raises(ValueError):
        ex.fp16_scaled_matmul(ex.quantize_fp8_blocks(a), b)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "transpose_a, transpose_b",
    [(False, False), (False, True), (True, False)],
)
def test_fp16_scaled_matmul_is_the_product_of_values_fp16_cannot_hold(transpose_a: bool, transpose_b: bool):
    m, k, n = 40, 64, 48
    rng = np.random.default_rng(11)
    # About 1e-5 (FP16's subnormals) and about 3e5 (past FP16's largest value, 65504).
    a_np = (1e-5 * rng.standard_normal((k, m) if transpose_a else (m, k))).astype(np.float32)
    b_np = (3e5 * rng.standard_normal((n, k) if transpose_b else (k, n))).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs = {"a": _to_gpu(a_np, stream), "b": _to_gpu(b_np, stream)}
    stamped = ex.compile(ex.fp16_scaled_matmul(ex.input("a"), ex.input("b"), transpose_a, transpose_b), device_num=0).stamp(inputs, stream)
    # One store for each operand: its FP16 copy and the copy's scale.
    assert stamped._debug_stage_kinds().count("Fp16TensorStore") == 2
    assert stamped.output().dtype == thor.DataType.fp32

    op = lambda x, t: x.T if t else x
    want = op(a_np.astype(np.float64), transpose_a) @ op(b_np.astype(np.float64), transpose_b)
    for _ in range(2):  # the first write under its own exponent, the second under the one the first found
        stamped.run()
        assert _rms_error(_to_host(stamped.output(), stream), want) <= FP16_PRECISION


@pytest.mark.cuda
def test_a_matmul_of_quantized_operands_is_the_fp16_scaled_matmul():
    rng = np.random.default_rng(12)
    a_np = (1e-5 * rng.standard_normal((40, 64))).astype(np.float32)
    b_np = (3e5 * rng.standard_normal((64, 48))).astype(np.float32)
    stream = Stream(gpu_num=0)
    inputs = {"a": _to_gpu(a_np, stream), "b": _to_gpu(b_np, stream)}

    results = []
    for product in (
        ex.matmul(
            ex.quantize_fp16_tensor_scaled(ex.input("a")),
            ex.quantize_fp16_tensor_scaled(ex.input("b")),
            output_dtype=thor.DataType.fp32,
        ),
        ex.fp16_scaled_matmul(ex.input("a"), ex.input("b"), output_dtype=thor.DataType.fp32),
    ):
        stamped = ex.compile(product, device_num=0).stamp(inputs, stream)
        stamped.run()
        results.append(_to_host(stamped.output(), stream))
    # The same copies and the same GEMM, to the GEMM's own rounding.
    assert _rms_error(results[0], results[1]) <= 1e-6
    want = a_np.astype(np.float64) @ b_np.astype(np.float64)
    assert _rms_error(results[0], want) <= FP16_PRECISION
