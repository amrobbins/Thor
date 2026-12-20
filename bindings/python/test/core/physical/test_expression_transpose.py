import numpy as np
import pytest
import thor
from thor.physical import DeviceType, Expression as ex, PhysicalTensor, Placement, Stream, numpy_dtypes

FLOAT_DTYPES = [
    thor.DataType.fp16,
    thor.DataType.bf16,
    thor.DataType.fp8_e4m3,
    thor.DataType.fp8_e5m2,
    thor.DataType.fp32,
]

BACKWARD_DTYPES = [
    thor.DataType.fp16,
    thor.DataType.bf16,
    thor.DataType.fp32,
    thor.DataType.fp8_e4m3,
    thor.DataType.fp8_e5m2,
]


def _cpu_tensor(shape: list[int], dtype: thor.DataType) -> PhysicalTensor:
    placement = Placement(DeviceType.cpu, 0)
    descriptor = PhysicalTensor.Descriptor(dtype, shape)
    return PhysicalTensor(placement, descriptor)


def _numpy_storage_dtype(dtype: thor.DataType) -> np.dtype:
    return numpy_dtypes.from_thor(dtype)


def _cast_reference_to_storage_dtype_with_saturation(values: np.ndarray, dtype: thor.DataType) -> np.ndarray:
    values32 = values.astype(np.float32)
    storage_dtype = _numpy_storage_dtype(dtype)
    if dtype == thor.DataType.fp8_e4m3:
        values32 = np.clip(values32, -448.0, 448.0)
    return values32.astype(storage_dtype)


def _assert_close(got: np.ndarray, expected: np.ndarray, dtype: thor.DataType):
    got32 = got.astype(np.float32)
    expected32 = expected.astype(np.float32)

    if dtype == thor.DataType.fp32:
        np.testing.assert_allclose(got32, expected32, rtol=1e-5, atol=1e-6)
    elif dtype in (thor.DataType.fp16, thor.DataType.bf16):
        np.testing.assert_allclose(got32, expected32, rtol=5e-2, atol=5e-2)
    elif dtype == thor.DataType.fp8_e4m3:
        np.testing.assert_allclose(got32, expected32, rtol=1e-1, atol=1e-1)
    elif dtype == thor.DataType.fp8_e5m2:
        np.testing.assert_allclose(got32, expected32, rtol=2e-1, atol=5e-1)
    else:
        raise AssertionError(f"Unhandled dtype: {dtype}")


def _parse_debug_fused_launch(desc: str) -> dict[str, str]:
    assert desc.startswith("FusedKernel(") and desc.endswith(")"), desc
    fields = desc[len("FusedKernel("):-1].split(",")
    parsed = {}
    for field in fields:
        key, value = field.split("=", 1)
        parsed[key] = value
    return parsed


def _single_debug_fused_launch(eq, inputs_gpu: dict[str, PhysicalTensor]) -> dict[str, str]:
    launches = eq._debug_fused_kernel_launches(inputs_gpu)
    assert len(launches) == 1, launches
    return _parse_debug_fused_launch(launches[0])


def _host_to_gpu(arr: np.ndarray, dtype: thor.DataType, stream: Stream, gpu_num: int = 0) -> PhysicalTensor:
    cpu = Placement(DeviceType.cpu, 0)
    gpu = Placement(DeviceType.gpu, gpu_num)
    desc = PhysicalTensor.Descriptor(dtype, list(arr.shape))
    host = PhysicalTensor(cpu, desc)
    host.numpy()[...] = arr
    device = PhysicalTensor(gpu, desc)
    device.copy_from_async(host, stream)
    return device


def _copy_to_host(tensor: PhysicalTensor, dtype: thor.DataType, stream: Stream) -> np.ndarray:
    _host_same_dtype = _cpu_tensor(list(tensor.dimensions), tensor.dtype)
    host = _cpu_tensor(list(tensor.dimensions), dtype)
    _host_same_dtype.copy_from_async(tensor, stream)
    host.copy_from_async(_host_same_dtype, stream)
    stream.synchronize()
    return host.numpy().copy()


def _make_matrix(shape: tuple[int, int], dtype: thor.DataType, scale: float = 0.125, bias: float = -1.5) -> np.ndarray:
    values = np.arange(1, 1 + shape[0] * shape[1], dtype=np.float32).reshape(shape) * scale + bias
    return _cast_reference_to_storage_dtype_with_saturation(values, dtype)


@pytest.mark.cuda
def test_transpose_binding_method_and_property_exist():
    x = ex.input("x")

    method_expr = x.transpose()
    property_expr = x.T

    assert isinstance(method_expr, thor.physical.Expression)
    assert isinstance(property_expr, thor.physical.Expression)

    eq_method = ex.compile(method_expr, device_num=0)
    eq_property = ex.compile(property_expr, device_num=0)

    dtype = thor.DataType.fp32
    x_np = _make_matrix((7, 5), dtype)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream)
    }

    assert eq_method.output_shape(inputs_gpu) == eq_property.output_shape(inputs_gpu) == [5, 7]


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(64, 64), (65, 97), (97, 65), (33, 31)])
def test_transpose_forward_numerical(dtype: thor.DataType, shape: tuple[int, int]):
    x = ex.input("x")
    eq = ex.compile(x.transpose(), device_num=0)

    x_np = _make_matrix(shape, dtype)
    expected = _cast_reference_to_storage_dtype_with_saturation(x_np.astype(np.float32).T, dtype)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream)
    }

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "input_dtype,output_dtype",
    [
        (thor.DataType.fp32, thor.DataType.fp32),
        (thor.DataType.fp32, thor.DataType.fp16),
        (thor.DataType.fp16, thor.DataType.fp32),
        (thor.DataType.bf16, thor.DataType.fp16),
        (thor.DataType.fp8_e4m3, thor.DataType.fp32),
        (thor.DataType.fp32, thor.DataType.fp8_e5m2),
    ],
)
def test_transpose_forward_output_dtype_override_numerical(input_dtype: thor.DataType, output_dtype: thor.DataType):
    x = ex.input("x")
    eq = ex.compile(x.transpose().with_output_dtype(output_dtype), device_num=0)

    x_np = _make_matrix((65, 97), input_dtype, scale=0.0625, bias=-0.75)
    expected = _cast_reference_to_storage_dtype_with_saturation(x_np.astype(np.float32).T, output_dtype)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, input_dtype, stream)
    }

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), output_dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, output_dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", BACKWARD_DTYPES)
def test_transpose_backward_explicit_upstream_numerical(dtype: thor.DataType):
    x = ex.input("x")
    upstream_name = "__grad_output"

    fwd_eq = ex.compile(x.transpose(), device_num=0)
    bwd_eq = fwd_eq.compile_backward(["x"], error_input_name=upstream_name)
    assert bwd_eq.output_names() == ["x_grad"]

    x_np = _make_matrix((33, 65), dtype, scale=0.1, bias=-2.0)
    grad_np = _make_matrix((65, 33), dtype, scale=0.2, bias=0.25)
    expected = _cast_reference_to_storage_dtype_with_saturation(grad_np.astype(np.float32).T, dtype)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        upstream_name: _host_to_gpu(grad_np, dtype, stream),
    }

    stamped = bwd_eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output("x_grad"), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.fp32])
def test_transpose_pointwise_after_stage_numerical(dtype: thor.DataType):
    x = ex.input("x")
    out = ex.exp(x.transpose() * 0.25 - 0.5)
    eq = ex.compile(out, device_num=0)

    # Keep exp() inputs within fp16 range to avoid NumPy reference-cast overflow warnings.
    x_np = _make_matrix((65, 97), dtype, scale=0.005, bias=-1.0)
    expected = _cast_reference_to_storage_dtype_with_saturation(np.exp(x_np.astype(np.float32).T * 0.25 - 0.5), dtype)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream)
    }

    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_transpose_binary_consumer_fuses_and_is_numerical():
    x = ex.input("x")
    y = ex.input("y")
    out = (x.transpose() * 1.5 + y * 0.25 - 0.125).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_np = _make_matrix((65, 97), dtype, scale=0.01, bias=-0.75)
    y_np = _make_matrix((97, 65), dtype, scale=-0.0075, bias=0.5)
    expected = x_np.astype(np.float32).T * 1.5 + y_np.astype(np.float32) * 0.25 - 0.125

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_transpose_consumer_fuses_with_pre_transpose_broadcast_numerical():
    x = ex.input("x")
    bias = ex.input("bias")
    out = ex.exp((x + bias).transpose() * 0.125 - 0.25).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_np = _make_matrix((7, 11), dtype, scale=0.01, bias=-0.5)
    bias_np = _make_matrix((1, 11), dtype, scale=0.005, bias=0.125)
    expected = np.exp((x_np.astype(np.float32) + bias_np.astype(np.float32)).T * 0.125 - 0.25)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "bias": _host_to_gpu(bias_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_batched_transpose_consumer_fuses_and_is_numerical():
    x = ex.input("x")
    scale = ex.input("scale")
    out = ex.ln(x.transpose() + scale).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    shape = (3, 5, 7)
    x_np = np.arange(1, 1 + int(np.prod(shape)), dtype=np.float32).reshape(shape) * 0.01 + 1.0
    scale_np = np.full((1, 7, 1), 0.5, dtype=np.float32)
    expected = np.log(np.swapaxes(x_np, -1, -2) + scale_np)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "scale": _host_to_gpu(scale_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 4, 5)], ids=["rank3", "rank4"])
def test_transpose_forward_batched_trailing_dims_numerical(shape: tuple[int, ...]):
    x = ex.input("x")
    eq = ex.compile(x.transpose(), device_num=0)

    dtype = thor.DataType.fp32
    x_np = (np.arange(1, 1 + int(np.prod(shape)), dtype=np.float32).reshape(shape) * 0.125) - 1.0
    expected = np.swapaxes(x_np, -1, -2)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream)
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_tiled_logical_transpose_consumer_handles_pre_and_post_broadcast_numerical():
    x = ex.input("x")
    pre_bias = ex.input("pre_bias")
    post_bias = ex.input("post_bias")

    out = ex.exp(((x + pre_bias) * 0.25).transpose() + post_bias - 0.125).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_shape = (2, 5, 7)
    x_np = np.arange(1, 1 + int(np.prod(x_shape)), dtype=np.float32).reshape(x_shape) * 0.01 - 0.5
    pre_bias_np = np.linspace(-0.125, 0.125, num=7, dtype=np.float32).reshape(1, 1, 7)
    post_bias_np = np.linspace(0.05, 0.15, num=7, dtype=np.float32).reshape(1, 7, 1)
    expected = np.exp(np.swapaxes((x_np + pre_bias_np) * 0.25, -1, -2) + post_bias_np - 0.125)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "pre_bias": _host_to_gpu(pre_bias_np, dtype, stream),
        "post_bias": _host_to_gpu(post_bias_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_tiled_logical_transpose_consumer_rank4_fuses_and_is_numerical():
    x = ex.input("x")
    y = ex.input("y")

    out = ex.sqrt((x.transpose() * 0.125) + y + 1.25).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_shape = (2, 3, 5, 7)
    x_np = np.arange(1, 1 + int(np.prod(x_shape)), dtype=np.float32).reshape(x_shape) * 0.002 + 0.5
    y_np = np.linspace(0.1, 0.4, num=2 * 3 * 7 * 5, dtype=np.float32).reshape(2, 3, 7, 5)
    expected = np.sqrt(np.swapaxes(x_np, -1, -2) * 0.125 + y_np + 1.25)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_auto_swizzle_logical_transpose_consumers_with_two_dense_inputs_numerical():
    x = ex.input("x")
    y = ex.input("y")
    bias = ex.input("bias")

    out = ex.exp((x.transpose() * 0.5 + y.transpose() * 0.25) + bias).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    shape = (2, 5, 7)
    x_np = np.arange(1, 1 + int(np.prod(shape)), dtype=np.float32).reshape(shape) * 0.01 - 0.75
    y_np = np.arange(1, 1 + int(np.prod(shape)), dtype=np.float32).reshape(shape) * -0.006 + 0.5
    bias_np = np.linspace(-0.125, 0.125, num=7, dtype=np.float32).reshape(1, 7, 1)
    expected = np.exp(np.swapaxes(x_np, -1, -2) * 0.5 + np.swapaxes(y_np, -1, -2) * 0.25 + bias_np)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
        "bias": _host_to_gpu(bias_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_terminal_materialized_tiled_transpose_is_not_reported_as_logical_auto_swizzle_metadata():
    x = ex.input("x")
    eq = ex.compile(x.transpose(), device_num=0)

    dtype = thor.DataType.fp16
    shape = (35, 67)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(_make_matrix(shape, dtype, scale=0.0025, bias=-0.25), dtype, stream),
    }

    launch = _single_debug_fused_launch(eq, inputs_gpu)
    assert launch["launch"] == "FusedTiledTranspose"
    assert launch["logical_transpose"] == "0"
    assert launch["logical_dense_packed_loads"] == "0"
    assert launch["logical_vectorized_outputs"] == "0"


def _half_vector_compute_dtype(storage_dtype: thor.DataType) -> thor.DataType:
    # Fused pointwise math defaults to FP32, which the logical-transpose consumer
    # evaluates per lane (FP32 has no packed arithmetic to gain). Its half2 /
    # bfloat162 lane math is used when the consumer explicitly computes in FP16/BF16;
    # FP8 frontiers pair with BF16.
    return thor.DataType.fp16 if storage_dtype == thor.DataType.fp16 else thor.DataType.bf16


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.bf16, thor.DataType.fp8_e4m3])
def test_auto_swizzle_logical_transpose_default_fp32_compute_uses_per_lane_math_metadata(dtype: thor.DataType):
    x = ex.input("x")
    y = ex.input("y")

    out = (x.transpose() + y.transpose()).with_output_dtype(dtype)
    eq = ex.compile(out, device_num=0)

    shape = (35, 67)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(_make_matrix(shape, dtype, scale=0.0025, bias=-0.25), dtype, stream),
        "y": _host_to_gpu(_make_matrix(shape, dtype, scale=-0.0015, bias=0.5), dtype, stream),
    }

    launch = _single_debug_fused_launch(eq, inputs_gpu)
    assert launch["launch"] == "FusedTiledTranspose"
    assert launch["logical_transpose"] == "1"
    assert launch["logical_dense_packed_loads"] == "2"
    assert launch["logical_vectorized_outputs"] == "0"


@pytest.mark.cuda
@pytest.mark.parametrize(
    "dtype,expected_slot_bytes,expected_pack_scalars",
    [
        (thor.DataType.fp16, 2, 2),
        (thor.DataType.bf16, 2, 2),
        (thor.DataType.fp8_e4m3, 1, 4),
        (thor.DataType.fp8_e5m2, 1, 4),
    ],
)
def test_auto_swizzle_logical_transpose_low_precision_frontiers_emit_optimized_launch_metadata(
    dtype: thor.DataType, expected_slot_bytes: int, expected_pack_scalars: int
):
    x = ex.input("x")
    y = ex.input("y")

    # Keep the whole consumer expression low precision so the downstream lane math
    # can use half2/bfloat162 rather than FP32 scalar math (FP32 is the default).
    out = (x.transpose() + y.transpose()).with_compute_dtype(_half_vector_compute_dtype(dtype)).with_output_dtype(dtype)
    eq = ex.compile(out, device_num=0)

    shape = (35, 67)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(_make_matrix(shape, dtype, scale=0.0025, bias=-0.25), dtype, stream),
        "y": _host_to_gpu(_make_matrix(shape, dtype, scale=-0.0015, bias=0.5), dtype, stream),
    }

    launch = _single_debug_fused_launch(eq, inputs_gpu)
    assert launch["launch"] == "FusedTiledTranspose"
    assert launch["outputs"] == "1"
    assert launch["logical_transpose"] == "1"
    assert int(launch["logical_slot_bytes"]) == expected_slot_bytes
    assert int(launch["tiled_pack"]) == expected_pack_scalars
    assert launch["logical_dense_packed_loads"] == "2"
    assert launch["logical_vectorized_outputs"] == "1"


@pytest.mark.cuda
def test_auto_swizzle_logical_transpose_mixed_fp8_fp16_uses_larger_dtype_pack_metadata():
    x = ex.input("x")
    y = ex.input("y")

    out = (x.transpose() + y.transpose()).with_compute_dtype(thor.DataType.fp16).with_output_dtype(thor.DataType.fp16)
    eq = ex.compile(out, device_num=0)

    shape = (37, 65)
    x_dtype = thor.DataType.fp8_e4m3
    y_dtype = thor.DataType.fp16
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(_make_matrix(shape, x_dtype, scale=0.002, bias=-0.125), x_dtype, stream),
        "y": _host_to_gpu(_make_matrix(shape, y_dtype, scale=-0.001, bias=0.375), y_dtype, stream),
    }

    launch = _single_debug_fused_launch(eq, inputs_gpu)
    assert launch["launch"] == "FusedTiledTranspose"
    assert launch["logical_transpose"] == "1"
    assert launch["logical_slot_bytes"] == "2"
    assert launch["tiled_pack"] == "2"
    assert launch["logical_dense_packed_loads"] == "2"
    assert launch["logical_vectorized_outputs"] == "1"


@pytest.mark.cuda
def test_auto_swizzle_logical_transpose_computed_frontier_keeps_packed_banks_but_not_dense_load_metadata():
    x = ex.input("x")
    pre_bias = ex.input("pre_bias")

    frontier = (x + pre_bias).transpose()
    out = (frontier + frontier).with_compute_dtype(thor.DataType.fp16).with_output_dtype(thor.DataType.fp16)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp16
    x_shape = (35, 67)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(_make_matrix(x_shape, dtype, scale=0.002, bias=-0.25), dtype, stream),
        "pre_bias": _host_to_gpu(_make_matrix((1, 67), dtype, scale=0.001, bias=0.125), dtype, stream),
    }

    launch = _single_debug_fused_launch(eq, inputs_gpu)
    assert launch["launch"] == "FusedTiledTranspose"
    assert launch["logical_transpose"] == "1"
    assert launch["logical_slot_bytes"] == "2"
    assert launch["tiled_pack"] == "2"
    assert launch["logical_dense_packed_loads"] == "0"
    assert launch["logical_vectorized_outputs"] == "1"


@pytest.mark.cuda
def test_auto_swizzle_logical_transpose_downstream_non_frontier_input_disables_vectorized_lane_math_metadata():
    x = ex.input("x")
    post_bias = ex.input("post_bias")

    out = (x.transpose() + post_bias).with_output_dtype(thor.DataType.fp16)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp16
    x_shape = (35, 67)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(_make_matrix(x_shape, dtype, scale=0.002, bias=-0.25), dtype, stream),
        "post_bias": _host_to_gpu(_make_matrix((67, 35), dtype, scale=-0.001, bias=0.375), dtype, stream),
    }

    launch = _single_debug_fused_launch(eq, inputs_gpu)
    assert launch["launch"] == "FusedTiledTranspose"
    assert launch["logical_transpose"] == "1"
    assert launch["logical_slot_bytes"] == "2"
    assert launch["tiled_pack"] == "2"
    assert launch["logical_dense_packed_loads"] == "1"
    assert launch["logical_vectorized_outputs"] == "0"


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.bf16, thor.DataType.fp8_e4m3, thor.DataType.fp8_e5m2])
def test_auto_swizzle_logical_transpose_low_precision_frontiers_pack_lanes_numerical(dtype: thor.DataType):
    x = ex.input("x")
    y = ex.input("y")

    out = (x.transpose() * 0.5 + y.transpose() * -0.25 + 0.125).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    shape = (35, 67)
    x_np = _make_matrix(shape, dtype, scale=0.0025, bias=-0.25)
    y_np = _make_matrix(shape, dtype, scale=-0.0015, bias=0.5)
    expected = x_np.astype(np.float32).T * 0.5 + y_np.astype(np.float32).T * -0.25 + 0.125

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), thor.DataType.fp32, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_auto_swizzle_logical_transpose_mixed_frontiers_pack_to_larger_dtype_numerical():
    x = ex.input("x")
    y = ex.input("y")

    out = (x.transpose() * 0.5 + y.transpose() * 0.25 - 0.125).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    shape = (37, 65)
    x_dtype = thor.DataType.fp8_e4m3
    y_dtype = thor.DataType.fp16
    x_np = _make_matrix(shape, x_dtype, scale=0.002, bias=-0.125)
    y_np = _make_matrix(shape, y_dtype, scale=-0.001, bias=0.375)
    expected = x_np.astype(np.float32).T * 0.5 + y_np.astype(np.float32).T * 0.25 - 0.125

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, x_dtype, stream),
        "y": _host_to_gpu(y_np, y_dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), thor.DataType.fp32, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, x_dtype)



@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.bf16, thor.DataType.fp8_e4m3])
def test_auto_swizzle_logical_transpose_multi_output_fused_stage_numerical(dtype: thor.DataType):
    x = ex.input("x")
    y = ex.input("y")

    outs = ex.outputs({
        "sum": ex.tanh(x.transpose() * 0.5 + y.transpose() * 0.25 + 0.125).with_output_dtype(dtype),
        "diff": ex.sqrt(x.transpose() * 0.125 - y.transpose() * 0.0625 + 1.0).with_output_dtype(dtype),
    })
    eq = outs.compile(device_num=0)

    shape = (35, 67)
    x_np = _make_matrix(shape, dtype, scale=0.002, bias=-0.25)
    y_np = _make_matrix(shape, dtype, scale=-0.0015, bias=0.5)
    expected_sum = _cast_reference_to_storage_dtype_with_saturation(
        np.tanh(x_np.astype(np.float32).T * 0.5 + y_np.astype(np.float32).T * 0.25 + 0.125), dtype
    )
    expected_diff = _cast_reference_to_storage_dtype_with_saturation(
        np.sqrt(x_np.astype(np.float32).T * 0.125 - y_np.astype(np.float32).T * 0.0625 + 1.0), dtype
    )

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
    }

    assert eq.output_names() == ["sum", "diff"]
    output_shapes = eq.output_shapes(inputs_gpu)
    assert output_shapes["sum"] == list(expected_sum.shape)
    assert output_shapes["diff"] == list(expected_diff.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got_sum = _copy_to_host(stamped.output("sum"), dtype, stream)
    got_diff = _copy_to_host(stamped.output("diff"), dtype, stream)
    assert got_sum.shape == expected_sum.shape
    assert got_diff.shape == expected_diff.shape
    _assert_close(got_sum, expected_sum, dtype)
    _assert_close(got_diff, expected_diff, dtype)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "dtype,expected_slot_bytes,expected_pack_scalars",
    [
        (thor.DataType.fp16, 2, 2),
        (thor.DataType.bf16, 2, 2),
        (thor.DataType.fp8_e4m3, 1, 4),
    ],
)
def test_auto_swizzle_logical_transpose_multi_output_fused_stage_emits_optimized_launch_metadata(
    dtype: thor.DataType, expected_slot_bytes: int, expected_pack_scalars: int
):
    x = ex.input("x")
    y = ex.input("y")

    compute = _half_vector_compute_dtype(dtype)
    outs = ex.outputs({
        "sum": (x.transpose() + y.transpose()).with_compute_dtype(compute).with_output_dtype(dtype),
        "diff": (x.transpose() - y.transpose()).with_compute_dtype(compute).with_output_dtype(dtype),
    })
    eq = outs.compile(device_num=0)

    shape = (35, 67)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(_make_matrix(shape, dtype, scale=0.002, bias=-0.25), dtype, stream),
        "y": _host_to_gpu(_make_matrix(shape, dtype, scale=-0.0015, bias=0.5), dtype, stream),
    }

    launch = _single_debug_fused_launch(eq, inputs_gpu)
    assert launch["launch"] == "FusedTiledTranspose"
    assert launch["outputs"] == "2"
    assert launch["logical_transpose"] == "1"
    assert int(launch["logical_slot_bytes"]) == expected_slot_bytes
    assert int(launch["tiled_pack"]) == expected_pack_scalars
    assert launch["logical_dense_packed_loads"] == "2"
    assert launch["logical_vectorized_outputs"] == "2"


@pytest.mark.cuda
def test_nested_transpose_scalar_chain_normalizes_and_is_numerical():
    x = ex.input("x")
    out = (x.transpose() * 0.5).transpose() + 1.0
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_np = np.arange(1, 1 + 5 * 7, dtype=np.float32).reshape(5, 7) * 0.01
    expected = x_np * 0.5 + 1.0
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_nested_transpose_full_tensor_chain_stitches_after_normalization():
    x = ex.input("x")
    y = ex.input("y")
    z = ex.input("z")
    out = ((x.transpose() + y).transpose() + z).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_np = np.arange(1, 1 + 5 * 7, dtype=np.float32).reshape(5, 7) * 0.01
    y_np = np.arange(1, 1 + 7 * 5, dtype=np.float32).reshape(7, 5) * -0.02 + 0.25
    z_np = np.full((5, 7), 0.125, dtype=np.float32)
    expected = (x_np.T + y_np).T + z_np
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
        "z": _host_to_gpu(z_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_nested_transpose_rhs_full_tensor_chain_stitches_after_normalization():
    x = ex.input("x")
    y = ex.input("y")
    z = ex.input("z")
    out = ((x + y.transpose()).transpose() + z).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_np = np.arange(1, 1 + 7 * 5, dtype=np.float32).reshape(7, 5) * 0.01
    y_np = np.arange(1, 1 + 5 * 7, dtype=np.float32).reshape(5, 7) * -0.02 + 0.25
    z_np = np.full((5, 7), 0.125, dtype=np.float32)
    expected = (x_np + y_np.T).T + z_np
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
        "z": _host_to_gpu(z_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_double_transpose_pair_normalizes_before_codegen():
    x = ex.input("x")
    y = ex.input("y")
    out = (x.transpose().transpose() + y).with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_np = np.arange(1, 1 + 5 * 7, dtype=np.float32).reshape(5, 7) * 0.01
    y_np = np.full((5, 7), 0.5, dtype=np.float32)
    expected = x_np + y_np
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_outer_transpose_of_two_transposed_inputs_normalizes_to_single_domain():
    x = ex.input("x")
    y = ex.input("y")
    out = (x.transpose() + y.transpose()).transpose().with_output_dtype(thor.DataType.fp32)
    eq = ex.compile(out, device_num=0)

    dtype = thor.DataType.fp32
    x_np = np.arange(1, 1 + 5 * 7, dtype=np.float32).reshape(5, 7) * 0.01
    y_np = np.arange(1, 1 + 5 * 7, dtype=np.float32).reshape(5, 7) * -0.02
    expected = x_np + y_np
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_transpose_rejects_rank1_tensor_at_stamp_time():
    x = ex.input("x")
    eq = ex.compile(x.transpose(), device_num=0)

    dtype = thor.DataType.fp32
    x_np = np.arange(1, 6, dtype=np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream)
    }

    with pytest.raises(RuntimeError, match="rank >= 2"):
        eq.stamp(inputs_gpu, stream)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.fp32])
def test_explicit_transpose_is_absorbed_into_matmul_stage(dtype: thor.DataType):
    a = ex.input("a")
    b = ex.input("b")
    eq = ex.compile(a.transpose() @ b, device_num=0)

    a_np = _make_matrix((3, 2), dtype, scale=0.125, bias=-0.5)
    b_np = _make_matrix((3, 4), dtype, scale=0.1, bias=0.25)
    expected = _cast_reference_to_storage_dtype_with_saturation(
        a_np.astype(np.float32).T @ b_np.astype(np.float32), dtype)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "a": _host_to_gpu(a_np, dtype, stream),
        "b": _host_to_gpu(b_np, dtype, stream),
    }

    stage_kinds = eq._debug_stage_kinds(inputs_gpu)
    assert stage_kinds == ["Matmul(op=MATMUL,lhsT=1,rhsT=0,auxT=0)"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.fp32])
def test_explicit_transpose_is_absorbed_into_operator_lowered_gemm_stage(dtype: thor.DataType):
    a = ex.input("a")
    b = ex.input("b")
    c = ex.input("c")
    eq = ex.compile(a @ b.transpose() + c, device_num=0)

    a_np = _make_matrix((2, 3), dtype, scale=0.125, bias=-0.5)
    b_np = _make_matrix((4, 3), dtype, scale=0.1, bias=0.25)
    c_np = _make_matrix((2, 4), dtype, scale=0.05, bias=-0.125)
    expected = _cast_reference_to_storage_dtype_with_saturation(
        a_np.astype(np.float32) @ b_np.astype(np.float32).T + c_np.astype(np.float32),
        dtype,
    )

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "a": _host_to_gpu(a_np, dtype, stream),
        "b": _host_to_gpu(b_np, dtype, stream),
        "c": _host_to_gpu(c_np, dtype, stream),
    }

    stage_kinds = eq._debug_stage_kinds(inputs_gpu)
    assert stage_kinds == ["Matmul(op=GEMM,lhsT=0,rhsT=1,auxT=0)"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.fp32])
def test_explicit_transpose_is_absorbed_into_explicit_gemm_stage(dtype: thor.DataType):
    a = ex.input("a")
    b = ex.input("b")
    c = ex.input("c")
    eq = ex.compile(ex.gemm(a.transpose(), b, c, alpha=1.25, beta=-0.5), device_num=0)

    a_np = _make_matrix((3, 2), dtype, scale=0.125, bias=-0.5)
    b_np = _make_matrix((3, 4), dtype, scale=0.1, bias=0.25)
    c_np = _make_matrix((2, 4), dtype, scale=0.05, bias=-0.125)
    expected = _cast_reference_to_storage_dtype_with_saturation(
        1.25 * (a_np.astype(np.float32).T @ b_np.astype(np.float32)) - 0.5 * c_np.astype(np.float32),
        dtype,
    )

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "a": _host_to_gpu(a_np, dtype, stream),
        "b": _host_to_gpu(b_np, dtype, stream),
        "c": _host_to_gpu(c_np, dtype, stream),
    }

    stage_kinds = eq._debug_stage_kinds(inputs_gpu)
    assert stage_kinds == ["Matmul(op=GEMM,lhsT=1,rhsT=0,auxT=0)"]

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp16, thor.DataType.bf16, thor.DataType.fp8_e4m3, thor.DataType.fp8_e5m2])
def test_auto_swizzle_logical_transpose_vectorized_downstream_lane_math_numerical(dtype: thor.DataType):
    x = ex.input("x")
    y = ex.input("y")

    out = ex.tanh(x.transpose() * 0.5 + y.transpose() * -0.25 + 0.125).with_output_dtype(dtype)
    eq = ex.compile(out, device_num=0)

    shape = (35, 67)
    x_np = _make_matrix(shape, dtype, scale=0.0015, bias=-0.2)
    y_np = _make_matrix(shape, dtype, scale=-0.001, bias=0.3)
    expected32 = np.tanh(x_np.astype(np.float32).T * 0.5 + y_np.astype(np.float32).T * -0.25 + 0.125)
    expected = _cast_reference_to_storage_dtype_with_saturation(expected32, dtype)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, dtype, stream),
        "y": _host_to_gpu(y_np, dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), dtype, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, dtype)


@pytest.mark.cuda
def test_auto_swizzle_logical_transpose_vectorized_downstream_uses_larger_dtype_for_mixed_fp8_bf16_numerical():
    x = ex.input("x")
    y = ex.input("y")

    out = ex.sqrt(x.transpose() + y.transpose() + 0.75).with_output_dtype(thor.DataType.bf16)
    eq = ex.compile(out, device_num=0)

    shape = (37, 65)
    x_dtype = thor.DataType.fp8_e4m3
    y_dtype = thor.DataType.bf16
    x_np = _make_matrix(shape, x_dtype, scale=0.001, bias=-0.1)
    y_np = _make_matrix(shape, y_dtype, scale=0.0015, bias=0.2)
    expected32 = np.sqrt(x_np.astype(np.float32).T + y_np.astype(np.float32).T + 0.75)
    expected = _cast_reference_to_storage_dtype_with_saturation(expected32, thor.DataType.bf16)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, x_dtype, stream),
        "y": _host_to_gpu(y_np, y_dtype, stream),
    }

    assert eq.output_shape(inputs_gpu) == list(expected.shape)
    assert eq._debug_stage_kinds(inputs_gpu) == ["FusedKernel"]

    stamped = eq.stamp(inputs_gpu, stream)
    assert stamped._debug_stage_kinds() == ["FusedKernel"]
    stamped.run()

    got = _copy_to_host(stamped.output(), thor.DataType.bf16, stream)
    assert got.shape == expected.shape
    _assert_close(got, expected, thor.DataType.bf16)


# Patterns the logical-transpose consumer used to refuse (plans/Thor_Ragged_Duplicates_And_Transpose_Swizzle_Review_2026-12-18.md).

def _ramp(shape, scale: float = 0.01, bias: float = -0.5) -> np.ndarray:
    return (np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) * scale + bias).astype(np.float32)


def _run_fp32(outputs: dict, arrays: dict[str, np.ndarray]):
    eq = ex.outputs({name: value.with_output_dtype(thor.DataType.fp32) for name, value in outputs.items()}).compile(device_num=0)
    stream = Stream(gpu_num=0)
    inputs_gpu = {name: _host_to_gpu(array, thor.DataType.fp32, stream) for name, array in arrays.items()}
    kinds = eq._debug_stage_kinds(inputs_gpu)
    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = {name: _copy_to_host(stamped.output(name), thor.DataType.fp32, stream) for name in outputs}
    return eq, inputs_gpu, kinds, got


def _assert_fp32_outputs(got: dict[str, np.ndarray], expected: dict[str, np.ndarray]):
    for name, want in expected.items():
        assert got[name].shape == want.shape, name
        _assert_close(got[name], want, thor.DataType.fp32)


@pytest.mark.cuda
def test_logical_transpose_consumer_reads_a_transposed_operand_shared_by_every_batch():
    # w^T [70, 45] broadcast across a's 3 batches: every block reads its tile from w's one matrix.
    a = _ramp((3, 70, 45), 0.003)
    w = _ramp((45, 70), -0.01, 0.1)
    eq, inputs_gpu, kinds, got = _run_fp32({"o": ex.input("a") * ex.input("w").transpose()}, {"a": a, "w": w})
    assert kinds == ["FusedKernel"]
    assert _single_debug_fused_launch(eq, inputs_gpu)["logical_transpose"] == "1"
    _assert_fp32_outputs(got, {"o": a * w.T})


@pytest.mark.cuda
@pytest.mark.parametrize("w_shape", [(3, 45, 70), (2, 1, 45, 70), (1, 45, 70)], ids=["missing_axis", "unit_axis", "unit_batch"])
def test_logical_transpose_consumer_maps_the_output_batch_onto_the_frontier_batch(w_shape):
    # Output [2, 3, 70, 45]: batch (i, j) reads w's matrix j, (i, 0) or 0, as numpy broadcasting does.
    a = _ramp((2, 3, 70, 45), 0.002)
    w = _ramp(w_shape, -0.01, 0.1)
    eq, inputs_gpu, kinds, got = _run_fp32({"o": ex.input("a") + ex.input("w").transpose() * 2.0}, {"a": a, "w": w})
    assert kinds == ["FusedKernel"]
    assert _single_debug_fused_launch(eq, inputs_gpu)["logical_transpose"] == "1"
    _assert_fp32_outputs(got, {"o": a + np.swapaxes(w, -1, -2) * 2.0})


@pytest.mark.cuda
def test_logical_transpose_consumer_reads_through_a_leading_unsqueeze():
    x = _ramp((50, 70))
    c = _ramp((3, 70, 50), 0.002)
    eq, inputs_gpu, kinds, got = _run_fp32({"o": ex.unsqueeze(ex.input("x").transpose(), 0) + ex.input("c")}, {"x": x, "c": c})
    assert kinds == ["FusedKernel"]
    assert _single_debug_fused_launch(eq, inputs_gpu)["logical_transpose"] == "1"
    _assert_fp32_outputs(got, {"o": x.T[None] + c})


@pytest.mark.cuda
def test_outputs_of_two_shapes_with_a_transpose_launch_one_broadcast_group_at_a_time():
    # The outputs share x, so they are one stage; exp(x^T) is [70, 50] and x * 2 is [50, 70]. One launch per shape.
    x = _ramp((50, 70))
    xi = ex.input("x")
    _, _, kinds, got = _run_fp32({"t": ex.exp(xi.transpose()), "d": xi * 2.0}, {"x": x})
    assert kinds == ["FusedKernel"]
    _assert_fp32_outputs(got, {"t": np.exp(x.T), "d": x * 2.0})


@pytest.mark.cuda
@pytest.mark.parametrize("b_shape", [(50,), (1,), (1, 50)], ids=["vector", "scalar_tensor", "row"])
def test_transpose_push_through_takes_a_lower_rank_operand_as_a_row(b_shape):
    # (x^T + b)^T normalizes to x + b^T, where b broadcast as a row of x^T: a vector is the row [1, K] (its transpose
    # [K, 1] moves no data), so the expression stays valid and is one kernel.
    x = _ramp((50, 70))
    b = _ramp(b_shape, 0.1)
    xi, bi = ex.input("x"), ex.input("b")
    _, _, kinds, got = _run_fp32({"o": (xi.transpose() + bi).transpose()}, {"x": x, "b": b})
    assert kinds == ["FusedKernel"]
    _assert_fp32_outputs(got, {"o": (x.T + b).T})


@pytest.mark.cuda
def test_transpose_push_through_reaches_a_transpose_under_an_elementwise_chain():
    # exp(x^T + y)^T is exp(x + y^T): one consumer kernel, where it was a consumer kernel and a transposed copy.
    x = _ramp((50, 70))
    y = _ramp((70, 50), -0.02, 0.25)
    eq, inputs_gpu, kinds, got = _run_fp32({"o": ex.exp(ex.input("x").transpose() + ex.input("y")).transpose()}, {"x": x, "y": y})
    assert kinds == ["FusedKernel"]
    assert _single_debug_fused_launch(eq, inputs_gpu)["logical_transpose"] == "1"
    _assert_fp32_outputs(got, {"o": np.exp(x.T + y).T})


@pytest.mark.cuda
def test_transpose_of_a_reshape_is_computed_then_transposed():
    flat = _ramp((50 * 70,))
    _, _, _, got = _run_fp32({"o": ex.input("x").reshape([50, 70]).transpose()}, {"x": flat})
    _assert_fp32_outputs(got, {"o": flat.reshape(50, 70).T})


@pytest.mark.cuda
def test_transpose_push_through_vector_operand_gradient_folds_back_to_the_vector():
    # d/db of sum((x^T + b)^T * g) is the sum of g over rows; b's gradient comes back as [K], not [K, 1].
    x_np = _ramp((5, 7))
    b_np = _ramp((5,), 0.1)
    g_np = _ramp((5, 7), 0.05, 0.3)
    upstream = "__grad_output"
    fwd = ex.compile((ex.input("x").transpose() + ex.input("b")).transpose(), device_num=0)
    bwd = fwd.compile_backward(["b"], error_input_name=upstream)
    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu(x_np, thor.DataType.fp32, stream),
        "b": _host_to_gpu(b_np, thor.DataType.fp32, stream),
        upstream: _host_to_gpu(g_np, thor.DataType.fp32, stream),
    }
    stamped = bwd.stamp(inputs_gpu, stream)
    # The row sums come back as [5, 1]; their transpose [1, 5] and its squeeze [5] move no bytes, so the reduction
    # writes b_grad itself, with no transpose or copy after it.
    assert stamped._debug_stage_kinds() == ["Reduction"]
    stamped.run()
    got = _copy_to_host(stamped.output("b_grad"), thor.DataType.fp32, stream)
    expected = g_np.sum(axis=1)
    assert got.shape == expected.shape
    _assert_close(got, expected, thor.DataType.fp32)
