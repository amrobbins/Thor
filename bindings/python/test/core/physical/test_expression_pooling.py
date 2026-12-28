import itertools

import numpy as np
import pytest
import thor
from thor.physical import Expression as ex
from thor.physical import PhysicalTensor, Stream, Placement, DeviceType, numpy_dtypes


def _copy_numpy_to_gpu(arr: np.ndarray, dtype: thor.DataType, stream: Stream, gpu_num: int = 0) -> PhysicalTensor:
    cpu_placement = Placement(DeviceType.cpu, 0)
    gpu_placement = Placement(DeviceType.gpu, gpu_num)

    host_desc = PhysicalTensor.Descriptor(dtype, list(arr.shape))
    host_tensor = PhysicalTensor(cpu_placement, host_desc)
    host_tensor.numpy()[...] = arr.astype(numpy_dtypes.from_thor(dtype), copy=False)

    gpu_tensor = PhysicalTensor(gpu_placement, host_desc)
    gpu_tensor.copy_from_async(host_tensor, stream)
    return gpu_tensor


def _copy_gpu_to_numpy(tensor: PhysicalTensor, stream: Stream) -> np.ndarray:
    cpu_placement = Placement(DeviceType.cpu, 0)
    host_tensor = PhysicalTensor(cpu_placement, tensor.get_descriptor())
    host_tensor.copy_from_async(tensor, stream)
    stream.synchronize()
    return host_tensor.numpy().copy()


def _run_expr(expr, x: np.ndarray, dtype: thor.DataType, gpu_num: int = 0) -> np.ndarray:
    stream = Stream(gpu_num=gpu_num)
    gpu_inputs = {"x": _copy_numpy_to_gpu(x, dtype, stream, gpu_num=gpu_num)}
    eq = ex.compile(expr, device_num=gpu_num)
    stamped = eq.stamp(gpu_inputs, stream)
    stamped.run()
    return _copy_gpu_to_numpy(stamped.output(), stream)


def _eighths(shape, seed):
    # Eighths between -2 and 2: exact in fp16 and fp32, with equal values among them.
    rng = np.random.default_rng(seed)
    return rng.integers(-16, 17, size=shape).astype(np.float64) / 8.0


def _pool_reference(x, average, window, stride, before, after):
    # x is [N, spatial..., C]. Padding is not part of a window.
    rank = len(window)
    spatial = x.shape[1:1 + rank]
    out = [1 + (spatial[a] + before[a] + after[a] - window[a]) // stride[a] for a in range(rank)]
    y = np.zeros((x.shape[0], *out, x.shape[-1]), dtype=np.float64)
    for o in itertools.product(*[range(n) for n in out]):
        slices = []
        for a in range(rank):
            first = o[a] * stride[a] - before[a]
            slices.append(slice(max(first, 0), min(first + window[a], spatial[a])))
        inside = x[(slice(None), *slices, slice(None))].reshape(x.shape[0], -1, x.shape[-1])
        y[(slice(None), *o, slice(None))] = inside.mean(axis=1) if average else inside.max(axis=1)
    return y


_CASES = [
    # name, average, input dims [N, spatial..., C], window, stride, padding before, padding after
    ("max 3x3 /2 pad 1", False, [2, 9, 8, 16], [3, 3], [2, 2], [1, 1], [1, 1]),
    ("max 2x2 /2", False, [2, 8, 6, 16], [2, 2], [2, 2], [0, 0], [0, 0]),
    ("max 2x3 /3,2 uneven padding", False, [2, 7, 9, 5], [2, 3], [3, 2], [1, 0], [0, 2]),
    ("avg 3x3 /1 pad 1", True, [2, 6, 5, 16], [3, 3], [1, 1], [1, 1], [1, 1]),
    ("avg 2x2 /2", True, [2, 8, 6, 16], [2, 2], [2, 2], [0, 0], [0, 0]),
    ("max 3 /2 pad 1, one spatial axis", False, [2, 19, 8], [3], [2], [1], [1]),
    ("avg 4 /2 pad 1 and 2, one spatial axis", True, [2, 17, 5], [4], [2], [1], [2]),
    ("max 3x3x3 /2 pad 1, three spatial axes", False, [2, 5, 7, 6, 8], [3, 3, 3], [2, 2, 2], [1, 1, 1], [1, 1, 1]),
    ("avg 3x3x3 /1 pad 1, three spatial axes", True, [2, 4, 5, 5, 8], [3, 3, 3], [1, 1, 1], [1, 1, 1], [1, 1, 1]),
]


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp32, thor.DataType.fp16])
@pytest.mark.parametrize("case", _CASES, ids=[c[0] for c in _CASES])
def test_expression_pooling_matches_the_definition(case, dtype):
    _, average, dims, window, stride, before, after = case
    x = _eighths(dims, seed=len(dims) * 131 + dims[1])
    source = ex.input("x")
    if average:
        expr = source.average_pool(window, stride=stride, padding=before, padding_after=after)
    else:
        expr = source.max_pool(window, stride=stride, padding=before, padding_after=after)
    actual = _run_expr(expr, x, dtype).astype(np.float64)
    expected = _pool_reference(x, average, window, stride, before, after)
    assert actual.shape == expected.shape
    if average:
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)
    else:
        # A maximum is one of its inputs.
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.cuda
def test_expression_pooling_defaults_to_stride_one_without_padding():
    x = _eighths([2, 6, 5, 8], seed=5)
    source = ex.input("x")
    actual = _run_expr(source.max_pool([3, 2]), x, thor.DataType.fp32).astype(np.float64)
    np.testing.assert_array_equal(actual, _pool_reference(x, False, [3, 2], [1, 1], [0, 0], [0, 0]))
    # A padding given alone is on both sides of each axis.
    actual = _run_expr(source.average_pool([3, 3], padding=[1, 1]), x, thor.DataType.fp32).astype(np.float64)
    np.testing.assert_allclose(actual, _pool_reference(x, True, [3, 3], [1, 1], [1, 1], [1, 1]), rtol=1e-5, atol=1e-5)


def test_expression_pooling_refuses_windows_that_are_not_well_formed():
    source = ex.input("x")
    with pytest.raises(ValueError):
        source.max_pool([])
    with pytest.raises(ValueError):
        source.max_pool([2, 2, 2, 2])
    with pytest.raises(ValueError):
        source.max_pool([2, 0])
    with pytest.raises(ValueError):
        source.average_pool([2, 2], stride=[2])
    with pytest.raises(ValueError):
        source.average_pool([2, 2], stride=[2, 0])
    with pytest.raises(ValueError):
        source.max_pool([2, 2], padding=[2, 0])
    with pytest.raises(ValueError):
        source.max_pool([2, 2], padding_after=[1, 1])
    with pytest.raises(TypeError):
        source.max_pool(2)
