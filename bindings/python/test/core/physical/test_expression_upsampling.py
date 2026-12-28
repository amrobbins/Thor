import itertools

import numpy as np
import pytest
import thor
from thor.physical import Expression as ex
from thor.physical import PhysicalTensor, Stream, Placement, DeviceType, numpy_dtypes


def _copy_numpy_to_gpu(arr: np.ndarray, dtype: thor.DataType, stream: Stream, gpu_num: int = 0) -> PhysicalTensor:
    host_desc = PhysicalTensor.Descriptor(dtype, list(arr.shape))
    host_tensor = PhysicalTensor(Placement(DeviceType.cpu, 0), host_desc)
    host_tensor.numpy()[...] = arr.astype(numpy_dtypes.from_thor(dtype), copy=False)
    gpu_tensor = PhysicalTensor(Placement(DeviceType.gpu, gpu_num), host_desc)
    gpu_tensor.copy_from_async(host_tensor, stream)
    return gpu_tensor


def _run_expr(expr, x: np.ndarray, dtype: thor.DataType, gpu_num: int = 0) -> np.ndarray:
    stream = Stream(gpu_num=gpu_num)
    stamped = ex.compile(expr, device_num=gpu_num).stamp({"x": _copy_numpy_to_gpu(x, dtype, stream, gpu_num=gpu_num)}, stream)
    stamped.run()
    output = stamped.output()
    host_tensor = PhysicalTensor(Placement(DeviceType.cpu, 0), output.get_descriptor())
    host_tensor.copy_from_async(output, stream)
    stream.synchronize()
    return host_tensor.numpy().copy()


def _taps(output, in_size, out_size, linear, align_corners):
    # The input positions an output is made from along one axis, with their weights.
    if not linear:
        return [(output * in_size // out_size, 1.0)]
    if align_corners:
        coordinate = output * (in_size - 1) / (out_size - 1) if out_size > 1 else 0.0
    else:
        coordinate = max(0.0, (output + 0.5) * in_size / out_size - 0.5)
    lower = min(int(np.floor(coordinate)), in_size - 1)
    upper = min(lower + 1, in_size - 1)
    return [(lower, 1.0 - (coordinate - lower)), (upper, coordinate - lower)]


def _upsample_reference(x, size, linear, align_corners):
    # x is [N, spatial..., C].
    rank = len(size)
    y = np.zeros((x.shape[0], *size, x.shape[-1]), dtype=np.float64)
    for o in itertools.product(*[range(n) for n in size]):
        axes = [_taps(o[a], x.shape[1 + a], size[a], linear, align_corners) for a in range(rank)]
        for corner in itertools.product(*axes):
            weight = np.prod([w for _, w in corner])
            y[(slice(None), *o, slice(None))] += weight * x[(slice(None), *[i for i, _ in corner], slice(None))]
    return y


_CASES = [
    # name, input dims [N, spatial..., C], scale, size, mode, align_corners
    ("nearest 2x", [2, 5, 4, 16], [2, 2], None, "nearest", False),
    ("nearest to a size", [2, 5, 4, 16], None, [8, 7], "nearest", False),
    ("nearest 3x, one spatial axis", [2, 9, 5], [3], None, "nearest", False),
    ("nearest 1x2x2, three spatial axes", [2, 3, 4, 3, 8], [1, 2, 2], None, "nearest", False),
    ("bilinear 2x", [2, 5, 4, 16], [2, 2], None, "linear", False),
    ("bilinear 2x, corners aligned", [2, 5, 4, 16], [2, 2], None, "linear", True),
    ("bilinear to a size", [2, 5, 4, 5], None, [8, 7], "linear", False),
    ("linear 2x, one spatial axis", [2, 9, 8], [2], None, "linear", False),
    ("trilinear 2x", [2, 3, 4, 3, 8], [2, 2, 2], None, "linear", False),
]


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [thor.DataType.fp32, thor.DataType.fp16])
@pytest.mark.parametrize("case", _CASES, ids=[c[0] for c in _CASES])
def test_expression_upsampling_matches_the_definition(case, dtype):
    _, dims, scale, size, mode, align_corners = case
    rng = np.random.default_rng(len(dims) * 131 + dims[1])
    x = rng.integers(-16, 17, size=dims).astype(np.float64) / 8.0
    output_size = size if size is not None else [dims[1 + a] * scale[a] for a in range(len(scale))]
    given = {"scale": scale} if scale is not None else {"size": size}
    actual = _run_expr(ex.input("x").upsample(**given, mode=mode, align_corners=align_corners), x, dtype).astype(np.float64)
    expected = _upsample_reference(x, output_size, mode == "linear", align_corners)
    assert actual.shape == expected.shape
    if mode == "nearest":
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.cuda
def test_expression_upsample_is_nearest_by_default():
    x = np.arange(2 * 3 * 2 * 4, dtype=np.float64).reshape(2, 3, 2, 4)
    actual = _run_expr(ex.input("x").upsample([2, 2]), x, thor.DataType.fp32)
    np.testing.assert_array_equal(actual, x.repeat(2, axis=1).repeat(2, axis=2))


def test_expression_upsample_refuses_what_is_not_well_formed():
    source = ex.input("x")
    with pytest.raises(ValueError):
        source.upsample()
    with pytest.raises(ValueError):
        source.upsample([2, 2], size=[8, 8])
    with pytest.raises(ValueError):
        source.upsample([])
    with pytest.raises(ValueError):
        source.upsample([2, 2, 2, 2])
    with pytest.raises(ValueError):
        source.upsample([2, 0])
    with pytest.raises(ValueError):
        source.upsample([2, 2], mode="bicubic")
    with pytest.raises(ValueError):
        source.upsample([2, 2], align_corners=True)
    with pytest.raises(TypeError):
        source.upsample(2)
