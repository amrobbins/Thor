import json

import numpy as np
import pytest
import thor

nearest = thor.layers.Upsample.Mode.nearest
linear = thor.layers.Upsample.Mode.linear


def _net(name: str = "test_net_upsample"):
    return thor.Network(name)


def _only_layer_architecture(n: thor.Network, layer_type: str):
    layers = [layer for layer in json.loads(n.get_architecture_json())["layers"] if layer["layer_type"] == layer_type]
    assert len(layers) == 1
    return layers[0]


def _taps(size: int, output: int, mode, align_corners: bool) -> np.ndarray:
    """The [output, size] weights of an upsampling along an axis, from its definition."""
    weights = np.zeros((output, size))
    for o in range(output):
        if mode == nearest:
            weights[o, o * size // output] = 1.0
            continue
        if align_corners:
            at = o * (size - 1) / (output - 1) if output > 1 else 0.0
        else:
            at = min(max((o + 0.5) * size / output - 0.5, 0.0), size - 1)
        lower = min(int(np.floor(at)), size - 1)
        weights[o, lower] += 1.0 - (at - lower)
        weights[o, min(lower + 1, size - 1)] += at - lower
    return weights


def _reference(values: np.ndarray, output_size, mode, align_corners: bool) -> np.ndarray:
    result = values.astype(np.float64)
    for axis, output in enumerate(output_size, start=1):
        weights = _taps(values.shape[axis], output, mode, align_corners)
        result = np.moveaxis(np.tensordot(weights, result, axes=(1, axis)), 0, axis)
    return result


def _run(values: np.ndarray, **arguments) -> np.ndarray:
    dtype = thor.DataType.fp32
    n = _net("test_net_upsample_run")
    x = thor.layers.NetworkInput(n, "input", list(values.shape[1:]), dtype).get_feature_output()
    up = thor.layers.Upsample(n, x, **arguments)
    thor.layers.NetworkOutput(n, "output", up.get_feature_output(), dtype)
    placed = n.place(values.shape[0], inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    descriptor = thor.physical.PhysicalTensor.Descriptor(dtype, list(values.shape))
    host = thor.physical.PhysicalTensor(thor.physical.Placement(thor.physical.DeviceType.cpu, 0), descriptor)
    host.numpy()[...] = values
    return np.array(placed.infer({"input": host})["output"].numpy(), copy=True)


def test_upsample_by_whole_factors_repeats_by_default():
    n = _net()
    up = thor.layers.Upsample(n, thor.Tensor([32, 24, 64], thor.DataType.bf16), [2, 3])
    assert isinstance(up, thor.layers.Upsample)
    assert up.get_mode() == nearest
    assert up.get_align_corners() is False
    assert up.get_spatial_rank() == 2
    assert up.get_scale() == [2, 3]
    assert up.get_output_size() == [64, 72]
    assert up.get_output_dimensions() == [64, 72, 64]
    assert up.get_feature_output().get_dimensions() == [64, 72, 64]
    assert up.get_feature_output().get_data_type() == thor.DataType.bf16


@pytest.mark.parametrize("dims,size", [([19, 8], [30]), ([13, 13, 16], [25, 25]), ([4, 5, 6, 8], [2, 10, 13])])
def test_upsample_takes_its_rank_from_its_input(dims, size):
    up = thor.layers.Upsample(_net(), thor.Tensor(dims, thor.DataType.fp16), output_size=size, mode=linear, align_corners=True)
    assert up.get_spatial_rank() == len(size)
    assert up.get_scale() is None
    assert up.get_output_size() == size
    assert up.get_output_dimensions() == size + [dims[-1]]
    assert up.get_mode() == linear
    assert up.get_align_corners() is True


def test_upsample_records_its_factors_or_its_size():
    n = _net()
    x = thor.layers.NetworkInput(n, "input", [8, 8, 4], thor.DataType.fp32).get_feature_output()
    thor.layers.Upsample(n, x, scale=[2, 2])
    record = _only_layer_architecture(n, "upsample")
    assert record["version"] == "1.0.0"
    assert record["mode"] == "nearest"
    assert record["align_corners"] is False
    assert record["scale"] == [2, 2]
    assert "output_size" not in record

    n = _net()
    x = thor.layers.NetworkInput(n, "input", [8, 8, 4], thor.DataType.fp32).get_feature_output()
    thor.layers.Upsample(n, x, output_size=[15, 9], mode=linear)
    record = _only_layer_architecture(n, "upsample")
    assert record["mode"] == "linear"
    assert record["output_size"] == [15, 9]
    assert "scale" not in record


def test_upsample_rejects_what_is_not_an_upsampling():
    n = _net()
    x = thor.Tensor([8, 8, 4], thor.DataType.fp32)
    with pytest.raises(ValueError, match=r"either scale, .* or output_size"):
        thor.layers.Upsample(n, x)
    with pytest.raises(ValueError, match=r"either scale, .* or output_size"):
        thor.layers.Upsample(n, x, scale=[2, 2], output_size=[16, 16])
    with pytest.raises(ValueError, match=r"an entry of its scale or output size for each"):
        thor.layers.Upsample(n, x, [2])
    with pytest.raises(ValueError, match=r"an entry of its scale or output size for each"):
        thor.layers.Upsample(n, thor.Tensor([4], thor.DataType.fp32), [])
    with pytest.raises(ValueError, match=r"along spatial axis 1 is from 1"):
        thor.layers.Upsample(n, x, [2, 0])
    with pytest.raises(ValueError, match=r"along spatial axis 0 is from 1"):
        thor.layers.Upsample(n, x, output_size=[0, 4])
    with pytest.raises(ValueError, match=r"aligns the corners of a linear upsampling"):
        thor.layers.Upsample(n, x, [2, 2], align_corners=True)
    with pytest.raises(ValueError, match=r"fp32, fp16 or bf16"):
        thor.layers.Upsample(n, thor.Tensor([8, 8, 4], thor.DataType.int32), [2, 2])


def test_upsample_rejects_wrong_types():
    n = _net()
    x = thor.Tensor([8, 8, 4], thor.DataType.fp32)
    with pytest.raises(TypeError):
        thor.layers.Upsample(n, x, 2)  # the factors are a list at every rank
    with pytest.raises(TypeError):
        thor.layers.Upsample(n, x, [1.5, 1.5])
    with pytest.raises(TypeError):
        thor.layers.Upsample(n, x, [2, 2], mode="nearest")
    with pytest.raises(TypeError):
        thor.layers.Upsample("not a network", x, [2, 2])


@pytest.mark.cuda
@pytest.mark.parametrize("arguments,size,mode,align_corners", [
    ({"scale": [2, 2]}, [12, 10], nearest, False),
    ({"output_size": [11, 7]}, [11, 7], nearest, False),
    ({"scale": [2, 2], "mode": linear}, [12, 10], linear, False),
    ({"output_size": [11, 7], "mode": linear, "align_corners": True}, [11, 7], linear, True),
])
def test_upsample_infers_the_definition(arguments, size, mode, align_corners):
    values = (np.arange(3 * 6 * 5 * 8, dtype=np.float32).reshape(3, 6, 5, 8) * 7 % 31 - 15.0) / 8.0
    np.testing.assert_allclose(_run(values, **arguments), _reference(values, size, mode, align_corners), atol=1e-5, rtol=1e-5)
