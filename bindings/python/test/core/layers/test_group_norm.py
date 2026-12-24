import json

import numpy as np
import pytest
import thor
from thor.physical import numpy_dtypes


def _net():
    return thor.Network("test_net_group_norm")


def _input_tensor(n: thor.Network, dims, dtype=thor.DataType.fp16):
    ni = thor.layers.NetworkInput(n, "input", dims, dtype)
    return ni.get_feature_output()


def _only_layer_architecture(n: thor.Network, layer_type: str):
    layers = [layer for layer in json.loads(n.get_architecture_json())["layers"] if layer["layer_type"] == layer_type]
    assert len(layers) == 1
    return layers[0]


def _cpu_tensor(values: np.ndarray, dtype: thor.DataType) -> thor.physical.PhysicalTensor:
    values = np.asarray(values, dtype=numpy_dtypes.from_thor(dtype), order="C")
    placement = thor.physical.Placement(thor.physical.DeviceType.cpu, 0)
    descriptor = thor.physical.PhysicalTensor.Descriptor(dtype, list(values.shape))
    tensor = thor.physical.PhysicalTensor(placement, descriptor)
    tensor.numpy()[...] = values
    return tensor


def _group_norm_reference(x: np.ndarray, groups: int, epsilon: float) -> np.ndarray:
    # Channels-last [N, spatial..., C]: a group is C / groups neighbouring channels, normalized over its channels and
    # every spatial position of one sample.
    x64 = x.astype(np.float64)
    batch, channels = x64.shape[0], x64.shape[-1]
    grouped = x64.reshape(batch, -1, groups, channels // groups)
    mean = grouped.mean(axis=(1, 3), keepdims=True)
    variance = ((grouped - mean) ** 2).mean(axis=(1, 3), keepdims=True)
    return ((grouped - mean) / np.sqrt(variance + epsilon)).reshape(x64.shape)


def _group_norm_reference_for_dtype(values: np.ndarray, groups: int, epsilon: float, dtype: thor.DataType) -> np.ndarray:
    # Match the values actually provided to Thor: _cpu_tensor stores the input in the requested dtype.
    quantized_values = np.asarray(values, dtype=numpy_dtypes.from_thor(dtype))
    return _group_norm_reference(quantized_values, groups, epsilon)


def _run_group_norm_network(values: np.ndarray, feature_dims, groups: int, dtype: thor.DataType, *, epsilon=1e-5) -> np.ndarray:
    dtype_name = str(dtype).split(".")[-1]
    n = thor.Network(f"test_net_group_norm_numerical_{dtype_name}_{len(feature_dims)}d_{groups}")
    x = _input_tensor(n, feature_dims, dtype)
    gn = thor.layers.GroupNorm(n, x, groups, epsilon=epsilon)
    thor.layers.NetworkOutput(n, "output", gn.get_feature_output(), dtype)

    placed = n.place(
        values.shape[0],
        inference_only=True,
        forced_devices=[0],
        forced_num_stamps_per_gpu=1,
    )
    outputs = placed.infer({"input": _cpu_tensor(values, dtype)})
    assert set(outputs.keys()) == {"output"}
    return np.array(outputs["output"].numpy(), copy=True)


def test_group_norm_constructs_and_output_preserves_shape_dtype():
    n = _net()
    x = _input_tensor(n, [16, 16, 64], thor.DataType.bf16)

    gn = thor.layers.GroupNorm(n, x, 32)

    assert isinstance(gn, thor.layers.GroupNorm)
    assert gn.get_channel_count() == 64
    assert gn.get_group_count() == 32
    assert gn.get_epsilon() == pytest.approx(1e-5)
    assert gn.get_parameter_data_type() == thor.DataType.fp32

    y = gn.get_feature_output()
    assert isinstance(y, thor.Tensor)
    assert y.get_dimensions() == x.get_dimensions()
    assert y.get_data_type() == x.get_data_type()


def test_group_norm_accepts_groups_keyword_and_serializes():
    n = _net()
    x = _input_tensor(n, [32, 48], thor.DataType.bf16)

    gn = thor.layers.GroupNorm(n, x, groups=6, epsilon=1e-4)
    assert gn.get_channel_count() == 48
    assert gn.get_group_count() == 6
    assert gn.get_epsilon() == pytest.approx(1e-4)

    arch = _only_layer_architecture(n, "group_norm")
    assert arch["channel_count"] == 48
    assert arch["group_count"] == 6
    assert arch["epsilon"] == pytest.approx(1e-4)
    assert "weights" in arch["parameters"]
    assert "biases" in arch["parameters"]


def test_group_norm_accepts_inputs_without_spatial_dimensions():
    n = _net()
    x = _input_tensor(n, [64], thor.DataType.fp32)
    gn = thor.layers.GroupNorm(n, x, 8)
    assert gn.get_feature_output().get_dimensions() == x.get_dimensions()


def test_group_norm_rejects_groups_that_do_not_divide_the_channels():
    n = _net()
    x = _input_tensor(n, [16, 16, 48], thor.DataType.fp16)

    with pytest.raises((RuntimeError, ValueError), match="groups"):
        thor.layers.GroupNorm(n, x, 32)

    with pytest.raises((RuntimeError, ValueError), match="groups"):
        thor.layers.GroupNorm(n, x, 96)

    with pytest.raises((RuntimeError, ValueError), match="groups"):
        thor.layers.GroupNorm(n, x, 0)


def test_group_norm_rejects_bad_epsilon():
    n = _net()
    x = _input_tensor(n, [16, 16, 8], thor.DataType.fp16)

    with pytest.raises(ValueError, match="epsilon must be > 0"):
        thor.layers.GroupNorm(n, x, 2, epsilon=0.0)

    with pytest.raises(ValueError, match="epsilon must be > 0"):
        thor.layers.GroupNorm(n, x, 2, epsilon=-1e-5)


def test_group_norm_rejects_unsupported_dtypes():
    n = _net()
    x = _input_tensor(n, [16, 16, 8], thor.DataType.fp16)

    with pytest.raises((RuntimeError, ValueError), match="fp32"):
        thor.layers.GroupNorm(n, x, 2, parameter_data_type=thor.DataType.fp16)

    n2 = thor.Network("test_net_group_norm_int")
    int_x = _input_tensor(n2, [16, 16, 8], thor.DataType.int32)
    with pytest.raises((RuntimeError, ValueError), match="dtype"):
        thor.layers.GroupNorm(n2, int_x, 2)


def test_group_norm_rejects_wrong_types_and_arity():
    n = _net()
    x = _input_tensor(n, [16, 16, 8], thor.DataType.fp16)

    with pytest.raises(TypeError):
        thor.layers.GroupNorm()

    with pytest.raises(TypeError):
        thor.layers.GroupNorm(n, x)  # groups is required

    with pytest.raises(TypeError):
        thor.layers.GroupNorm("not a network", x, 2)

    with pytest.raises(TypeError):
        thor.layers.GroupNorm(n, "not a tensor", 2)

    with pytest.raises(TypeError):
        thor.layers.GroupNorm(n, x, "two")

    with pytest.raises(TypeError):
        thor.layers.GroupNorm(n, x, -2)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype,atol,rtol", [
    (thor.DataType.fp16, 2.0e-3, 2.0e-3),
    (thor.DataType.bf16, 1.6e-2, 1.6e-2),
    (thor.DataType.fp32, 2.5e-5, 2.5e-5),
])
@pytest.mark.parametrize("groups", [1, 4, 16])
def test_group_norm_forward_matches_numpy_2d_spatial(dtype, atol, rtol, groups):
    # Channels with different offsets and spreads inside a group, so the statistics are a group's and not a channel's.
    batch, height, width, channels = 3, 6, 5, 16
    base = (np.arange(batch * height * width * channels, dtype=np.float32).reshape(batch, height, width, channels) % 19 - 9.0) / 4.0
    channel_offset = (np.arange(channels, dtype=np.float32) % 5) * 0.75
    channel_spread = 0.5 + (np.arange(channels, dtype=np.float32) % 3) * 0.5
    values = base * channel_spread + channel_offset

    actual = _run_group_norm_network(values, [height, width, channels], groups, dtype)
    expected = _group_norm_reference_for_dtype(values, groups, 1e-5, dtype)

    np.testing.assert_allclose(actual.astype(np.float64), expected, atol=atol, rtol=rtol)


@pytest.mark.cuda
def test_group_norm_with_a_group_a_channel_matches_instance_norm():
    dtype = thor.DataType.fp32
    values = (np.arange(2 * 7 * 12, dtype=np.float32).reshape(2, 7, 12) % 13 - 6.0) / 3.0

    group = _run_group_norm_network(values, [7, 12], 12, dtype)

    n = thor.Network("test_net_group_norm_vs_instance_norm")
    x = _input_tensor(n, [7, 12], dtype)
    inn = thor.layers.InstanceNorm(n, x)
    thor.layers.NetworkOutput(n, "output", inn.get_feature_output(), dtype)
    placed = n.place(values.shape[0], inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    instance = np.array(placed.infer({"input": _cpu_tensor(values, dtype)})["output"].numpy(), copy=True)

    np.testing.assert_array_equal(group, instance)


@pytest.mark.cuda
def test_group_norm_forward_without_spatial_dimensions():
    dtype = thor.DataType.fp32
    values = ((np.arange(5 * 24, dtype=np.float32).reshape(5, 24) * 7) % 23 - 11.0) / 5.0

    actual = _run_group_norm_network(values, [24], 4, dtype)
    expected = _group_norm_reference_for_dtype(values, 4, 1e-5, dtype)

    np.testing.assert_allclose(actual.astype(np.float64), expected, atol=2.5e-5, rtol=2.5e-5)
