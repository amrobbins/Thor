import json
import math

import numpy as np
import pytest
import thor


def _cpu_tensor(values: np.ndarray, dtype: thor.DataType) -> thor.physical.PhysicalTensor:
    values = np.asarray(values, dtype=thor.physical.numpy_dtypes.from_thor(dtype), order="C")
    placement = thor.physical.Placement(thor.physical.DeviceType.cpu, 0)
    descriptor = thor.physical.PhysicalTensor.Descriptor(dtype, list(values.shape))
    tensor = thor.physical.PhysicalTensor(placement, descriptor)
    tensor.numpy()[...] = values
    return tensor


def _only_layer_architecture(n: thor.Network, layer_type: str):
    layers = [layer for layer in json.loads(n.get_architecture_json())["layers"] if layer["layer_type"] == layer_type]
    assert len(layers) == 1
    return layers[0]


def test_scale_gradient_constructs_and_serializes_scale():
    n = thor.Network("test_net_scale_gradient_constructs")
    x_in = thor.layers.NetworkInput(n, "input", [4], thor.DataType.fp32)

    scale = thor.layers.ScaleGradient(n, x_in.get_feature_output(), 0.125)

    assert isinstance(scale, thor.layers.ScaleGradient)
    assert scale.get_scale() == pytest.approx(0.125)
    y = scale.get_feature_output()
    assert isinstance(y, thor.Tensor)
    assert y.get_dimensions() == [4]
    assert y.get_data_type() == thor.DataType.fp32
    assert y != x_in.get_feature_output()

    arch = _only_layer_architecture(n, "scale_gradient")
    assert arch["feature_input"]["id"] == x_in.get_feature_output().get_id()
    assert arch["feature_output"]["id"] == y.get_id()
    assert arch["scale"] == pytest.approx(0.125)


@pytest.mark.cuda
def test_scale_gradient_forward_is_identity_alias():
    n = thor.Network("test_net_scale_gradient_forward_identity")
    dtype = thor.DataType.fp32
    x_in = thor.layers.NetworkInput(n, "input", [4], dtype)
    scale = thor.layers.ScaleGradient(n, x_in.get_feature_output(), -0.5)
    thor.layers.NetworkOutput(n, "output", scale.get_feature_output(), dtype)

    values = np.array([[1.0, -2.0, 3.5, 4.25], [-5.0, 6.0, -7.25, 8.5]], dtype=np.float32)
    placed = n.place(values.shape[0], inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    outputs = placed.infer({"input": _cpu_tensor(values, dtype)})

    assert set(outputs.keys()) == {"output"}
    np.testing.assert_allclose(np.array(outputs["output"].numpy(), copy=True), values, rtol=0.0, atol=0.0)


def test_scale_gradient_save_load_round_trip_preserves_scale(tmp_path):
    name = "test_net_scale_gradient_round_trip"
    n = thor.Network(name)
    dtype = thor.DataType.fp32
    x_in = thor.layers.NetworkInput(n, "input", [4], dtype)
    scale = thor.layers.ScaleGradient(n, x_in.get_feature_output(), 0.2)
    thor.layers.NetworkOutput(n, "output", scale.get_feature_output(), dtype)

    save_dir = tmp_path / "scale_gradient_model"
    n.save(str(save_dir), overwrite=False)

    loaded = thor.Network(name)
    loaded.load(str(save_dir))
    arch = json.loads(loaded.get_architecture_json())
    layers = [layer for layer in arch["layers"] if layer["layer_type"] == "scale_gradient"]
    assert len(layers) == 1
    assert layers[0]["scale"] == pytest.approx(0.2)


def test_scale_gradient_accepts_zero_and_negative_scales():
    n = thor.Network("test_net_scale_gradient_signed_scales")
    x_in = thor.layers.NetworkInput(n, "input", [4], thor.DataType.fp32)
    zero = thor.layers.ScaleGradient(n, x_in.get_feature_output(), 0.0)
    negative = thor.layers.ScaleGradient(n, zero.get_feature_output(), -1.0)
    assert zero.get_scale() == pytest.approx(0.0)
    assert negative.get_scale() == pytest.approx(-1.0)


def test_scale_gradient_rejects_wrong_types_arity_and_nonfinite_scale():
    n = thor.Network("test_net_scale_gradient_bad_args")
    x_in = thor.layers.NetworkInput(n, "input", [4], thor.DataType.fp32)

    with pytest.raises(TypeError):
        thor.layers.ScaleGradient()

    with pytest.raises(TypeError):
        thor.layers.ScaleGradient(n)

    with pytest.raises(TypeError):
        thor.layers.ScaleGradient("not a network", x_in.get_feature_output(), 0.5)

    with pytest.raises(TypeError):
        thor.layers.ScaleGradient(n, "not a tensor", 0.5)

    for value in (math.inf, -math.inf, math.nan):
        with pytest.raises(Exception):
            thor.layers.ScaleGradient(n, x_in.get_feature_output(), value)


def _physical_ragged(values: np.ndarray, offsets: np.ndarray, dtype: thor.DataType = thor.DataType.fp32):
    return thor.physical.PhysicalRaggedTensor(
        _cpu_tensor(values, dtype),
        _cpu_tensor(offsets, thor.DataType.uint32),
        max_values_per_row=8,
    )


def test_scale_gradient_accepts_ragged_tensor_and_preserves_partition():
    n = thor.Network("test_ragged_scale_gradient_build")
    x = thor.layers.RaggedNetworkInput(
        n,
        "tokens",
        thor.DataType.fp32,
        [4],
        max_values_per_row=8,
        offsets_data_type=thor.DataType.uint32,
    )
    scale = thor.layers.ScaleGradient(n, x, -0.5)
    y = scale.get_feature_output()

    assert scale.get_use_ragged() is True
    assert isinstance(y, thor.RaggedTensor)
    assert y.row_partition_token == x.row_partition_token
    assert y.max_values_per_row == 8
    assert scale.get_scale() == pytest.approx(-0.5)

    arch = _only_layer_architecture(n, "scale_gradient")
    assert arch["use_ragged"] is True
    assert "ragged_feature_input" not in arch and "ragged_feature_output" not in arch
    assert arch["row_partition"]["id"] == x.row_partition_token.get_id()


@pytest.mark.cuda
def test_ragged_scale_gradient_forward_is_identity():
    n = thor.Network("test_ragged_scale_gradient_forward")
    x = thor.layers.RaggedNetworkInput(
        n,
        "tokens",
        thor.DataType.fp32,
        [4],
        max_values_per_row=8,
        offsets_data_type=thor.DataType.uint32,
    )
    scale = thor.layers.ScaleGradient(n, x, -0.5)
    thor.layers.RaggedNetworkOutput(n, "output", scale.get_feature_output())

    values = np.arange((3 * 8) * 4, dtype=np.float32).reshape(3 * 8, 4) / 7.0
    offsets = np.array([0, 2, 2, 7], dtype=np.uint32)
    placed = n.place(3, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    result = placed.infer({"tokens": _physical_ragged(values, offsets)})["output"]

    assert np.array_equal(result.offsets.numpy(), offsets)
    np.testing.assert_array_equal(np.array(result.values.numpy(), copy=True)[: offsets[-1]], values[: offsets[-1]])


def test_ragged_scale_gradient_save_load_preserves_partition_metadata(tmp_path):
    name = "test_ragged_scale_gradient_round_trip"
    n = thor.Network(name)
    x = thor.layers.RaggedNetworkInput(
        n,
        "tokens",
        thor.DataType.fp32,
        [4],
        max_values_per_row=8,
        offsets_data_type=thor.DataType.uint32,
    )
    scale = thor.layers.ScaleGradient(n, x, 0.25)
    thor.layers.RaggedNetworkOutput(n, "output", scale.get_feature_output())

    save_dir = tmp_path / "ragged_scale_gradient_model"
    n.save(str(save_dir), overwrite=False)

    loaded = thor.Network(name)
    loaded.load(str(save_dir))
    arch = _only_layer_architecture(loaded, "scale_gradient")
    assert arch["use_ragged"] is True
    assert "ragged_feature_input" not in arch and "ragged_feature_output" not in arch
    assert arch["row_partition"]["dimensions"] == [1]
    assert arch["feature_input"]["dimensions"][0] == 8
    assert arch["scale"] == pytest.approx(0.25)
