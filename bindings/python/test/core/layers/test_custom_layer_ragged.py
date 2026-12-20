import numpy as np
import pytest

import thor


BATCH_SIZE = 3
MAX_VALUES_PER_ROW = 3
CAPACITY = BATCH_SIZE * MAX_VALUES_PER_ROW
FEATURES = 4
OFFSETS = np.asarray([0, 3, 3, 5], dtype=np.uint32)


def _cpu_tensor(values: np.ndarray, dtype: thor.DataType) -> thor.physical.PhysicalTensor:
    values = np.asarray(values, dtype=thor.physical.numpy_dtypes.from_thor(dtype), order="C")
    placement = thor.physical.Placement(thor.physical.DeviceType.cpu, 0)
    descriptor = thor.physical.PhysicalTensor.Descriptor(dtype, list(values.shape))
    tensor = thor.physical.PhysicalTensor(placement, descriptor)
    tensor.numpy()[...] = values
    return tensor


def _physical_ragged(values: np.ndarray) -> thor.physical.PhysicalRaggedTensor:
    return thor.physical.PhysicalRaggedTensor(
        _cpu_tensor(values, thor.DataType.fp32),
        _cpu_tensor(OFFSETS, thor.DataType.uint32),
        max_values_per_row=MAX_VALUES_PER_ROW,
    )


def _ragged_input(network: thor.Network, name: str = "history") -> thor.RaggedTensor:
    return thor.layers.RaggedNetworkInput(
        network,
        name,
        thor.DataType.fp32,
        [FEATURES],
        max_values_per_row=MAX_VALUES_PER_ROW,
        offsets_data_type=thor.DataType.uint32,
    )


def test_python_custom_layer_ragged_single_input_preserves_partition_and_logical_specs():
    network = thor.Network("python-custom-layer-ragged-single")
    history = _ragged_input(network)
    seen_specs: list[tuple[list[int], thor.DataType]] = []

    def output_specs(context: thor.layers.CustomLayerSpecContext):
        spec = context.input_spec("feature_input")
        seen_specs.append((spec.shape, spec.dtype))
        return {"feature_output": thor.layers.TensorSpec([FEATURES], thor.DataType.fp32)}

    def build(context: thor.layers.CustomLayerRaggedBuildContext):
        x = context.ragged("feature_input")
        assert isinstance(x, thor.physical.RaggedExpression)
        assert x.trailing_dimensions == [FEATURES]
        assert x.max_values_per_row == MAX_VALUES_PER_ROW
        return {"feature_output": x.map_values(lambda v: -thor.physical.Expression.expm1(-v))}

    layer = thor.layers.CustomLayer(
        network=network,
        inputs=history,
        build=build,
        output_specs=output_specs,
    )

    assert layer.use_ragged is True
    assert seen_specs == [([FEATURES], thor.DataType.fp32)]
    assert isinstance(layer["feature_output"], thor.RaggedTensor)
    assert layer["feature_output"].trailing_dimensions == [FEATURES]
    assert layer["feature_output"].values.get_dimensions() == [MAX_VALUES_PER_ROW, FEATURES]
    assert layer["feature_output"].shares_partition_with(history)
    assert layer["feature_output"].row_partition_token == history.row_partition_token
    assert isinstance(layer.outputs["feature_output"], thor.RaggedTensor)
    assert layer.get_input_interface()["feature_input"] == history
    assert layer.get_output_interface({"feature_input": history})["feature_output"] == layer["feature_output"]


def test_python_custom_layer_ragged_beside_dense_inputs_and_outputs():
    network = thor.Network("python-custom-layer-ragged-mixed")
    dense = thor.layers.NetworkInput(network, "dense", [FEATURES], thor.DataType.fp32).get_feature_output()
    ragged = _ragged_input(network, "ragged")

    def build(context: thor.layers.CustomLayerRaggedBuildContext):
        assert context.is_ragged("ragged") and not context.is_ragged("dense")
        with pytest.raises(ValueError, match="is ragged"):
            context.input("ragged")
        return {"ragged_out": context.ragged("ragged") * 2.0, "dense_out": context.input("dense") * 3.0}

    layer = thor.layers.CustomLayer(network=network, inputs={"dense": dense, "ragged": ragged}, build=build)

    assert layer.use_ragged is True
    assert isinstance(layer["ragged_out"], thor.RaggedTensor)
    assert layer["ragged_out"].shares_partition_with(ragged)
    assert isinstance(layer["dense_out"], thor.Tensor)
    assert layer["dense_out"].get_dimensions() == [FEATURES]
    assert set(layer.get_input_interface().keys()) == {"dense", "ragged"}

    with pytest.raises(ValueError, match="must name the outputs"):
        thor.layers.CustomLayer(
            network=network, inputs={"dense": dense, "ragged": ragged}, output_names=["other"], build=build
        )


@pytest.mark.cuda
def test_python_custom_layer_ragged_multi_input_multi_output_and_parameter_place():
    network = thor.Network("python-custom-layer-ragged-mimo-parameter")
    history = _ragged_input(network)
    activated = thor.activations.Relu().add_to_network(network, history)
    scale = thor.parameters.ParameterSpecification(
        name="scale",
        shape=[FEATURES],
        dtype=thor.DataType.fp32,
        trainable=True,
    )

    def output_specs(context: thor.layers.CustomLayerSpecContext):
        assert context.input_spec("lhs").shape == [FEATURES]
        assert context.input_spec("rhs").shape == [FEATURES]
        return {
            "wide": thor.layers.TensorSpec([FEATURES], thor.DataType.fp32),
            "narrow": thor.layers.TensorSpec([2], thor.DataType.fp32),
        }

    def build(context: thor.layers.CustomLayerRaggedBuildContext):
        lhs = context.ragged("lhs")
        rhs = context.ragged("rhs")
        scale_expr = context.param("scale")
        shared = (lhs + rhs) * scale_expr
        return {
            "wide": shared,
            "narrow": shared.slice_last_dimension(1, 2),
        }

    layer = thor.layers.CustomLayer(
        network=network,
        inputs={"lhs": history, "rhs": activated},
        output_names=["wide", "narrow"],
        parameters=[scale],
        build=build,
        output_specs=output_specs,
    )

    wide = layer["wide"]
    narrow = layer["narrow"]
    assert isinstance(wide, thor.RaggedTensor)
    assert isinstance(narrow, thor.RaggedTensor)
    assert wide.row_partition_token == history.row_partition_token
    assert narrow.row_partition_token == history.row_partition_token
    assert wide.shares_partition_with(history)
    assert narrow.shares_partition_with(history)
    assert wide.values.get_dimensions() == [MAX_VALUES_PER_ROW, FEATURES]
    assert narrow.values.get_dimensions() == [MAX_VALUES_PER_ROW, 2]
    assert wide.trailing_dimensions == [FEATURES]
    assert narrow.trailing_dimensions == [2]
    assert [parameter.name for parameter in layer.get_parameters()] == ["scale"]

    thor.layers.RaggedNetworkOutput(network, "wide", wide)
    thor.layers.RaggedNetworkOutput(network, "narrow", narrow)
    # One logical CustomLayer must independently physicalize its strided narrow
    # output at different placement B, not retain the probe's semantic M.
    for placement_batch in (2, 7):
        placed = network.place(placement_batch, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
        bound = layer.get_bound_parameter(placed, "scale")
        assert bound is not None
        assert bound.name == "scale"


@pytest.mark.cuda
def test_python_custom_layer_ragged_executes_active_prefix_and_round_trips(tmp_path):
    network_name = "python-custom-layer-ragged-round-trip"
    network = thor.Network(network_name)
    history = _ragged_input(network)

    def build(context: thor.layers.CustomLayerRaggedBuildContext):
        x = context.ragged("feature_input")
        return {"feature_output": x.map_values(lambda v: -thor.physical.Expression.expm1(-v))}

    layer = thor.layers.CustomLayer(network=network, inputs=history, build=build)
    output = layer["feature_output"]
    assert isinstance(output, thor.RaggedTensor)
    thor.layers.RaggedNetworkOutput(network, "output", output)

    active = np.asarray(
        [
            [-1.0, 0.5, 2.0, -0.25],
            [0.25, -0.5, 1.5, 3.0],
            [-2.0, -1.0, 0.25, 0.75],
            [1.0, 2.0, -3.0, -4.0],
            [0.1, 0.2, 0.3, 0.4],
        ],
        dtype=np.float32,
    )
    values = np.full((CAPACITY, FEATURES), 12345.0, dtype=np.float32)
    values[: active.shape[0]] = active
    expected = -np.expm1(-active)

    placed = network.place(BATCH_SIZE, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    result = placed.infer({"history": _physical_ragged(values)})["output"]
    assert isinstance(result, thor.physical.PhysicalRaggedTensor)
    np.testing.assert_array_equal(result.offsets.numpy(), OFFSETS)
    np.testing.assert_allclose(result.values.numpy()[: active.shape[0]], expected, rtol=1e-5, atol=1e-5)

    save_dir = tmp_path / "ragged_custom_layer"
    placed.save(str(save_dir), overwrite=False, save_optimizer_state=False)
    loaded = thor.Network(network_name)
    loaded.load(str(save_dir))
    loaded_placed = loaded.place(BATCH_SIZE, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    loaded_result = loaded_placed.infer({"history": _physical_ragged(values)})["output"]
    np.testing.assert_array_equal(loaded_result.offsets.numpy(), OFFSETS)
    np.testing.assert_allclose(
        loaded_result.values.numpy()[: active.shape[0]],
        result.values.numpy()[: active.shape[0]],
        rtol=1e-5,
        atol=1e-5,
    )
