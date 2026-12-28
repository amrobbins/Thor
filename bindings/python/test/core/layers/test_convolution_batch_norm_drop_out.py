"""batch_normalization and drop_out on the convolution layers' constructors: Convolution1d, Convolution2d,
Convolution3d and the three transposed convolutions. The layer, then BatchNormalization with the layer's activation, then DropOut."""
import json

import pytest

import thor


def _input(n: thor.Network, dims, dtype=thor.DataType.bf16, name: str = "input"):
    return thor.layers.NetworkInput(n, name, dims, dtype).get_feature_output()


def _layers(n: thor.Network):
    return json.loads(n.get_architecture_json())["layers"]


def _of_type(layers, layer_type: str):
    return [entry for entry in layers if entry["layer_type"] == layer_type]


# (the layer's saved type, the input's [spatial..., C], a constructor of the layer with 6 output channels and "same"
# padding at stride 1, the output's dimensions).
def _conv1d(n, x, **kwargs):
    return thor.layers.Convolution1d(n, x, 6, 3, padding="same", **kwargs)


def _conv2d(n, x, **kwargs):
    return thor.layers.Convolution2d(n, x, 6, 3, 3, padding="same", **kwargs)


def _conv3d(n, x, **kwargs):
    return thor.layers.Convolution3d(n, x, 6, 3, 3, 3, padding="same", **kwargs)


def _conv_transpose_1d(n, x, **kwargs):
    return thor.layers.ConvolutionTranspose1d(n, x, 6, 3, padding="same", **kwargs)


def _conv_transpose_2d(n, x, **kwargs):
    return thor.layers.ConvolutionTranspose2d(n, x, 6, 3, 3, padding="same", **kwargs)


def _conv_transpose_3d(n, x, **kwargs):
    return thor.layers.ConvolutionTranspose3d(n, x, 6, 3, 3, 3, padding="same", **kwargs)


CASES = [
    pytest.param("convolution_1d", [10, 4], _conv1d, [10, 6], id="Convolution1d"),
    pytest.param("convolution_2d", [8, 10, 4], _conv2d, [8, 10, 6], id="Convolution2d"),
    pytest.param("convolution_3d", [4, 8, 10, 4], _conv3d, [4, 8, 10, 6], id="Convolution3d"),
    pytest.param("convolution_transpose_1d", [10, 4], _conv_transpose_1d, [10, 6], id="ConvolutionTranspose1d"),
    pytest.param("convolution_transpose_2d", [8, 10, 4], _conv_transpose_2d, [8, 10, 6], id="ConvolutionTranspose2d"),
    pytest.param("convolution_transpose_3d", [4, 8, 10, 4], _conv_transpose_3d, [4, 8, 10, 6], id="ConvolutionTranspose3d"),
]


@pytest.mark.parametrize(("layer_type", "input_dims", "make", "output_dims"), CASES)
def test_batch_normalization_and_drop_out_follow_the_layer_and_the_normalization_takes_the_activation(
        layer_type, input_dims, make, output_dims):
    n = thor.Network(f"test_net_{layer_type}_batch_norm_drop_out")
    x = _input(n, input_dims)
    layers_before = len(_layers(n))

    layer = make(n, x, activation=thor.activations.Relu(), batch_normalization=True, drop_out=0.25)

    layers = _layers(n)
    assert len(layers) == layers_before + 3
    (convolution,) = _of_type(layers, layer_type)
    (normalization,) = _of_type(layers, "batch_normalization")
    (drop_out,) = _of_type(layers, "drop_out")
    # The layer: its sums alone. No bias (the normalization's shift is the bias) and no activation of its own.
    assert convolution["has_bias"] is False
    assert convolution["activation"] is None
    assert "biases" not in convolution["parameters"]
    assert convolution["inputs"][0]["id"] == x.get_id()
    # The normalization reads the layer and runs the activation.
    assert normalization["inputs"][0]["id"] == convolution["outputs"][0]["id"]
    assert normalization["activation"]["layer_type"] == "relu"
    # The dropout is last: the output the user holds is neither the layer's own nor the normalization's.
    assert drop_out["drop_proportion"] == pytest.approx(0.25)
    y = layer.get_feature_output()
    assert y.get_id() not in (convolution["outputs"][0]["id"], normalization["outputs"][0]["id"])
    assert y.get_dimensions() == output_dims


@pytest.mark.parametrize(("layer_type", "input_dims", "make", "output_dims"), CASES)
def test_has_bias_defaults_to_a_bias_only_without_batch_normalization(layer_type, input_dims, make, output_dims):
    n = thor.Network(f"test_net_{layer_type}_bias_default")
    x = _input(n, input_dims)

    make(n, x)
    plain = [entry for entry in _layers(n) if entry["layer_type"] == layer_type]
    assert len(plain) == 1
    assert plain[0]["has_bias"] is True
    assert "biases" in plain[0]["parameters"]
    assert not [entry for entry in _layers(n) if entry["layer_type"] == "batch_normalization"]

    make(n, x, batch_normalization=True)
    both = [entry for entry in _layers(n) if entry["layer_type"] == layer_type]
    assert len(both) == 2
    assert both[1]["has_bias"] is False
    assert len([entry for entry in _layers(n) if entry["layer_type"] == "batch_normalization"]) == 1

    make(n, x, batch_normalization=True, has_bias=False)
    with pytest.raises(ValueError, match=r"batch_normalization=True takes no bias"):
        make(n, x, batch_normalization=True, has_bias=True)


@pytest.mark.parametrize(("layer_type", "input_dims", "make", "output_dims"), CASES)
def test_drop_out_alone_keeps_the_layers_own_activation_and_bias(layer_type, input_dims, make, output_dims):
    n = thor.Network(f"test_net_{layer_type}_drop_out")
    x = _input(n, input_dims)
    layers_before = len(_layers(n))

    layer = make(n, x, drop_out=0.5)

    layers = _layers(n)
    assert len(layers) == layers_before + 2
    (convolution,) = _of_type(layers, layer_type)
    (drop_out,) = _of_type(layers, "drop_out")
    assert convolution["has_bias"] is True
    assert convolution["activation"]["layer_type"] == "swish"
    assert drop_out["drop_proportion"] == pytest.approx(0.5)
    assert layer.get_feature_output().get_id() != convolution["outputs"][0]["id"]
    assert layer.get_feature_output().get_dimensions() == output_dims

    # 0 adds no layer.
    make(n, x, drop_out=0.0)
    assert len(_layers(n)) == layers_before + 3


@pytest.mark.parametrize(("layer_type", "input_dims", "make", "output_dims"), CASES)
def test_batch_normalization_takes_its_factor_and_epsilon(layer_type, input_dims, make, output_dims):
    n = thor.Network(f"test_net_{layer_type}_batch_norm_settings")
    x = _input(n, input_dims)

    make(n, x, batch_normalization=True, batch_normalization_exponential_running_average_factor=0.125,
         batch_normalization_epsilon=0.001)

    normalization = [entry for entry in _layers(n) if entry["layer_type"] == "batch_normalization"]
    assert len(normalization) == 1
    assert normalization[0]["exponential_running_average_factor"] == pytest.approx(0.125)
    assert normalization[0]["epsilon"] == pytest.approx(0.001)


@pytest.mark.parametrize(("layer_type", "input_dims", "make", "output_dims"), CASES)
def test_batch_normalization_and_drop_out_refuse_what_they_cannot_take(layer_type, input_dims, make, output_dims):
    n = thor.Network(f"test_net_{layer_type}_batch_norm_refusals")
    x = _input(n, input_dims)
    layers_before = len(_layers(n))

    with pytest.raises(ValueError, match=r"require batch_normalization=True"):
        make(n, x, batch_normalization_epsilon=0.001)
    with pytest.raises(ValueError, match=r"require batch_normalization=True"):
        make(n, x, batch_normalization_exponential_running_average_factor=0.1)
    for factor in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match=r"must satisfy 0 < factor <= 1"):
            make(n, x, batch_normalization=True, batch_normalization_exponential_running_average_factor=factor)
    for epsilon in (0.0, -1e-3):
        with pytest.raises(ValueError, match=r"batch_normalization_epsilon must be > 0"):
            make(n, x, batch_normalization=True, batch_normalization_epsilon=epsilon)
    for drop_out in (-0.1, 1.5):
        with pytest.raises(ValueError, match=r"0 <= drop_out <= 1"):
            make(n, x, drop_out=drop_out)
    # The normalization runs between the layer and its activation, where an epilogue would have to run.
    value = getattr(thor.layers, type(make(n, x)).__name__).epilogue_input()
    epilogue = value * value
    with pytest.raises(ValueError, match=r"takes no epilogue"):
        make(n, x, batch_normalization=True, epilogue=epilogue)
    # Nothing but the one plain layer was added.
    assert len(_layers(n)) == layers_before + 1


def test_conv1d_batch_normalization_and_drop_out_take_a_dense_input():
    n = thor.Network("test_net_conv1d_ragged_batch_norm")
    tokens = thor.layers.RaggedNetworkInput(
        n, "tokens", thor.DataType.fp32, [8], offsets_data_type=thor.DataType.uint32, max_values_per_row=48,
    )

    with pytest.raises(ValueError, match=r"take a dense thor.Tensor feature_input"):
        thor.layers.Convolution1d(n, tokens, 8, 3, padding="same", batch_normalization=True)
    with pytest.raises(ValueError, match=r"take a dense thor.Tensor feature_input"):
        thor.layers.Convolution1d(n, tokens, 8, 3, padding="same", drop_out=0.1)
