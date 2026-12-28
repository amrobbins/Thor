"""ConvolutionTranspose1d and ConvolutionTranspose3d: the ranks beside ConvolutionTranspose2d
(test_convolution_transpose_2d.py), on the implementation the three share."""
import json

import pytest

import thor


def _input(n: thor.Network, dims, dtype=thor.DataType.fp16, name: str = "input"):
    return thor.layers.NetworkInput(n, name, dims, dtype).get_feature_output()


def _only_layer_architecture(n: thor.Network, layer_type: str):
    layers = [layer for layer in json.loads(n.get_architecture_json())["layers"] if layer["layer_type"] == layer_type]
    assert len(layers) == 1
    return layers[0]


def _transposed_extent(extent, filter_size, stride=1, dilation=1, before=0, after=0, output_padding=0):
    return (extent - 1) * stride + dilation * (filter_size - 1) + 1 - before - after + output_padding


def test_conv_transpose_1d_defaults_architecture_parameters_and_output_shape():
    n = thor.Network("test_net_conv_transpose_1d")
    x = _input(n, [10, 6], thor.DataType.bf16)

    layer = thor.layers.ConvolutionTranspose1d(n, x, num_output_channels=4, filter_width=3)

    assert isinstance(layer, thor.layers.ConvolutionTranspose1d)
    y = layer.get_feature_output()
    assert y.get_dimensions() == [12, 4]
    assert y.get_data_type() == thor.DataType.bf16
    arch = _only_layer_architecture(n, "convolution_transpose_1d")
    assert arch["version"] == "1.0.0"
    assert arch["filter_size"] == [3]
    assert arch["stride"] == [1]
    assert arch["dilation"] == [1]
    assert arch["padding_mode"] == "valid"
    assert arch["padding"] == [[0, 0]]
    assert arch["output_padding"] == [0]
    assert arch["has_bias"] is True
    assert arch["activation"]["layer_type"] == "swish"
    # [C_in, filter_width, C_out / groups].
    assert arch["parameters"]["weights"]["shape"] == [6, 3, 4]
    assert arch["parameters"]["biases"]["shape"] == [4]


@pytest.mark.parametrize(
    ("width", "filter_width", "stride", "padding", "output_padding", "dilation"),
    [
        (8, 4, 2, (1, 1), 0, 1),     # a vocoder's doubling: 16
        (8, 16, 8, (4, 4), 0, 1),    # and its 8 x upsampling: 64
        (5, 4, 3, (1, 2), 2, 1),
        (6, 3, 2, (0, 1), 1, 3),
    ],
)
def test_conv_transpose_1d_output_shape_matches_the_formula(width, filter_width, stride, padding, output_padding, dilation):
    n = thor.Network("test_net_conv_transpose_1d_shapes")
    x = _input(n, [width, 4])

    layer = thor.layers.ConvolutionTranspose1d(
        n, x, 8, filter_width, stride, padding=padding, output_padding=output_padding, dilation=dilation, groups=2)

    expected = _transposed_extent(width, filter_width, stride, dilation, padding[0], padding[1], output_padding)
    assert layer.get_feature_output().get_dimensions() == [expected, 8]
    arch = _only_layer_architecture(n, "convolution_transpose_1d")
    assert arch["padding_mode"] == "explicit"
    assert arch["padding"] == [list(padding)]
    assert arch["output_padding"] == [output_padding]
    assert arch["parameters"]["weights"]["shape"] == [4, filter_width, 4]


@pytest.mark.parametrize(("filter_width", "stride", "dilation", "expected_padding", "expected_output_padding"), [
    (3, 1, 1, [[1, 1]], [0]),
    (4, 2, 1, [[1, 1]], [0]),
    (2, 3, 1, [[0, 0]], [1]),
    (3, 2, 3, [[2, 3]], [0]),
])
def test_conv_transpose_1d_same_padding_gives_stride_times_the_input(filter_width, stride, dilation, expected_padding,
                                                                    expected_output_padding):
    n = thor.Network("test_net_conv_transpose_1d_same")
    x = _input(n, [7, 4])

    layer = thor.layers.ConvolutionTranspose1d(n, x, 6, filter_width, stride, padding="same", dilation=dilation)

    assert layer.get_feature_output().get_dimensions() == [7 * stride, 6]
    arch = _only_layer_architecture(n, "convolution_transpose_1d")
    assert arch["padding_mode"] == "same_upper"
    assert arch["padding"] == expected_padding
    assert arch["output_padding"] == expected_output_padding


def test_conv_transpose_1d_rejects_what_it_cannot_be():
    n = thor.Network("test_net_conv_transpose_1d_bad")
    x = _input(n, [8, 4])

    with pytest.raises(ValueError, match=r"feature_input must be a channels-last tensor of 1 spatial dimensions"):
        thor.layers.ConvolutionTranspose1d(n, _input(n, [8, 8, 4], name="image"), 4, 3)
    with pytest.raises(ValueError, match=r"filter_width must be >= 1"):
        thor.layers.ConvolutionTranspose1d(n, x, 4, 0)
    with pytest.raises(ValueError, match=r"stride must be >= 1"):
        thor.layers.ConvolutionTranspose1d(n, x, 4, 3, 0)
    with pytest.raises(ValueError, match=r"output_padding must be less than the stride"):
        thor.layers.ConvolutionTranspose1d(n, x, 4, 3, 2, output_padding=2)
    with pytest.raises(ValueError, match=r"padding='same' takes no output_padding"):
        thor.layers.ConvolutionTranspose1d(n, x, 4, 3, 2, padding="same", output_padding=1)
    with pytest.raises(ValueError, match=r"groups must divide both input and output channels"):
        thor.layers.ConvolutionTranspose1d(n, x, 4, 3, groups=3)
    with pytest.raises(ValueError, match=r"padding leaves no output along axis 0"):
        thor.layers.ConvolutionTranspose1d(n, x, 4, 3, padding=(5, 5))
    for bad_padding in (0, (1,), (1, 1, 1), "bogus", "causal"):
        with pytest.raises((TypeError, ValueError)):
            thor.layers.ConvolutionTranspose1d(n, x, 4, 3, padding=bad_padding)
    for bad_dilation in (0, (1, 1), "2"):
        with pytest.raises((TypeError, ValueError)):
            thor.layers.ConvolutionTranspose1d(n, x, 4, 3, dilation=bad_dilation)


def test_conv_transpose_3d_defaults_architecture_parameters_and_output_shape():
    n = thor.Network("test_net_conv_transpose_3d")
    x = _input(n, [3, 4, 5, 6], thor.DataType.bf16)

    layer = thor.layers.ConvolutionTranspose3d(n, x, num_output_channels=4, filter_depth=2, filter_height=3, filter_width=2)

    assert isinstance(layer, thor.layers.ConvolutionTranspose3d)
    y = layer.get_feature_output()
    assert y.get_dimensions() == [4, 6, 6, 4]
    assert y.get_data_type() == thor.DataType.bf16
    arch = _only_layer_architecture(n, "convolution_transpose_3d")
    assert arch["version"] == "1.0.0"
    assert arch["filter_size"] == [2, 3, 2]
    assert arch["stride"] == [1, 1, 1]
    assert arch["dilation"] == [1, 1, 1]
    assert arch["padding_mode"] == "valid"
    assert arch["padding"] == [[0, 0], [0, 0], [0, 0]]
    assert arch["output_padding"] == [0, 0, 0]
    assert arch["has_bias"] is True
    # [C_in, filter_depth, filter_height, filter_width, C_out / groups].
    assert arch["parameters"]["weights"]["shape"] == [6, 2, 3, 2, 4]
    assert arch["parameters"]["biases"]["shape"] == [4]


@pytest.mark.parametrize(
    ("input_dhw", "filter_dhw", "stride", "padding", "output_padding", "dilation"),
    [
        ((2, 3, 4), (3, 3, 3), (2, 2, 2), (1, 1, 1, 1, 1, 1), 1, 1),          # a decoder's doubling: 4 x 6 x 8
        ((2, 3, 4), (2, 2, 2), (2, 2, 2), (0, 0, 0, 0, 0, 0), 0, 1),          # a 3-d U-Net's up-convolution: 4 x 6 x 8
        ((2, 3, 4), (1, 4, 4), (1, 2, 2), (0, 0, 1, 1, 1, 1), 0, 1),          # frames kept, each doubled
        ((3, 2, 4), (2, 3, 2), (2, 1, 3), (0, 1, 1, 0, 0, 0), (1, 0, 2), (1, 2, 1)),
    ],
)
def test_conv_transpose_3d_output_shape_matches_the_formula(input_dhw, filter_dhw, stride, padding, output_padding, dilation):
    n = thor.Network("test_net_conv_transpose_3d_shapes")
    x = _input(n, [*input_dhw, 4])
    op = (output_padding,) * 3 if isinstance(output_padding, int) else output_padding
    dl = (dilation,) * 3 if isinstance(dilation, int) else dilation

    layer = thor.layers.ConvolutionTranspose3d(
        n, x, 8, *filter_dhw, *stride, padding=padding, output_padding=output_padding, dilation=dilation)

    expected = [
        _transposed_extent(input_dhw[i], filter_dhw[i], stride[i], dl[i], padding[2 * i], padding[2 * i + 1], op[i]) for i in range(3)
    ]
    assert layer.get_feature_output().get_dimensions() == [*expected, 8]
    arch = _only_layer_architecture(n, "convolution_transpose_3d")
    assert arch["padding_mode"] == "explicit"
    assert arch["padding"] == [[padding[2 * i], padding[2 * i + 1]] for i in range(3)]
    assert arch["output_padding"] == list(op)
    assert arch["stride"] == list(stride)
    assert arch["dilation"] == list(dl)
    assert arch["parameters"]["weights"]["shape"] == [4, *filter_dhw, 8]


def test_conv_transpose_3d_same_padding_is_a_convolution_3ds_the_other_way():
    n = thor.Network("test_net_conv_transpose_3d_same")
    x = _input(n, [2, 3, 4, 6])

    layer = thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 2, 5, 2, 3, 1, padding="same", groups=2)

    assert layer.get_feature_output().get_dimensions() == [4, 9, 4, 4]
    arch = _only_layer_architecture(n, "convolution_transpose_3d")
    assert arch["padding_mode"] == "same_upper"
    # 3 taps at stride 2: none before, 1 after. 2 taps at stride 3: output padding 1. 5 taps at stride 1: 2 and 2.
    assert arch["padding"] == [[0, 1], [0, 0], [2, 2]]
    assert arch["output_padding"] == [0, 1, 0]
    assert arch["parameters"]["weights"]["shape"] == [6, 3, 2, 5, 2]

    down_net = thor.Network("test_net_conv_transpose_3d_same_down")
    down = thor.layers.Convolution3d(down_net, _input(down_net, [4, 9, 4, 4]), 6, 3, 2, 5, 2, 3, 1, padding="same")
    assert down.get_feature_output().get_dimensions() == [2, 3, 4, 6]


def test_conv_transpose_3d_rejects_what_it_cannot_be():
    n = thor.Network("test_net_conv_transpose_3d_bad")
    x = _input(n, [2, 4, 4, 4])

    with pytest.raises(ValueError, match=r"feature_input must be a channels-last tensor of 3 spatial dimensions"):
        thor.layers.ConvolutionTranspose3d(n, _input(n, [8, 8, 4], name="image"), 4, 3, 3, 3)
    with pytest.raises(ValueError, match=r"filter_depth, filter_height and filter_width must be >= 1"):
        thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 0, 3)
    with pytest.raises(ValueError, match=r"depth_stride, vertical_stride and horizontal_stride must be >= 1"):
        thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 3, 3, 1, 0, 1)
    with pytest.raises(ValueError, match=r"output_padding must be less than the stride"):
        thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 3, 3, 2, 2, 2, output_padding=(1, 2, 1))
    with pytest.raises(ValueError, match=r"padding='same' takes no output_padding"):
        thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 3, 3, 2, 2, 2, padding="same", output_padding=1)
    with pytest.raises(ValueError, match=r"groups must divide both input and output channels"):
        thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 3, 3, groups=3)
    with pytest.raises(ValueError, match=r"padding leaves no output along axis 1"):
        thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 3, 3, padding=(0, 0, 3, 3, 0, 0))
    for bad_padding in (0, (1, 1), (1, 1, 1, 1), "bogus"):
        with pytest.raises((TypeError, ValueError)):
            thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 3, 3, padding=bad_padding)
    for bad_output_padding in ((1, 1), "1", -1):
        with pytest.raises((TypeError, ValueError)):
            thor.layers.ConvolutionTranspose3d(n, x, 4, 3, 3, 3, 2, 2, 2, output_padding=bad_output_padding)
