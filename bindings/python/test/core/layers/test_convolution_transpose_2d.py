import json

import pytest

import thor


def _net(name: str = "test_net_conv_transpose_2d"):
    return thor.Network(name)


def _image_input(n: thor.Network, c: int, h: int, w: int, dtype=thor.DataType.fp16, name: str = "input"):
    """A channels-last [h, w, c] network input (ConvolutionTranspose2d's layout)."""
    ni = thor.layers.NetworkInput(n, name, [h, w, c], dtype)
    return ni.get_feature_output()


def _architecture(n: thor.Network):
    return json.loads(n.get_architecture_json())


def _only_layer_architecture(n: thor.Network, layer_type: str):
    layers = [layer for layer in _architecture(n)["layers"] if layer["layer_type"] == layer_type]
    assert len(layers) == 1
    return layers[0]


def _transposed_extent(extent: int, filter_size: int, stride: int = 1, dilation: int = 1, before: int = 0, after: int = 0,
                       output_padding: int = 0):
    return (extent - 1) * stride + dilation * (filter_size - 1) + 1 - before - after + output_padding


def _convolved_extent(extent: int, filter_size: int, stride: int = 1, dilation: int = 1, before: int = 0, after: int = 0):
    return (extent + before + after - (dilation * (filter_size - 1) + 1)) // stride + 1


def _assert_parameter_shape(arch, name: str, shape):
    assert name in arch["parameters"]
    assert arch["parameters"][name]["name"] == name
    assert arch["parameters"][name]["shape"] == shape
    assert arch["parameters"][name]["trainable"] is True


def test_conv_transpose_2d_constructs_defaults_architecture_parameters_and_output_shape_dtype():
    n = _net()
    x = _image_input(n, 6, 8, 10, thor.DataType.bf16)

    layer = thor.layers.ConvolutionTranspose2d(n, x, num_output_channels=4, filter_height=3, filter_width=2)

    assert isinstance(layer, thor.layers.ConvolutionTranspose2d)
    y = layer.get_feature_output()
    assert isinstance(y, thor.Tensor)
    # No padding: (8 - 1) + 3 and (10 - 1) + 2.
    assert y.get_dimensions() == [10, 11, 4]
    assert y.get_data_type() == thor.DataType.bf16
    assert layer.get_compute_data_type() == thor.DataType.fp32

    arch = _only_layer_architecture(n, "convolution_transpose_2d")
    assert arch["factory"] == "learning"
    assert arch["version"] == "1.0.0"
    assert arch["filter_size"] == [3, 2]
    assert arch["stride"] == [1, 1]
    assert arch["dilation"] == [1, 1]
    assert arch["padding_mode"] == "valid"
    assert arch["padding"] == [[0, 0], [0, 0]]
    assert arch["output_padding"] == [0, 0]
    assert arch["num_output_channels"] == 4
    assert arch["groups"] == 1
    assert arch["has_bias"] is True
    assert arch["activation"]["layer_type"] == "swish"
    assert arch["epilogue"] is None
    assert arch["epilogue_inputs"] == []
    # The weights are the filter of the convolution this layer transposes: [C_in, R, S, C_out / groups].
    _assert_parameter_shape(arch, "weights", [6, 3, 2, 4])
    _assert_parameter_shape(arch, "biases", [4])


@pytest.mark.parametrize(
    ("input_hw", "filter_hw", "stride", "padding", "output_padding", "dilation"),
    [
        ((4, 4), (3, 3), (2, 2), (1, 1, 1, 1), 1, 1),          # the decoder's doubling: 8 x 8
        ((4, 4), (4, 4), (2, 2), (1, 1, 1, 1), 0, 1),          # the generator's doubling: 8 x 8
        ((5, 7), (2, 2), (2, 2), (0, 0, 0, 0), 0, 1),          # a U-Net's up-convolution: 10 x 14
        ((3, 5), (3, 2), (2, 3), (0, 1, 2, 0), (1, 2), (2, 1)),
        ((6, 6), (1, 1), (1, 1), (0, 0, 0, 0), 0, 1),
    ],
)
def test_conv_transpose_2d_output_shape_matches_the_formula(input_hw, filter_hw, stride, padding, output_padding, dilation):
    n = _net("test_net_conv_transpose_2d_shapes")
    x = _image_input(n, 4, input_hw[0], input_hw[1])
    op = (output_padding, output_padding) if isinstance(output_padding, int) else output_padding
    dl = (dilation, dilation) if isinstance(dilation, int) else dilation

    layer = thor.layers.ConvolutionTranspose2d(
        n, x, 8, filter_hw[0], filter_hw[1], stride[0], stride[1], padding=padding, output_padding=output_padding,
        dilation=dilation)

    oh = _transposed_extent(input_hw[0], filter_hw[0], stride[0], dl[0], padding[0], padding[1], op[0])
    ow = _transposed_extent(input_hw[1], filter_hw[1], stride[1], dl[1], padding[2], padding[3], op[1])
    assert layer.get_feature_output().get_dimensions() == [oh, ow, 8]
    # The convolution with these weights takes the output's extents back to the input's.
    assert _convolved_extent(oh, filter_hw[0], stride[0], dl[0], padding[0], padding[1]) == input_hw[0]
    assert _convolved_extent(ow, filter_hw[1], stride[1], dl[1], padding[2], padding[3]) == input_hw[1]

    arch = _only_layer_architecture(n, "convolution_transpose_2d")
    assert arch["padding_mode"] == "explicit"
    assert arch["padding"] == [[padding[0], padding[1]], [padding[2], padding[3]]]
    assert arch["output_padding"] == list(op)
    assert arch["stride"] == list(stride)
    assert arch["dilation"] == list(dl)


@pytest.mark.parametrize(
    ("filter_hw", "stride", "dilation", "expected_padding", "expected_output_padding"),
    [
        ((3, 3), (1, 1), 1, [[1, 1], [1, 1]], [0, 0]),
        ((3, 4), (2, 2), 1, [[0, 1], [1, 1]], [0, 0]),
        ((2, 5), (3, 3), 1, [[0, 0], [1, 1]], [1, 0]),   # a 2-tap filter at stride 3: no padding, output padding 1
        ((3, 3), (2, 2), 2, [[1, 2], [1, 2]], [0, 0]),   # the dilated filter reaches 5
    ],
)
def test_conv_transpose_2d_same_padding_gives_stride_times_the_input(filter_hw, stride, dilation, expected_padding,
                                                                    expected_output_padding):
    n = _net("test_net_conv_transpose_2d_same")
    x = _image_input(n, 4, 5, 7)

    layer = thor.layers.ConvolutionTranspose2d(n, x, 6, filter_hw[0], filter_hw[1], stride[0], stride[1], padding="same",
                                               dilation=dilation)

    assert layer.get_feature_output().get_dimensions() == [5 * stride[0], 7 * stride[1], 6]
    arch = _only_layer_architecture(n, "convolution_transpose_2d")
    assert arch["padding_mode"] == "same_upper"
    assert arch["padding"] == expected_padding
    assert arch["output_padding"] == expected_output_padding

    # It is the transpose of a Convolution2d with padding="same": the same paddings on the larger tensor.
    down_net = _net("test_net_conv_transpose_2d_same_down")
    large = _image_input(down_net, 6, 5 * stride[0], 7 * stride[1])
    down = thor.layers.Convolution2d(down_net, large, 4, filter_hw[0], filter_hw[1], stride[0], stride[1], padding="same",
                                     dilation=dilation)
    assert down.get_feature_output().get_dimensions() == [5, 7, 4]
    down_arch = _only_layer_architecture(down_net, "convolution_2d")
    assert [[down_arch["padding_top"], down_arch["padding_bottom"]],
            [down_arch["padding_left"], down_arch["padding_right"]]] == expected_padding


@pytest.mark.parametrize("output_padding", [2, (2, 0), (0, 2), (1, 2)])
def test_conv_transpose_2d_rejects_an_output_padding_of_a_whole_stride(output_padding):
    n = _net("test_net_conv_transpose_2d_bad_output_padding")
    x = _image_input(n, 3, 4, 4)
    with pytest.raises(ValueError, match=r"output_padding must be less than the stride"):
        thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, 2, 2, output_padding=output_padding)


@pytest.mark.parametrize("output_padding", [-1, (1,), (1, 1, 1), "1", 0.5])
def test_conv_transpose_2d_rejects_invalid_output_padding(output_padding):
    n = _net("test_net_conv_transpose_2d_invalid_output_padding")
    x = _image_input(n, 3, 4, 4)
    with pytest.raises((TypeError, ValueError)):
        thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, 2, 2, output_padding=output_padding)


def test_conv_transpose_2d_same_padding_takes_no_output_padding():
    n = _net("test_net_conv_transpose_2d_same_output_padding")
    x = _image_input(n, 3, 4, 4)
    with pytest.raises(ValueError, match=r"padding='same' takes no output_padding"):
        thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, 2, 2, padding="same", output_padding=1)


@pytest.mark.parametrize("dilation", [0, (0, 1), (1, 0), (1,), (1, 2, 3), "2"])
def test_conv_transpose_2d_rejects_invalid_dilation(dilation):
    n = _net("test_net_conv_transpose_2d_bad_dilation")
    x = _image_input(n, 3, 8, 8)
    with pytest.raises((TypeError, ValueError)):
        thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, dilation=dilation)


@pytest.mark.parametrize("padding", [0, (1, 1), (1, 1, 1), (1, 1, 1, 1, 1), (-1, 0, 0, 0), "bogus", "explicit"])
def test_conv_transpose_2d_rejects_invalid_padding(padding):
    n = _net("test_net_conv_transpose_2d_bad_padding")
    x = _image_input(n, 3, 8, 8)
    with pytest.raises((TypeError, ValueError)):
        thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, padding=padding)


def test_conv_transpose_2d_rejects_padding_that_leaves_no_output():
    n = _net("test_net_conv_transpose_2d_no_output")
    x = _image_input(n, 3, 4, 4)
    # (4 - 1) + 3 = 6 rows, all padded away.
    with pytest.raises(ValueError, match=r"padding leaves no output along axis 0"):
        thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, padding=(3, 3, 0, 0))
    thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, padding=(3, 2, 0, 0))


@pytest.mark.parametrize("has_bias", [True, False])
def test_conv_transpose_2d_has_bias_controls_architecture_and_parameter_set(has_bias: bool):
    n = _net(f"test_net_conv_transpose_2d_bias_{has_bias}")
    x = _image_input(n, 3, 8, 8)

    layer = thor.layers.ConvolutionTranspose2d(n, x, 4, 3, 3, padding=(1, 1, 1, 1), has_bias=has_bias, activation=None)

    assert layer.get_feature_output().get_dimensions() == [8, 8, 4]
    arch = _only_layer_architecture(n, "convolution_transpose_2d")
    assert arch["has_bias"] is has_bias
    assert arch["activation"] is None
    _assert_parameter_shape(arch, "weights", [3, 3, 3, 4])
    if has_bias:
        _assert_parameter_shape(arch, "biases", [4])
    else:
        assert "biases" not in arch["parameters"]


def test_conv_transpose_2d_grouped_parameter_shapes_and_invalid_groups():
    n = _net("test_net_conv_transpose_2d_groups")
    x = _image_input(n, 8, 6, 6)

    thor.layers.ConvolutionTranspose2d(n, x, 12, 3, 3, 2, 2, padding="same", groups=4)

    arch = _only_layer_architecture(n, "convolution_transpose_2d")
    assert arch["groups"] == 4
    _assert_parameter_shape(arch, "weights", [8, 3, 3, 3])

    for groups in (0, 3, 5):
        with pytest.raises(ValueError, match=r"groups must divide both input and output channels"):
            thor.layers.ConvolutionTranspose2d(n, x, 12, 3, 3, groups=groups)


def test_conv_transpose_2d_explicit_tf32_compute_requires_fp32_storage():
    n = _net("test_net_conv_transpose_2d_tf32")
    x32 = _image_input(n, 3, 8, 8, thor.DataType.fp32, name="x32")
    x16 = _image_input(n, 3, 8, 8, thor.DataType.fp16, name="x16")

    layer = thor.layers.ConvolutionTranspose2d(n, x32, 4, 3, 3, compute_data_type=thor.DataType.tf32)
    assert layer.get_compute_data_type() == thor.DataType.tf32

    with pytest.raises(ValueError, match=r"TF32 compute requires FP32"):
        thor.layers.ConvolutionTranspose2d(n, x16, 4, 3, 3, compute_data_type=thor.DataType.tf32)
    with pytest.raises(ValueError, match=r"compute_data_type must be thor.DataType.fp32 or thor.DataType.tf32"):
        thor.layers.ConvolutionTranspose2d(n, x16, 4, 3, 3, compute_data_type=thor.DataType.bf16)


def test_conv_transpose_2d_accepts_a_skip_connection_epilogue_and_serializes_its_binding():
    n = thor.Network("test_net_conv_transpose_2d_epilogue")
    x = _image_input(n, 8, 4, 4, thor.DataType.fp16, name="x")
    skip_tensor = _image_input(n, 4, 8, 8, thor.DataType.fp16, name="skip")

    value = thor.layers.ConvolutionTranspose2d.epilogue_input(output_dtype=thor.DataType.fp16, compute_dtype=thor.DataType.fp32)
    skip = thor.layers.ConvolutionTranspose2d.epilogue_aux_input(
        "skip", output_dtype=thor.DataType.fp16, compute_dtype=thor.DataType.fp32)

    layer = thor.layers.ConvolutionTranspose2d(
        n,
        x,
        num_output_channels=4,
        filter_height=2,
        filter_width=2,
        vertical_stride=2,
        horizontal_stride=2,
        has_bias=False,
        activation=None,
        epilogue=value + skip,
        epilogue_inputs={"skip": skip_tensor},
    )

    assert layer.get_feature_output().get_dimensions() == [8, 8, 4]
    arch = _only_layer_architecture(n, "convolution_transpose_2d")
    assert arch["epilogue"] is not None
    assert set(arch["epilogue"]["expected_input_names"]) == {"__convolution_transpose_epilogue_input", "skip"}
    assert arch["epilogue"]["expected_output_names"] == ["__convolution_transpose_epilogue_output"]
    assert len(arch["inputs"]) == 1
    assert arch["epilogue_inputs"][0]["name"] == "skip"
    assert arch["epilogue_inputs"][0]["tensor"]["id"] == skip_tensor.get_id()


@pytest.mark.parametrize("bad_name", ["", "__residual", "feature_input", "feature_output", "weights", "biases"])
def test_conv_transpose_2d_epilogue_aux_input_rejects_reserved_names(bad_name):
    with pytest.raises(ValueError):
        thor.layers.ConvolutionTranspose2d.epilogue_aux_input(bad_name)


def test_conv_transpose_2d_rejects_feature_input_wrong_rank_and_zero_params():
    n = _net("test_net_conv_transpose_2d_bad_params")
    x = _image_input(n, 3, 8, 8)

    with pytest.raises(ValueError, match=r"feature_input must be a channels-last tensor of 2 spatial dimensions"):
        thor.layers.ConvolutionTranspose2d(n, thor.Tensor([32, 32], thor.DataType.fp16), 16, 3, 3)
    with pytest.raises(ValueError, match=r"num_output_channels must be > 0"):
        thor.layers.ConvolutionTranspose2d(n, x, 0, 3, 3)
    with pytest.raises(ValueError, match=r"filter_height and filter_width must be >= 1"):
        thor.layers.ConvolutionTranspose2d(n, x, 8, 0, 3)
    with pytest.raises(ValueError, match=r"filter_height and filter_width must be >= 1"):
        thor.layers.ConvolutionTranspose2d(n, x, 8, 3, 0)
    with pytest.raises(ValueError, match=r"vertical_stride and horizontal_stride must be >= 1"):
        thor.layers.ConvolutionTranspose2d(n, x, 8, 3, 3, 0, 1)
    with pytest.raises(ValueError, match=r"vertical_stride and horizontal_stride must be >= 1"):
        thor.layers.ConvolutionTranspose2d(n, x, 8, 3, 3, 1, 0)
