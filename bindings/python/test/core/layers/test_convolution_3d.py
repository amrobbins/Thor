import json

import pytest

import thor


def _net(name: str = "test_net_conv3d"):
    return thor.Network(name)


def _volume_input(n: thor.Network, c: int, d: int, h: int, w: int, dtype=thor.DataType.fp16, name: str = "input"):
    """A channels-last [d, h, w, c] network input (Convolution3d's layout)."""
    ni = thor.layers.NetworkInput(n, name, [d, h, w, c], dtype)
    return ni.get_feature_output()


def _architecture(n: thor.Network):
    return json.loads(n.get_architecture_json())


def _layers(n: thor.Network, layer_type: str):
    return [layer for layer in _architecture(n)["layers"] if layer["layer_type"] == layer_type]


def _only_layer_architecture(n: thor.Network, layer_type: str):
    layers = _layers(n, layer_type)
    assert len(layers) == 1
    return layers[0]


def _conv3d_output_shape(cdhw, k: int, fd: int, fh: int, fw: int, sd: int = 1, sh: int = 1, sw: int = 1, pd: int = 0, ph: int = 0, pw: int = 0):
    _, d, h, w = cdhw
    od = (d + 2 * pd - fd) // sd + 1
    oh = (h + 2 * ph - fh) // sh + 1
    ow = (w + 2 * pw - fw) // sw + 1
    return [od, oh, ow, k]


def _floating_convolution_dtypes():
    names = ["fp8_e4m3", "fp8_e5m2", "fp16", "bf16", "fp32"]
    return [(name, getattr(thor.DataType, name)) for name in names if hasattr(thor.DataType, name)]


def _assert_parameter_shape(arch, name: str, shape):
    assert name in arch["parameters"]
    assert arch["parameters"][name]["name"] == name
    assert arch["parameters"][name]["shape"] == shape
    assert arch["parameters"][name]["trainable"] is True
    assert arch["parameters"][name]["training_enabled"] is True


def test_conv3d_constructs_defaults_architecture_parameters_and_output_shape_dtype():
    n = _net()
    x = _volume_input(n, 3, 8, 16, 16, thor.DataType.fp16)

    conv = thor.layers.Convolution3d(n, x, num_output_channels=6, filter_depth=3, filter_height=3, filter_width=3)

    assert isinstance(conv, thor.layers.Convolution3d)
    y = conv.get_feature_output()
    assert isinstance(y, thor.Tensor)
    assert y.get_dimensions() == [6, 14, 14, 6]
    assert y.get_data_type() == thor.DataType.fp16

    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["factory"] == "learning"
    assert arch["layer_type"] == "convolution_3d"
    assert "data_layout" not in arch
    assert arch["filter_depth"] == 3
    assert arch["filter_height"] == 3
    assert arch["filter_width"] == 3
    assert arch["depth_stride"] == 1
    assert arch["vertical_stride"] == 1
    assert arch["horizontal_stride"] == 1
    assert arch["depth_dilation"] == 1
    assert arch["vertical_dilation"] == 1
    assert arch["horizontal_dilation"] == 1
    assert arch["padding_mode"] == "valid"
    assert arch["padding_front"] == 0
    assert arch["padding_back"] == 0
    assert arch["padding_top"] == 0
    assert arch["padding_bottom"] == 0
    assert arch["padding_left"] == 0
    assert arch["padding_right"] == 0
    assert "depth_padding" not in arch
    assert "vertical_padding" not in arch
    assert "horizontal_padding" not in arch
    assert arch["num_output_channels"] == 6
    assert arch["groups"] == 1
    assert arch["has_bias"] is True
    assert conv.get_compute_data_type() == thor.DataType.fp32
    assert arch["compute_data_type"] == "fp32"
    assert arch["activation"]["layer_type"] == "swish"
    assert arch["epilogue"] is None
    assert len(arch["inputs"]) == 1
    assert len(arch["outputs"]) == 1
    _assert_parameter_shape(arch, "weights", [6, 3, 3, 3, 3])
    _assert_parameter_shape(arch, "biases", [6])


def test_conv3d_explicit_tf32_compute_requires_fp32_storage():
    n = _net("test_conv3d_tf32")
    x = _volume_input(n, 4, 6, 6, 6, thor.DataType.fp32)
    conv = thor.layers.Convolution3d(
        n, x, 8, 3, 3, 3, activation=None, compute_data_type=thor.DataType.tf32)
    assert conv.get_compute_data_type() == thor.DataType.tf32
    assert _only_layer_architecture(n, "convolution_3d")["compute_data_type"] == "tf32"

    n_bad = _net("test_conv3d_tf32_bad_storage")
    x_bad = _volume_input(n_bad, 4, 6, 6, 6, thor.DataType.fp16)
    with pytest.raises(ValueError, match="TF32 compute requires FP32"):
        thor.layers.Convolution3d(
            n_bad, x_bad, 8, 3, 3, 3, activation=None, compute_data_type=thor.DataType.tf32)


def test_conv3d_groups_partition_channels_and_weight_shape():
    n = _net("test_net_conv3d_groups")
    x = _volume_input(n, 8, 5, 7, 7, thor.DataType.fp16)

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=12,
        filter_depth=3,
        filter_height=3,
        filter_width=3,
        padding=(1, 1, 1, 1, 1, 1),
        groups=4,
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == [5, 7, 7, 12]
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["groups"] == 4
    _assert_parameter_shape(arch, "weights", [12, 3, 3, 3, 2])


@pytest.mark.parametrize(("channels", "outputs", "groups"), [(8, 12, 0), (7, 12, 4), (8, 10, 4)])
def test_conv3d_rejects_invalid_group_geometry(channels: int, outputs: int, groups: int):
    n = _net(f"test_net_conv3d_bad_groups_{channels}_{outputs}_{groups}")
    x = _volume_input(n, channels, 5, 5, 5)
    with pytest.raises(ValueError, match="groups must divide both input and output channels"):
        thor.layers.Convolution3d(n, x, outputs, 3, 3, 3, groups=groups)


@pytest.mark.parametrize(
    ("input_shape", "num_output_channels", "filter_shape", "stride", "padding"),
    [
        ((1, 4, 5, 7), 2, (1, 1, 1), (1, 1, 1), (0, 0, 0)),
        ((3, 6, 8, 9), 4, (3, 3, 2), (1, 2, 2), (1, 1, 0)),
        ((2, 7, 11, 13), 5, (4, 5, 3), (2, 3, 2), (2, 1, 1)),
        ((4, 5, 6, 6), 7, (5, 5, 5), (1, 1, 1), (2, 2, 2)),
    ],
)
def test_conv3d_output_shape_matches_convolution_formula(input_shape, num_output_channels, filter_shape, stride, padding):
    n = _net("test_net_conv3d_shape")
    x = _volume_input(n, *input_shape, dtype=thor.DataType.fp16)
    fd, fh, fw = filter_shape
    sd, sh, sw = stride
    pd, ph, pw = padding

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=num_output_channels,
        filter_depth=fd,
        filter_height=fh,
        filter_width=fw,
        depth_stride=sd,
        vertical_stride=sh,
        horizontal_stride=sw,
        padding=(pd, pd, ph, ph, pw, pw),
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == _conv3d_output_shape(input_shape, num_output_channels, fd, fh, fw, sd, sh, sw, pd, ph, pw)
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["filter_depth"] == fd
    assert arch["filter_height"] == fh
    assert arch["filter_width"] == fw
    assert arch["depth_stride"] == sd
    assert arch["vertical_stride"] == sh
    assert arch["horizontal_stride"] == sw
    assert arch["depth_dilation"] == 1
    assert arch["vertical_dilation"] == 1
    assert arch["horizontal_dilation"] == 1
    assert arch["padding_mode"] == "explicit"
    assert arch["padding_front"] == pd
    assert arch["padding_back"] == pd
    assert arch["padding_top"] == ph
    assert arch["padding_bottom"] == ph
    assert arch["padding_left"] == pw
    assert arch["padding_right"] == pw
    assert "depth_padding" not in arch
    assert "vertical_padding" not in arch
    assert "horizontal_padding" not in arch


def test_conv3d_modern_explicit_padding_and_tuple_dilation():
    n = _net("test_net_conv3d_modern_explicit")
    x = _volume_input(n, 4, 9, 10, 11, thor.DataType.fp16)

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=8,
        filter_depth=3,
        filter_height=2,
        filter_width=4,
        depth_stride=2,
        vertical_stride=3,
        horizontal_stride=2,
        padding=(1, 3, 2, 0, 4, 1),
        dilation=(2, 3, 1),
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == [5, 3, 7, 8]
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["padding_mode"] == "explicit"
    assert [
        arch["padding_front"],
        arch["padding_back"],
        arch["padding_top"],
        arch["padding_bottom"],
        arch["padding_left"],
        arch["padding_right"],
    ] == [1, 3, 2, 0, 4, 1]
    assert [arch["depth_dilation"], arch["vertical_dilation"], arch["horizontal_dilation"]] == [2, 3, 1]


def test_conv3d_same_padding_uses_same_upper_with_stride_and_dilation():
    n = _net("test_net_conv3d_same")
    x = _volume_input(n, 4, 8, 9, 10, thor.DataType.fp16)

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=8,
        filter_depth=3,
        filter_height=4,
        filter_width=2,
        depth_stride=2,
        vertical_stride=3,
        horizontal_stride=4,
        padding="same",
        dilation=(2, 1, 3),
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == [4, 3, 3, 8]
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["padding_mode"] == "same_upper"
    assert [
        arch["padding_front"],
        arch["padding_back"],
        arch["padding_top"],
        arch["padding_bottom"],
        arch["padding_left"],
        arch["padding_right"],
    ] == [1, 2, 0, 1, 1, 1]
    assert [arch["depth_dilation"], arch["vertical_dilation"], arch["horizontal_dilation"]] == [2, 1, 3]


def test_conv3d_same_upper_alias_and_scalar_dilation():
    n = _net("test_net_conv3d_same_upper_alias")
    x = _volume_input(n, 2, 9, 9, 9, thor.DataType.fp16)

    conv = thor.layers.Convolution3d(
        n,
        x,
        4,
        3,
        3,
        3,
        padding="same_upper",
        dilation=2,
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == [9, 9, 9, 4]
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["padding_mode"] == "same_upper"
    assert [arch["depth_dilation"], arch["vertical_dilation"], arch["horizontal_dilation"]] == [2, 2, 2]


def test_conv3d_valid_padding_with_scalar_dilation_uses_effective_kernel():
    n = _net("test_net_conv3d_valid_dilated")
    x = _volume_input(n, 2, 9, 9, 9, thor.DataType.fp16)

    conv = thor.layers.Convolution3d(
        n,
        x,
        4,
        3,
        3,
        3,
        padding="valid",
        dilation=2,
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == [5, 5, 5, 4]
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["padding_mode"] == "valid"
    assert [arch["depth_dilation"], arch["vertical_dilation"], arch["horizontal_dilation"]] == [2, 2, 2]


def test_conv3d_rejects_the_removed_symmetric_padding_keywords():
    n = _net("test_net_conv3d_removed_padding_keywords")
    x = _volume_input(n, 2, 7, 7, 7)

    for keyword in ("depth_padding", "vertical_padding", "horizontal_padding"):
        with pytest.raises(TypeError):
            thor.layers.Convolution3d(n, x, 4, 3, 3, 3, **{keyword: 1})


@pytest.mark.parametrize("padding", ["bogus", "explicit", (1, 2, 3), 7])
def test_conv3d_rejects_invalid_modern_padding(padding):
    n = _net("test_net_conv3d_bad_padding")
    x = _volume_input(n, 2, 7, 7, 7)

    with pytest.raises((TypeError, ValueError)):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, padding=padding)


@pytest.mark.parametrize("dilation", [0, (1, 2), (1, 0, 1), "2"])
def test_conv3d_rejects_invalid_dilation(dilation):
    n = _net("test_net_conv3d_bad_dilation")
    x = _volume_input(n, 2, 7, 7, 7)

    with pytest.raises((TypeError, ValueError)):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, dilation=dilation)


def test_conv3d_dilation_participates_in_filter_fit_validation():
    n = _net("test_net_conv3d_dilated_filter_fit")
    x = _volume_input(n, 2, 4, 8, 8)

    with pytest.raises(ValueError, match=r"filter_depth effective size 5 is larger than padded input depth 4"):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, dilation=(2, 1, 1), padding="valid")

    conv = thor.layers.Convolution3d(
        n,
        x,
        4,
        3,
        3,
        3,
        dilation=(2, 1, 1),
        padding=(1, 0, 0, 0, 0, 0),
        activation=None,
    )
    assert conv.get_feature_output().get_dimensions() == [1, 6, 6, 4]


@pytest.mark.parametrize(("dtype_name", "dtype"), _floating_convolution_dtypes())
def test_conv3d_accepts_cudnn_frontend_floating_dtype_footprint_at_api_boundary(dtype_name: str, dtype: thor.DataType):
    n = _net(f"test_net_conv3d_dtype_{dtype_name}")
    x = _volume_input(n, 3, 4, 8, 8, dtype)

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=4,
        filter_depth=3,
        filter_height=3,
        filter_width=3,
        padding=(1, 1, 1, 1, 1, 1),
        activation=None,
    )

    y = conv.get_feature_output()
    assert y.get_dimensions() == [4, 8, 8, 4]
    assert y.get_data_type() == dtype


@pytest.mark.parametrize("has_bias", [True, False])
def test_conv3d_has_bias_controls_architecture_and_parameter_set(has_bias: bool):
    n = _net(f"test_net_conv3d_bias_{has_bias}")
    x = _volume_input(n, 3, 4, 8, 8)

    conv = thor.layers.Convolution3d(
        n,
        x,
        4,
        3,
        3,
        3,
        padding=(1, 1, 1, 1, 1, 1),
        has_bias=has_bias,
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == [4, 8, 8, 4]
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["has_bias"] is has_bias
    _assert_parameter_shape(arch, "weights", [4, 3, 3, 3, 3])
    if has_bias:
        _assert_parameter_shape(arch, "biases", [4])
    else:
        assert "biases" not in arch["parameters"]


def test_conv3d_omitted_activation_defaults_to_swish_and_none_disables_activation():
    default_net = _net("test_net_conv3d_default_activation")
    default_x = _volume_input(default_net, 3, 4, 8, 8, thor.DataType.fp16)
    thor.layers.Convolution3d(default_net, default_x, 4, 3, 3, 3)
    default_arch = _only_layer_architecture(default_net, "convolution_3d")
    assert default_arch["activation"]["layer_type"] == "swish"

    linear_net = thor.Network("test_net_conv3d_linear")
    linear_x = _volume_input(linear_net, 3, 4, 8, 8, thor.DataType.fp16)
    thor.layers.Convolution3d(linear_net, linear_x, 4, 3, 3, 3, activation=None)
    linear_arch = _only_layer_architecture(linear_net, "convolution_3d")
    assert linear_arch["activation"] is None


def test_conv3d_accepts_stitched_activation_without_extra_api_layer():
    n = _net("test_net_conv3d_tanh")
    x = _volume_input(n, 3, 6, 8, 8, thor.DataType.fp16)

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=4,
        filter_depth=3,
        filter_height=3,
        filter_width=3,
        depth_stride=1,
        vertical_stride=1,
        horizontal_stride=1,
        padding=(1, 1, 1, 1, 1, 1),
        has_bias=True,
        activation=thor.activations.Tanh(),
    )

    y = conv.get_feature_output()
    assert y.get_dimensions() == [6, 8, 8, 4]
    assert y.get_data_type() == thor.DataType.fp16
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["activation"]["layer_type"] == "tanh"
    assert len(_layers(n, "tanh")) == 0


def test_conv3d_accepts_custom_initializers_and_serializes_parameter_initializers():
    n = _net("test_net_conv3d_initializers")
    x = _volume_input(n, 3, 4, 8, 8)
    weights_initializer = thor.initializers.Glorot(thor.initializers.Glorot.Mode.UNIFORM)
    biases_initializer = thor.initializers.Glorot(thor.initializers.Glorot.Mode.NORMAL)

    thor.layers.Convolution3d(
        n,
        x,
        4,
        3,
        3,
        3,
        padding=(1, 1, 1, 1, 1, 1),
        weights_initializer=weights_initializer,
        biases_initializer=biases_initializer,
        activation=None,
    )

    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["parameters"]["weights"]["initializer"] is not None
    assert arch["parameters"]["biases"]["initializer"] is not None


def test_conv3d_accepts_epilogue_expression_and_serializes_it():
    n = thor.Network("test_net_conv3d_epilogue")
    x = _volume_input(n, 3, 4, 8, 8, thor.DataType.fp16)

    epilogue_input = thor.layers.Convolution3d.epilogue_input(
        output_dtype=thor.DataType.fp32,
        compute_dtype=thor.DataType.fp32,
    )
    epilogue = epilogue_input * 2.0 + 1.0

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=4,
        filter_depth=3,
        filter_height=3,
        filter_width=3,
        padding=(1, 1, 1, 1, 1, 1),
        activation=None,
        epilogue=epilogue,
    )

    assert conv.get_feature_output().get_dimensions() == [4, 8, 8, 4]
    arch = _only_layer_architecture(n, "convolution_3d")
    assert arch["activation"] is None
    assert arch["epilogue"] is not None
    assert arch["epilogue"]["expected_input_names"] == ["__convolution_3d_epilogue_input"]
    assert arch["epilogue"]["expected_output_names"] == ["__convolution_3d_epilogue_output"]


@pytest.mark.parametrize(("output_dtype", "compute_dtype"), [(None, None), (thor.DataType.fp16, thor.DataType.fp16), (thor.DataType.fp32, thor.DataType.fp32)])
def test_conv3d_epilogue_input_accepts_default_and_explicit_dtypes(output_dtype, compute_dtype):
    kwargs = {}
    if output_dtype is not None:
        kwargs["output_dtype"] = output_dtype
    if compute_dtype is not None:
        kwargs["compute_dtype"] = compute_dtype

    epilogue_input = thor.layers.Convolution3d.epilogue_input(**kwargs)
    assert epilogue_input is not None


def test_conv3d_rejects_feature_input_wrong_rank():
    n = _net("test_net_conv3d_bad_rank")
    x = thor.Tensor([3, 8, 8], thor.DataType.fp16)

    with pytest.raises(ValueError, match=r"feature_input must be a 4D DHWC tensor"):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3)


def test_conv3d_rejects_zero_or_invalid_params():
    n = _net("test_net_conv3d_bad_params")
    x = _volume_input(n, 3, 6, 8, 8)

    with pytest.raises(ValueError, match=r"num_output_channels must be > 0"):
        thor.layers.Convolution3d(n, x, 0, 3, 3, 3)

    with pytest.raises(ValueError, match=r"filter_depth, filter_height, and filter_width"):
        thor.layers.Convolution3d(n, x, 4, 0, 3, 3)

    with pytest.raises(ValueError, match=r"filter_depth, filter_height, and filter_width"):
        thor.layers.Convolution3d(n, x, 4, 3, 0, 3)

    with pytest.raises(ValueError, match=r"filter_depth, filter_height, and filter_width"):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 0)

    with pytest.raises(ValueError, match=r"depth_stride, vertical_stride, and horizontal_stride"):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, 0, 1, 1)

    with pytest.raises(ValueError, match=r"depth_stride, vertical_stride, and horizontal_stride"):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, 1, 0, 1)

    with pytest.raises(ValueError, match=r"depth_stride, vertical_stride, and horizontal_stride"):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, 1, 1, 0)


def test_conv3d_rejects_filter_larger_than_padded_input_and_accepts_when_padding_makes_it_fit():
    n = _net("test_net_conv3d_filter_fit")
    x = _volume_input(n, 3, 4, 4, 4)

    with pytest.raises(ValueError, match=r"effective size .* larger than padded input"):
        thor.layers.Convolution3d(n, x, 8, 5, 3, 3)

    with pytest.raises(ValueError, match=r"effective size .* larger than padded input"):
        thor.layers.Convolution3d(n, x, 8, 3, 5, 3)

    with pytest.raises(ValueError, match=r"effective size .* larger than padded input"):
        thor.layers.Convolution3d(n, x, 8, 3, 3, 5)

    conv = thor.layers.Convolution3d(
        n,
        x,
        num_output_channels=8,
        filter_depth=5,
        filter_height=5,
        filter_width=5,
        depth_stride=1,
        vertical_stride=1,
        horizontal_stride=1,
        padding=(1, 1, 1, 1, 1, 1),
        activation=None,
    )
    assert isinstance(conv, thor.layers.Convolution3d)
    assert conv.get_feature_output().get_dimensions() == [2, 2, 2, 8]


def test_conv3d_rejects_wrong_types_and_arity():
    n = _net("test_net_conv3d_wrong_types")
    x = _volume_input(n, 3, 4, 8, 8)

    with pytest.raises(TypeError):
        thor.layers.Convolution3d()

    with pytest.raises(TypeError):
        thor.layers.Convolution3d(n, x)

    with pytest.raises(TypeError):
        thor.layers.Convolution3d("not a network", x, 4, 3, 3, 3)

    with pytest.raises(TypeError):
        thor.layers.Convolution3d(n, "not a tensor", 4, 3, 3, 3)

    with pytest.raises(TypeError):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, has_bias="yes")

    with pytest.raises(TypeError):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, activation=123)

    with pytest.raises(TypeError):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, weights_initializer=123)


def test_conv3d_rejects_wrong_epilogue_type():
    n = _net("test_net_conv3d_bad_epilogue")
    x = _volume_input(n, 3, 4, 8, 8)

    with pytest.raises(TypeError, match=r"argument 'epilogue'.*thor\.physical\.Expression or None"):
        thor.layers.Convolution3d(n, x, 4, 3, 3, 3, epilogue=123)


# direct: on the direct kernels. contested: on the faster of them and cuDNN, timed when the layer is placed.
@pytest.mark.parametrize(
    "num_output_channels, groups, filter_size, kwargs, direct, contested",
    [
        (16, 16, 3, {"padding": "same"}, True, False),  # Swish, the default
        (16, 16, 3, {"padding": "same", "activation": None}, True, False),
        (16, 16, 3, {"padding": "same", "depth_stride": 2, "vertical_stride": 2, "horizontal_stride": 2}, True, False),
        (16, 16, 5, {"padding": "same"}, True, False),  # a filter no one thread holds: in parts
        (16, 8, 3, {"padding": "same"}, False, True),  # 2 in, 2 out a group
        (16, 1, 3, {"padding": "same"}, False, False),  # channel mixing of 16: cuDNN's
    ],
)
def test_conv3d_depthwise_takes_the_direct_kernel(num_output_channels, groups, filter_size, kwargs, direct, contested):
    n = _net(f"test_conv3d_direct_{num_output_channels}_{groups}_{filter_size}")
    x = _volume_input(n, 16, 8, 9, 10, thor.DataType.bf16)
    conv = thor.layers.Convolution3d(n, x, num_output_channels, filter_size, filter_size, filter_size, groups=groups, **kwargs)
    assert conv.get_uses_direct_kernel() is direct
    assert conv.get_contests_direct_kernel() is contested
