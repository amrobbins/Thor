import json

import pytest

import thor


def _net(name: str = "test_net_conv2d"):
    return thor.Network(name)


def _image_input(n: thor.Network, c: int, h: int, w: int, dtype=thor.DataType.fp16, name: str = "input"):
    """A channels-last [h, w, c] network input (Convolution2d's layout)."""
    ni = thor.layers.NetworkInput(n, name, [h, w, c], dtype)
    return ni.get_feature_output()


def _architecture(n: thor.Network):
    return json.loads(n.get_architecture_json())


def _layers(n: thor.Network, layer_type: str):
    return [layer for layer in _architecture(n)["layers"] if layer["layer_type"] == layer_type]


def _only_layer_architecture(n: thor.Network, layer_type: str):
    layers = _layers(n, layer_type)
    assert len(layers) == 1
    return layers[0]


def _conv2d_output_shape(
        chw, k: int, fh: int, fw: int, sh: int = 1, sw: int = 1, padding=(0, 0, 0, 0), dh: int = 1, dw: int = 1):
    _, h, w = chw
    top, bottom, left, right = padding
    effective_h = dh * (fh - 1) + 1
    effective_w = dw * (fw - 1) + 1
    oh = (h + top + bottom - effective_h) // sh + 1
    ow = (w + left + right - effective_w) // sw + 1
    return [oh, ow, k]


def _floating_convolution_dtypes():
    names = ["fp8_e4m3", "fp8_e5m2", "fp16", "bf16", "fp32"]
    return [(name, getattr(thor.DataType, name)) for name in names if hasattr(thor.DataType, name)]


def _assert_parameter_shape(arch, name: str, shape):
    assert name in arch["parameters"]
    assert arch["parameters"][name]["name"] == name
    assert arch["parameters"][name]["shape"] == shape
    assert arch["parameters"][name]["trainable"] is True
    assert arch["parameters"][name]["training_enabled"] is True

def test_conv2d_constructs_defaults_architecture_parameters_and_output_shape_dtype():
    n = _net()
    x = _image_input(n, 3, 32, 32, thor.DataType.fp16)

    conv = thor.layers.Convolution2d(n, x, num_output_channels=16, filter_height=3, filter_width=3)

    assert isinstance(conv, thor.layers.Convolution2d)
    y = conv.get_feature_output()
    assert isinstance(y, thor.Tensor)
    assert y.get_dimensions() == [30, 30, 16]
    assert y.get_data_type() == thor.DataType.fp16

    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["factory"] == "learning"
    assert arch["version"] == "1.0.0"
    assert arch["layer_type"] == "convolution_2d"
    assert "data_layout" not in arch
    assert arch["filter_height"] == 3
    assert arch["filter_width"] == 3
    assert arch["vertical_stride"] == 1
    assert arch["horizontal_stride"] == 1
    assert arch["padding_mode"] == "valid"
    assert arch["padding_top"] == 0
    assert arch["padding_bottom"] == 0
    assert arch["padding_left"] == 0
    assert arch["padding_right"] == 0
    assert "vertical_padding" not in arch
    assert "horizontal_padding" not in arch
    assert arch["vertical_dilation"] == 1
    assert arch["horizontal_dilation"] == 1
    assert arch["num_output_channels"] == 16
    assert arch["groups"] == 1
    assert arch["has_bias"] is True
    assert conv.get_compute_data_type() == thor.DataType.fp32
    assert arch["compute_data_type"] == "fp32"
    assert arch["activation"]["layer_type"] == "swish"
    assert arch["epilogue"] is None
    assert len(arch["inputs"]) == 1
    assert len(arch["outputs"]) == 1
    _assert_parameter_shape(arch, "weights", [16, 3, 3, 3])
    _assert_parameter_shape(arch, "biases", [16])


def test_conv2d_explicit_tf32_compute_requires_fp32_storage():
    n = _net("test_conv2d_tf32")
    x = _image_input(n, 4, 8, 8, thor.DataType.fp32)
    conv = thor.layers.Convolution2d(
        n, x, 8, 3, 3, activation=None, compute_data_type=thor.DataType.tf32)
    assert conv.get_compute_data_type() == thor.DataType.tf32
    assert _only_layer_architecture(n, "convolution_2d")["compute_data_type"] == "tf32"

    n_bad = _net("test_conv2d_tf32_bad_storage")
    x_bad = _image_input(n_bad, 4, 8, 8, thor.DataType.fp16)
    with pytest.raises(ValueError, match="TF32 compute requires FP32"):
        thor.layers.Convolution2d(
            n_bad, x_bad, 8, 3, 3, activation=None, compute_data_type=thor.DataType.tf32)


def test_conv2d_fp8_block_scaling_takes_a_bool_or_a_recipe_and_serializes_it():
    recipe = thor.physical.Fp8MatmulRecipe
    cases = [
        (None, None),
        (False, None),
        (recipe(forward=False, lhs_gradient=False, rhs_gradient=False), None),
        (True, (True, True, True)),
        (recipe(), (True, True, True)),
        (recipe(lhs_gradient=False, rhs_gradient=False), (True, False, False)),
        (recipe(forward=False, lhs_gradient=False), (False, False, True)),
    ]
    for setting, expected in cases:
        n = _net("test_conv2d_fp8")
        x = _image_input(n, 32, 7, 7, thor.DataType.bf16)
        conv = thor.layers.Convolution2d(
            n, x, 64, 3, 3, padding="same", activation=None, fp8_block_scaling=setting)
        got = conv.get_fp8_block_scaling()
        arch = _only_layer_architecture(n, "convolution_2d")
        if expected is None:
            assert got is None, setting
            assert arch["fp8_block_scaling"] is None, setting
        else:
            assert isinstance(got, recipe)
            assert (got.forward, got.lhs_gradient, got.rhs_gradient) == expected, setting
            assert arch["fp8_block_scaling"] == {
                "forward": expected[0],
                "input_gradient": expected[1],
                "weights_gradient": expected[2],
            }

    n = _net("test_conv2d_fp8_types")
    x = _image_input(n, 32, 7, 7, thor.DataType.bf16)
    for bad in (1, "yes", {"forward": True}):
        with pytest.raises(TypeError, match="fp8_block_scaling"):
            thor.layers.Convolution2d(n, x, 64, 3, 3, activation=None, fp8_block_scaling=bad)


@pytest.mark.parametrize(
    ("input_shape", "num_output_channels", "filter_shape", "stride", "padding"),
    [
        ((1, 5, 7), 2, (1, 1), (1, 1), (0, 0, 0, 0)),
        ((3, 8, 9), 4, (3, 2), (1, 2), (1, 2, 0, 1)),
        ((2, 11, 13), 5, (4, 5), (2, 3), (2, 1, 1, 3)),
        ((4, 6, 6), 7, (5, 5), (1, 1), (2, 2, 2, 2)),
    ],
)
def test_conv2d_output_shape_matches_convolution_formula(input_shape, num_output_channels, filter_shape, stride, padding):
    n = _net("test_net_conv2d_shape")
    x = _image_input(n, *input_shape, dtype=thor.DataType.fp16)
    fh, fw = filter_shape
    sh, sw = stride
    top, bottom, left, right = padding

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=num_output_channels,
        filter_height=fh,
        filter_width=fw,
        vertical_stride=sh,
        horizontal_stride=sw,
        padding=padding,
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == _conv2d_output_shape(
        input_shape, num_output_channels, fh, fw, sh, sw, padding)
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["filter_height"] == fh
    assert arch["filter_width"] == fw
    assert arch["vertical_stride"] == sh
    assert arch["horizontal_stride"] == sw
    assert arch["padding_mode"] == "explicit"
    assert arch["padding_top"] == top
    assert arch["padding_bottom"] == bottom
    assert arch["padding_left"] == left
    assert arch["padding_right"] == right


@pytest.mark.parametrize("dilation", [2, (2, 3), [3, 2]])
def test_conv2d_dilation_updates_output_shape_and_architecture(dilation):
    n = _net("test_net_conv2d_dilation")
    x = _image_input(n, 3, 11, 13, thor.DataType.fp16)
    dh, dw = (dilation, dilation) if isinstance(dilation, int) else dilation

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=5,
        filter_height=3,
        filter_width=2,
        vertical_stride=2,
        horizontal_stride=1,
        padding=(1, 1, 2, 2),
        activation=None,
        dilation=dilation,
    )

    assert conv.get_feature_output().get_dimensions() == _conv2d_output_shape(
        (3, 11, 13), 5, 3, 2, 2, 1, (1, 1, 2, 2), dh, dw)
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["vertical_dilation"] == dh
    assert arch["horizontal_dilation"] == dw


@pytest.mark.parametrize("dilation", [0, (0, 1), (1, 0), (1,), (1, 2, 3), "2"])
def test_conv2d_rejects_invalid_dilation(dilation):
    n = _net("test_net_conv2d_bad_dilation")
    x = _image_input(n, 3, 8, 8, thor.DataType.fp16)
    with pytest.raises((TypeError, ValueError)):
        thor.layers.Convolution2d(n, x, 4, 3, 3, dilation=dilation)


@pytest.mark.parametrize("padding", [0, (1, 1), (1, 1, 1), (1, 1, 1, 1, 1), (-1, 0, 0, 0), "bogus", "explicit"])
def test_conv2d_rejects_invalid_padding(padding):
    n = _net("test_net_conv2d_bad_padding")
    x = _image_input(n, 3, 8, 8, thor.DataType.fp16)
    with pytest.raises((TypeError, ValueError)):
        thor.layers.Convolution2d(n, x, 4, 3, 3, padding=padding)


@pytest.mark.parametrize(
    ("input_shape", "filter_shape", "stride", "dilation", "expected_padding", "expected_shape"),
    [
        ((2, 7, 9), (4, 4), (1, 1), (1, 1), (1, 2, 1, 2), [7, 9, 3]),
        ((2, 8, 9), (3, 3), (2, 2), (1, 1), (0, 1, 1, 1), [4, 5, 3]),
        ((2, 9, 10), (3, 2), (1, 1), (2, 3), (2, 2, 1, 2), [9, 10, 3]),
        ((2, 10, 11), (4, 3), (2, 3), (2, 2), (2, 3, 1, 2), [5, 4, 3]),
    ],
)
def test_conv2d_same_upper_is_stride_dilation_and_odd_padding_aware(
        input_shape, filter_shape, stride, dilation, expected_padding, expected_shape):
    n = _net("test_net_conv2d_same_upper")
    x = _image_input(n, *input_shape, dtype=thor.DataType.fp16)
    fh, fw = filter_shape
    sh, sw = stride
    dh, dw = dilation

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=3,
        filter_height=fh,
        filter_width=fw,
        vertical_stride=sh,
        horizontal_stride=sw,
        dilation=(dh, dw),
        padding="same",
        activation=None,
    )

    assert conv.get_feature_output().get_dimensions() == expected_shape
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["padding_mode"] == "same_upper"
    assert (
        arch["padding_top"],
        arch["padding_bottom"],
        arch["padding_left"],
        arch["padding_right"],
    ) == expected_padding

def test_conv2d_valid_string_matches_default_and_explicit_zero_padding():
    configs = []
    for name, padding in (("default", None), ("valid", "valid"), ("explicit", (0, 0, 0, 0))):
        n = _net(f"test_net_conv2d_valid_{name}")
        x = _image_input(n, 2, 8, 9, thor.DataType.fp16)
        kwargs = {} if padding is None else {"padding": padding}
        conv = thor.layers.Convolution2d(
            n, x, 3, 3, 2, vertical_stride=2, horizontal_stride=1, activation=None, **kwargs)
        configs.append((conv.get_feature_output().get_dimensions(), _only_layer_architecture(n, "convolution_2d")))

    assert configs[0][0] == configs[1][0] == configs[2][0]
    assert configs[0][1]["padding_mode"] == "valid"
    assert configs[1][1]["padding_mode"] == "valid"
    assert configs[2][1]["padding_mode"] == "explicit"
    for _, arch in configs:
        assert (arch["padding_top"], arch["padding_bottom"], arch["padding_left"], arch["padding_right"]) == (0, 0, 0, 0)

def test_conv2d_legacy_symmetric_padding_keywords_are_not_supported():
    n = _net("test_net_conv2d_no_legacy_padding")
    x = _image_input(n, 3, 8, 8, thor.DataType.fp16)
    with pytest.raises(TypeError):
        thor.layers.Convolution2d(n, x, 4, 3, 3, vertical_padding=1)
    with pytest.raises(TypeError):
        thor.layers.Convolution2d(n, x, 4, 3, 3, horizontal_padding=1)


@pytest.mark.parametrize(("dtype_name", "dtype"), _floating_convolution_dtypes())
def test_conv2d_accepts_cudnn_frontend_floating_dtype_footprint_at_api_boundary(dtype_name: str, dtype: thor.DataType):
    n = _net(f"test_net_conv2d_dtype_{dtype_name}")
    x = _image_input(n, 3, 8, 8, dtype)

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=4,
        filter_height=3,
        filter_width=3,
        padding=(1, 1, 1, 1),
        activation=None,
    )

    y = conv.get_feature_output()
    assert y.get_dimensions() == [8, 8, 4]
    assert y.get_data_type() == dtype


@pytest.mark.parametrize("has_bias", [True, False])
def test_conv2d_has_bias_controls_architecture_and_parameter_set(has_bias: bool):
    n = _net(f"test_net_conv2d_bias_{has_bias}")
    x = _image_input(n, 3, 8, 8)

    conv = thor.layers.Convolution2d(n, x, 4, 3, 3, padding=(1, 1, 1, 1), has_bias=has_bias, activation=None)

    assert conv.get_feature_output().get_dimensions() == [8, 8, 4]
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["has_bias"] is has_bias
    _assert_parameter_shape(arch, "weights", [4, 3, 3, 3])
    if has_bias:
        _assert_parameter_shape(arch, "biases", [4])
    else:
        assert "biases" not in arch["parameters"]

def test_conv2d_omitted_activation_defaults_to_swish_and_none_disables_activation():
    default_net = _net("test_net_conv2d_default_activation")
    default_x = _image_input(default_net, 3, 8, 8, thor.DataType.fp16)
    thor.layers.Convolution2d(default_net, default_x, 4, 3, 3)
    default_arch = _only_layer_architecture(default_net, "convolution_2d")
    assert default_arch["activation"]["layer_type"] == "swish"

    linear_net = thor.Network("test_net_conv2d_linear")
    linear_x = _image_input(linear_net, 3, 8, 8, thor.DataType.fp16)
    thor.layers.Convolution2d(linear_net, linear_x, 4, 3, 3, activation=None)
    linear_arch = _only_layer_architecture(linear_net, "convolution_2d")
    assert linear_arch["activation"] is None

def test_conv2d_accepts_stitched_activation_without_extra_api_layer():
    n = _net("test_net_conv2d_tanh")
    x = _image_input(n, 3, 8, 8, thor.DataType.fp16)

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=4,
        filter_height=3,
        filter_width=3,
        vertical_stride=1,
        horizontal_stride=1,
        padding=(1, 1, 1, 1),
        has_bias=True,
        activation=thor.activations.Tanh(),
    )

    y = conv.get_feature_output()
    assert y.get_dimensions() == [8, 8, 4]
    assert y.get_data_type() == thor.DataType.fp16
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["activation"]["layer_type"] == "tanh"
    assert len(_layers(n, "tanh")) == 0

def test_conv2d_accepts_custom_initializers_and_serializes_parameter_initializers():
    n = _net("test_net_conv2d_initializers")
    x = _image_input(n, 3, 8, 8)
    weights_initializer = thor.initializers.Glorot(thor.initializers.Glorot.Mode.UNIFORM)
    biases_initializer = thor.initializers.Glorot(thor.initializers.Glorot.Mode.NORMAL)

    thor.layers.Convolution2d(
        n,
        x,
        4,
        3,
        3,
        padding=(1, 1, 1, 1),
        weights_initializer=weights_initializer,
        biases_initializer=biases_initializer,
        activation=None,
    )

    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["parameters"]["weights"]["initializer"] is not None
    assert arch["parameters"]["biases"]["initializer"] is not None

def test_conv2d_accepts_epilogue_expression_and_serializes_it():
    n = thor.Network("test_net_conv2d_epilogue")
    x = _image_input(n, 3, 8, 8, thor.DataType.fp16)

    epilogue_input = thor.layers.Convolution2d.epilogue_input(
        output_dtype=thor.DataType.fp32,
        compute_dtype=thor.DataType.fp32,
    )
    epilogue = epilogue_input * 2.0 + 1.0

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=4,
        filter_height=3,
        filter_width=3,
        padding=(1, 1, 1, 1),
        activation=None,
        epilogue=epilogue,
    )

    assert conv.get_feature_output().get_dimensions() == [8, 8, 4]
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["activation"] is None
    assert arch["epilogue"] is not None
    assert arch["epilogue"]["expected_input_names"] == ["__convolution_2d_epilogue_input"]
    assert arch["epilogue"]["expected_output_names"] == ["__convolution_2d_epilogue_output"]


@pytest.mark.parametrize(("output_dtype", "compute_dtype"), [(None, None), (thor.DataType.fp16, thor.DataType.fp16), (thor.DataType.fp32, thor.DataType.fp32)])
def test_conv2d_epilogue_input_accepts_default_and_explicit_dtypes(output_dtype, compute_dtype):
    kwargs = {}
    if output_dtype is not None:
        kwargs["output_dtype"] = output_dtype
    if compute_dtype is not None:
        kwargs["compute_dtype"] = compute_dtype

    epilogue_input = thor.layers.Convolution2d.epilogue_input(**kwargs)
    assert epilogue_input is not None

def test_conv2d_accepts_multi_input_epilogue_and_serializes_auxiliary_bindings():
    n = thor.Network("test_net_conv2d_multi_input_epilogue")
    x = _image_input(n, 3, 8, 8, thor.DataType.fp16, name="x")
    residual = _image_input(n, 4, 8, 8, thor.DataType.fp16, name="residual")

    conv_out = thor.layers.Convolution2d.epilogue_input(
        output_dtype=thor.DataType.fp16,
        compute_dtype=thor.DataType.fp32,
    )
    skip = thor.layers.Convolution2d.epilogue_aux_input(
        "residual",
        output_dtype=thor.DataType.fp16,
        compute_dtype=thor.DataType.fp32,
    )
    epilogue = conv_out + skip

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=4,
        filter_height=3,
        filter_width=3,
        padding=(1, 1, 1, 1),
        has_bias=False,
        activation=None,
        epilogue=epilogue,
        epilogue_inputs={"residual": residual},
    )

    assert conv.get_feature_output().get_dimensions() == [8, 8, 4]
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["activation"] is None
    assert arch["epilogue"] is not None
    assert set(arch["epilogue"]["expected_input_names"]) == {"__convolution_2d_epilogue_input", "residual"}
    assert arch["epilogue"]["expected_output_names"] == ["__convolution_2d_epilogue_output"]
    assert len(arch["inputs"]) == 1
    assert arch["epilogue_inputs"][0]["name"] == "residual"
    assert arch["epilogue_inputs"][0]["tensor"]["id"] == residual.get_id()


@pytest.mark.parametrize("bad_name", ["", "__residual", "feature_input", "feature_output", "weights", "biases"])
def test_conv2d_epilogue_aux_input_rejects_reserved_names(bad_name):
    with pytest.raises(Exception):
        thor.layers.Convolution2d.epilogue_aux_input(bad_name)

def test_conv2d_rejects_feature_input_wrong_rank():
    n = _net("test_net_conv2d_bad_rank")
    x = thor.Tensor([32, 32], thor.DataType.fp16)

    with pytest.raises(ValueError, match=r"feature_input must be a 3D HWC tensor"):
        thor.layers.Convolution2d(n, x, 16, 3, 3)

def test_conv2d_rejects_zero_or_invalid_params():
    n = _net("test_net_conv2d_bad_params")
    x = _image_input(n, 3, 8, 8)

    with pytest.raises(ValueError, match=r"num_output_channels must be > 0"):
        thor.layers.Convolution2d(n, x, 0, 3, 3)

    with pytest.raises(ValueError, match=r"filter_height and filter_width must be >= 1"):
        thor.layers.Convolution2d(n, x, 8, 0, 3)

    with pytest.raises(ValueError, match=r"filter_height and filter_width must be >= 1"):
        thor.layers.Convolution2d(n, x, 8, 3, 0)

    with pytest.raises(ValueError, match=r"vertical_stride and horizontal_stride must be >= 1"):
        thor.layers.Convolution2d(n, x, 8, 3, 3, 0, 1)

    with pytest.raises(ValueError, match=r"vertical_stride and horizontal_stride must be >= 1"):
        thor.layers.Convolution2d(n, x, 8, 3, 3, 1, 0)

def test_conv2d_rejects_filter_larger_than_padded_input_by_axis_and_accepts_when_padding_makes_it_fit():
    n = _net("test_net_conv2d_filter_fit")
    x = _image_input(n, 3, 4, 4)

    with pytest.raises(ValueError, match=r"filter_height .* larger than padded input height"):
        thor.layers.Convolution2d(n, x, 8, 5, 3)

    with pytest.raises(ValueError, match=r"filter_width .* larger than padded input width"):
        thor.layers.Convolution2d(n, x, 8, 3, 5)

    conv = thor.layers.Convolution2d(
        n,
        x,
        num_output_channels=8,
        filter_height=5,
        filter_width=5,
        vertical_stride=1,
        horizontal_stride=1,
        padding=(1, 1, 1, 1),
        activation=None,
    )
    assert isinstance(conv, thor.layers.Convolution2d)
    assert conv.get_feature_output().get_dimensions() == [2, 2, 8]

def test_conv2d_rejects_wrong_types_and_arity():
    n = _net("test_net_conv2d_wrong_types")
    x = _image_input(n, 3, 8, 8)

    with pytest.raises(TypeError):
        thor.layers.Convolution2d()

    with pytest.raises(TypeError):
        thor.layers.Convolution2d(n, x)

    with pytest.raises(TypeError):
        thor.layers.Convolution2d("not a network", x, 8, 3, 3)

    with pytest.raises(TypeError):
        thor.layers.Convolution2d(n, "not a tensor", 8, 3, 3)

    with pytest.raises(TypeError):
        thor.layers.Convolution2d(n, x, 8, 3, 3, has_bias="yes")

    with pytest.raises(TypeError):
        thor.layers.Convolution2d(n, x, 8, 3, 3, activation=123)

    with pytest.raises(TypeError):
        thor.layers.Convolution2d(n, x, 8, 3, 3, weights_initializer=123)

def test_conv2d_rejects_wrong_epilogue_type():
    n = _net("test_net_conv2d_bad_epilogue")
    x = _image_input(n, 3, 8, 8)

    with pytest.raises(TypeError, match=r"argument 'epilogue'.*thor\.physical\.Expression or None"):
        thor.layers.Convolution2d(n, x, 4, 3, 3, epilogue=123)


def test_conv2d_grouped_and_depthwise_parameter_shapes():
    n = _net("test_conv2d_grouped")
    x = _image_input(n, 8, 12, 12, thor.DataType.fp16)
    thor.layers.Convolution2d(n, x, 12, 3, 3, groups=4, activation=None)
    arch = _only_layer_architecture(n, "convolution_2d")
    assert arch["groups"] == 4
    assert arch["parameters"]["weights"]["shape"] == [12, 3, 3, 2]

    n2 = _net("test_conv2d_depthwise")
    x2 = _image_input(n2, 8, 12, 12, thor.DataType.fp16)
    thor.layers.Convolution2d(n2, x2, 8, 3, 3, groups=8, padding="same", activation=None)
    assert _only_layer_architecture(n2, "convolution_2d")["parameters"]["weights"]["shape"] == [8, 3, 3, 1]


@pytest.mark.parametrize("groups", [0, 3, 5])
def test_conv2d_rejects_invalid_groups(groups):
    n = _net(f"test_conv2d_bad_groups_{groups}")
    x = _image_input(n, 8, 12, 12, thor.DataType.fp16)
    with pytest.raises(ValueError, match="groups"):
        thor.layers.Convolution2d(n, x, 12, 3, 3, groups=groups)


# direct: on the direct kernels. contested: on the faster of them and cuDNN, timed when the layer is placed.
@pytest.mark.parametrize(
    "num_output_channels, groups, filter_size, kwargs, direct, contested",
    [
        (8, 8, 3, {"padding": "same"}, True, False),  # Swish, the default
        (8, 8, 3, {"padding": "same", "activation": None}, True, False),
        (8, 8, 3, {"padding": "same", "vertical_stride": 2, "horizontal_stride": 2}, True, False),
        (8, 8, 9, {"padding": "same"}, True, False),
        (8, 8, 11, {"padding": "same"}, True, False),  # a filter no one thread holds: in parts
        (8, 8, 21, {"padding": "same"}, True, False),  # 441 taps, seven kernels a pass
        (8, 4, 3, {"padding": "same"}, False, True),  # 2 in, 2 out a group
        (16, 8, 3, {"padding": "same"}, False, True),  # a depth multiplier
        (8, 1, 3, {"padding": "same"}, False, True),  # channel mixing, 8 to 8
    ],
)
def test_conv2d_depthwise_takes_the_direct_kernel(num_output_channels, groups, filter_size, kwargs, direct, contested):
    n = _net(f"test_conv2d_direct_{num_output_channels}_{groups}_{filter_size}")
    x = _image_input(n, 8, 16, 17, thor.DataType.bf16)
    conv = thor.layers.Convolution2d(n, x, num_output_channels, filter_size, filter_size, groups=groups, **kwargs)
    assert conv.get_uses_direct_kernel() is direct
    assert conv.get_contests_direct_kernel() is contested
