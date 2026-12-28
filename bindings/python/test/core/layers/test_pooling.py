# test/test_layers_pooling.py
import pytest
import thor


def _net():
    return thor.Network("test_net_pooling")


def _chw(c, h, w, dtype=thor.DataType.fp16):
    # API tensor: channels-last without batch => [H, W, C]
    return thor.Tensor([h, w, c], dtype)


def test_pooling_constructs_valid_max():
    n = _net()
    x = _chw(8, 32, 32, thor.DataType.fp16)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, window=[2, 2], stride=[2, 2])
    assert p is not None
    assert isinstance(p, thor.layers.Pooling)
    assert p.get_pooling_type() == thor.layers.Pooling.Type.max
    assert p.get_window() == [2, 2]
    assert p.get_output_dimensions() == [16, 16, 8]


def test_pooling_constructs_valid_average_with_padding():
    n = _net()
    x = _chw(3, 5, 5, thor.DataType.fp16)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.average, [3, 3], padding=[1, 1])
    assert isinstance(p, thor.layers.Pooling)
    assert p.get_pooling_type() == thor.layers.Pooling.Type.average
    assert p.get_padding_before() == [1, 1]
    assert p.get_padding_after() == [1, 1]
    assert p.get_output_dimensions() == [5, 5, 3]


def test_pooling_takes_its_rank_from_window_one_spatial_axis():
    n = _net()
    x = thor.Tensor([19, 8], thor.DataType.fp32)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, [3], stride=[2], padding=[1])
    assert p.get_spatial_rank() == 1
    assert p.get_window() == [3]
    assert p.get_stride() == [2]
    assert p.get_padding_before() == [1]
    assert p.get_padding_after() == [1]
    # (19 + 2 - 3) // 2 + 1 = 10
    assert p.get_output_dimensions() == [10, 8]
    assert p.get_feature_output().get_dimensions() == [10, 8]


def test_pooling_takes_its_rank_from_window_two_spatial_axes():
    n = _net()
    x = _chw(16, 9, 8, thor.DataType.bf16)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, window=[3, 2], stride=[2, 1], padding=[1, 0], padding_after=[0, 1])
    assert p.get_spatial_rank() == 2
    assert p.get_window() == [3, 2]
    assert p.get_stride() == [2, 1]
    assert p.get_padding_before() == [1, 0]
    assert p.get_padding_after() == [0, 1]
    # (9 + 1 - 3) // 2 + 1 = 4, 8 + 1 - 2 + 1 = 8
    assert p.get_output_dimensions() == [4, 8, 16]


def test_pooling_takes_its_rank_from_window_three_spatial_axes():
    n = _net()
    x = thor.Tensor([8, 14, 14, 32], thor.DataType.fp16)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.average, [2, 3, 3], stride=[2, 2, 2], padding=[0, 1, 1])
    assert p.get_spatial_rank() == 3
    assert p.get_pooling_type() == thor.layers.Pooling.Type.average
    assert p.get_window() == [2, 3, 3]
    assert p.get_output_dimensions() == [4, 7, 7, 32]


def test_pooling_defaults_to_stride_one_without_padding():
    n = _net()
    x = _chw(4, 10, 9, thor.DataType.fp32)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, [3, 2])
    assert p.get_stride() == [1, 1]
    assert p.get_padding_before() == [0, 0]
    assert p.get_padding_after() == [0, 0]
    assert p.get_output_dimensions() == [8, 8, 4]


def test_pooling_same_padding_gives_the_ceiling_of_input_over_stride():
    n = _net()
    x = thor.Tensor([7, 10, 9, 4], thor.DataType.fp32)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, [3, 3, 2], stride=[2, 1, 2], same_padding=True)
    assert p.get_output_dimensions() == [4, 10, 5, 4]
    # An uneven padding's odd position is after the input.
    assert p.get_padding_before() == [1, 1, 0]
    assert p.get_padding_after() == [1, 1, 1]


def test_pooling_getters_round_trip():
    n = _net()
    x = _chw(8, 32, 32, thor.DataType.fp16)

    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, [2, 3], stride=[2, 4])
    assert p.get_pooling_type() == thor.layers.Pooling.Type.max
    assert p.get_window() == [2, 3]
    assert p.get_stride() == [2, 4]
    assert p.get_padding_before() == [0, 0]
    assert p.get_padding_after() == [0, 0]
    assert isinstance(p.get_spatial_rank(), int)
    assert all(isinstance(v, int) for v in p.get_window() + p.get_stride() + p.get_padding_before())

    out_dims = p.get_output_dimensions()
    assert isinstance(out_dims, (list, tuple))
    assert all(isinstance(d, int) for d in out_dims)
    # (32 - 2) // 2 + 1 = 16, (32 - 3) // 4 + 1 = 8
    assert out_dims == [16, 8, 8]

    # A padding of its own on each side: (5 + 1 + 2 - 3) + 1 = 6 rows, (5 + 2 + 2 - 3) + 1 = 7 columns.
    q = thor.layers.Pooling(n, _chw(3, 5, 5), thor.layers.Pooling.Type.average, [3, 3], padding=[1, 2], padding_after=[2, 2])
    assert q.get_padding_before() == [1, 2]
    assert q.get_padding_after() == [2, 2]
    assert q.get_output_dimensions() == [6, 7, 3]


def test_pooling_rejects_what_is_not_a_pooling():
    n = _net()
    x = _chw(4, 8, 8)
    max_type = thor.layers.Pooling.Type.max

    # An entry of window for each spatial axis of feature_input.
    with pytest.raises(ValueError, match=r"window has an entry for each spatial axis"):
        thor.layers.Pooling(n, x, max_type, [2])
    with pytest.raises(ValueError, match=r"window has an entry for each spatial axis"):
        thor.layers.Pooling(n, x, max_type, [2, 2, 2])
    with pytest.raises(ValueError, match=r"window has an entry for each spatial axis"):
        thor.layers.Pooling(n, thor.Tensor([4, 4, 4, 4, 4], thor.DataType.fp32), max_type, [2, 2, 2, 2])
    with pytest.raises(ValueError, match=r"window has an entry for each spatial axis"):
        thor.layers.Pooling(n, thor.Tensor([32, 32], thor.DataType.fp16), max_type, [2, 2])
    with pytest.raises(ValueError, match=r"an entry for each entry of window"):
        thor.layers.Pooling(n, x, max_type, [2, 2], stride=[2])
    with pytest.raises(ValueError, match=r"an entry for each entry of window"):
        thor.layers.Pooling(n, x, max_type, [2, 2], padding=[1, 1], padding_after=[1])

    with pytest.raises(ValueError, match=r"every entry of window must be >= 1. window=\[2, 0\]"):
        thor.layers.Pooling(n, x, max_type, [2, 0])
    with pytest.raises(ValueError, match=r"every entry of stride must be >= 1. stride=\[0, 1\]"):
        thor.layers.Pooling(n, x, max_type, [2, 2], stride=[0, 1])
    with pytest.raises(ValueError, match=r"window\[0\] 9 is larger than padded input axis 0 8"):
        thor.layers.Pooling(n, x, max_type, [9, 2])
    with pytest.raises(ValueError, match=r"window\[1\] 9 is larger than padded input axis 1 8"):
        thor.layers.Pooling(n, x, max_type, [2, 9])
    # Padding makes it feasible.
    assert isinstance(thor.layers.Pooling(n, x, max_type, [9, 2], padding=[1, 0]), thor.layers.Pooling)
    # A window of padding alone has nothing to pool.
    with pytest.raises(ValueError, match=r"must be less than window\[0\] 2"):
        thor.layers.Pooling(n, x, max_type, [2, 2], padding=[2, 0])
    with pytest.raises(ValueError, match=r"must be less than window\[1\] 3"):
        thor.layers.Pooling(n, x, max_type, [3, 3], padding=[0, 0], padding_after=[0, 3])

    # The padding is said one way.
    with pytest.raises(ValueError, match=r"same_padding is given without padding"):
        thor.layers.Pooling(n, x, max_type, [2, 2], padding=[1, 1], same_padding=True)
    with pytest.raises(ValueError, match=r"padding_after is given with padding"):
        thor.layers.Pooling(n, x, max_type, [2, 2], padding_after=[1, 1])

    # Values are pooled: fp32, fp16 or bf16.
    with pytest.raises(ValueError, match=r"must be fp32, fp16 or bf16"):
        thor.layers.Pooling(n, thor.Tensor([8, 8, 4], thor.DataType.int32), max_type, [2, 2])


def test_pooling_rejects_wrong_types_and_arity():
    n = _net()
    x = _chw(3, 4, 4)

    with pytest.raises(TypeError):
        thor.layers.Pooling()  # missing args

    with pytest.raises(TypeError):
        thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max)  # missing window

    with pytest.raises(TypeError):
        thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, 2)  # window is a list

    with pytest.raises(TypeError):
        thor.layers.Pooling(n, x, "max", [2, 2])  # type must be enum

    with pytest.raises(TypeError):
        thor.layers.Pooling("not a network", x, thor.layers.Pooling.Type.max, [2, 2])

    with pytest.raises(TypeError):
        thor.layers.Pooling(n, "not a tensor", thor.layers.Pooling.Type.max, [2, 2])

    # The two-axis names are not the layer's: the window, stride and padding are lists at every rank.
    with pytest.raises(TypeError):
        thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, window_height=2, window_width=2)
    with pytest.raises(TypeError):
        thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, [2, 2], vertical_stride=2)
    with pytest.raises(TypeError):
        thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, 2, 2, 2, 2)
    p = thor.layers.Pooling(n, x, thor.layers.Pooling.Type.max, [2, 2])
    for name in ("get_window_height", "get_window_width", "get_vertical_stride", "get_horizontal_stride",
                 "get_vertical_padding", "get_horizontal_padding"):
        assert not hasattr(p, name), name
