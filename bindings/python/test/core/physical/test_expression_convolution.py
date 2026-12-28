import numpy as np
import pytest
import thor
from thor.physical import DeviceType, Expression as ex, PhysicalTensor, Placement, Stream, numpy_dtypes

FP16_RTOL = 5e-2
FP16_ATOL = 5e-2
FP16_BWD_RTOL = 2e-1
FP16_BWD_ATOL = 1.5e-1

FORWARD_CASES = [
    {
        "name": "multibatch_multichannel_stride2",
        "x_shape": (2, 3, 5, 4),
        "w_shape": (4, 3, 3, 2),
        "stride_h": 2,
        "stride_w": 1,
        "pad_h": 1,
        "pad_w": 0,
        "x_scale": 50.0,
        "w_scale": 40.0,
    },
    {
        "name": "same_padding_square_kernel",
        "x_shape": (1, 2, 4, 4),
        "w_shape": (3, 2, 3, 3),
        "stride_h": 1,
        "stride_w": 1,
        "pad_h": 1,
        "pad_w": 1,
        "x_scale": 20.0,
        "w_scale": 30.0,
    },
    {
        "name": "rectangular_kernel_and_padding",
        "x_shape": (1, 1, 6, 5),
        "w_shape": (2, 1, 2, 3),
        "stride_h": 2,
        "stride_w": 2,
        "pad_h": 1,
        "pad_w": 1,
        "x_scale": 25.0,
        "w_scale": 18.0,
    },
]

BACKWARD_CASES = [
    {
        "name": "single_channel_basic",
        "x": np.array([[[[0.2, -0.1, 0.4], [0.0, 0.3, -0.2], [0.1, -0.4, 0.5]]]], dtype=np.float32),
        "w": np.array([[[[0.25, -0.5], [0.75, 0.1]]]], dtype=np.float32),
        "grad": np.array([[[[1.0, -0.5], [0.25, 0.75]]]], dtype=np.float32),
        "stride_h": 1,
        "stride_w": 1,
        "pad_h": 0,
        "pad_w": 0,
        "eps": 1e-2,
    },
    {
        "name":
            "multichannel_stride_padding",
        "x":
            np.array(
                [
                    [
                        [
                            [0.10, -0.20, 0.05, 0.30],
                            [-0.15, 0.25, -0.05, 0.10],
                            [0.20, 0.00, -0.10, 0.15],
                            [0.05, -0.30, 0.35, -0.25],
                        ],
                        [
                            [0.00, 0.10, -0.20, 0.15],
                            [0.25, -0.05, 0.30, -0.10],
                            [-0.15, 0.20, 0.05, -0.30],
                            [0.10, -0.25, 0.15, 0.05],
                        ]
                    ]
                ],
                dtype=np.float32,
            ),
        "w":
            np.array(
                [
                    [[
                        [0.20, -0.10],
                        [0.05, 0.30],
                        [-0.15, 0.10],
                    ], [
                        [0.00, 0.25],
                        [-0.20, 0.15],
                        [0.10, -0.05],
                    ]], [[
                        [-0.10, 0.05],
                        [0.20, -0.25],
                        [0.15, 0.00],
                    ], [
                        [0.30, -0.15],
                        [0.05, 0.10],
                        [-0.20, 0.25],
                    ]]
                ],
                dtype=np.float32,
            ),
        "grad":
            np.array(
                [[[
                    [0.50, -0.25, 0.75],
                    [0.10, 0.20, -0.40],
                ], [
                    [-0.30, 0.15, 0.25],
                    [0.60, -0.10, 0.05],
                ]]],
                dtype=np.float32,
            ),
        "stride_h":
            2,
        "stride_w":
            1,
        "pad_h":
            1,
        "pad_w":
            0,
        "eps":
            1e-2,
    },
]

FAN_CASES = [
    {
        "w_shape": (5, 3, 3, 2),
        "expected_fan_in": 18,
        "expected_fan_out": 30
    },
    {
        "w_shape": (7, 4, 1, 5),
        "expected_fan_in": 20,
        "expected_fan_out": 35
    },
]


def _cpu_tensor(shape: list[int], dtype: thor.DataType) -> thor.physical.PhysicalTensor:
    placement = Placement(DeviceType.cpu, 0)
    descriptor = PhysicalTensor.Descriptor(dtype, shape)
    return PhysicalTensor(placement, descriptor)


def _numpy_storage_dtype(dtype: thor.DataType) -> np.dtype:
    return numpy_dtypes.from_thor(dtype)


def _host_to_gpu(arr: np.ndarray, dtype: thor.DataType, stream: Stream, gpu_num: int = 0) -> PhysicalTensor:
    cpu = Placement(DeviceType.cpu, 0)
    gpu = Placement(DeviceType.gpu, gpu_num)
    desc = PhysicalTensor.Descriptor(dtype, list(arr.shape))
    host = PhysicalTensor(cpu, desc)
    host.numpy()[...] = arr
    device = PhysicalTensor(gpu, desc)
    device.copy_from_async(host, stream)
    return device


def _copy_to_host_fp32(device_tensor: PhysicalTensor, stream: Stream) -> np.ndarray:
    host = _cpu_tensor(list(device_tensor.dimensions), thor.DataType.fp32)
    host.copy_from_async(device_tensor, stream)
    stream.synchronize()
    return host.numpy().copy().astype(np.float32)


def _conv2d_output_shape(
        x_shape: tuple[int, int, int, int],
        w_shape: tuple[int, int, int, int],
        stride_h: int,
        stride_w: int,
        pad_h: int,
        pad_w: int,
        dilation_h: int = 1,
        dilation_w: int = 1) -> tuple[int, int, int, int]:
    n, _, h, width = x_shape
    k, _, r, s = w_shape
    effective_r = dilation_h * (r - 1) + 1
    effective_s = dilation_w * (s - 1) + 1
    out_h = (h + 2 * pad_h - effective_r) // stride_h + 1
    out_w = (width + 2 * pad_w - effective_s) // stride_w + 1
    return n, k, out_h, out_w


def _conv2d_nchw_ref(
        x: np.ndarray,
        w: np.ndarray,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_h: int = 0,
        pad_w: int = 0,
        dilation_h: int = 1,
        dilation_w: int = 1,
        padding=None) -> np.ndarray:
    """Reference matching Thor conv2d semantics: cross-correlation with natural KCRS filter order."""
    x32 = x.astype(np.float32)
    w32 = w.astype(np.float32)

    n, c, h, width = x32.shape
    k, c2, r, s = w32.shape
    assert c == c2

    top, bottom, left, right = padding if padding is not None else (pad_h, pad_h, pad_w, pad_w)
    effective_r = dilation_h * (r - 1) + 1
    effective_s = dilation_w * (s - 1) + 1
    out_h = (h + top + bottom - effective_r) // stride_h + 1
    out_w = (width + left + right - effective_s) // stride_w + 1

    xpad = np.pad(x32, ((0, 0), (0, 0), (top, bottom), (left, right)))

    out = np.zeros((n, k, out_h, out_w), dtype=np.float32)
    for ni in range(n):
        for ko in range(k):
            for oh in range(out_h):
                ih = oh * stride_h
                for ow in range(out_w):
                    iw = ow * stride_w
                    window = xpad[
                        ni,
                        :,
                        ih:ih + dilation_h * (r - 1) + 1:dilation_h,
                        iw:iw + dilation_w * (s - 1) + 1:dilation_w,
                    ]
                    out[ni, ko, oh, ow] = np.sum(window * w32[ko])
    return out


def _conv2d_grads_ref(
        x: np.ndarray,
        w: np.ndarray,
        grad: np.ndarray,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_h: int = 0,
        pad_w: int = 0,
        dilation_h: int = 1,
        dilation_w: int = 1,
        padding=None) -> tuple[np.ndarray, np.ndarray]:
    x32 = x.astype(np.float32)
    w32 = w.astype(np.float32)
    grad32 = grad.astype(np.float32)

    n, c, h, width = x32.shape
    k, c2, r, s = w32.shape
    assert c == c2

    top, bottom, left, right = padding if padding is not None else (pad_h, pad_h, pad_w, pad_w)
    xpad = np.pad(x32, ((0, 0), (0, 0), (top, bottom), (left, right)))
    xpad_grad = np.zeros_like(xpad, dtype=np.float32)
    w_grad = np.zeros_like(w32, dtype=np.float32)

    _, _, out_h, out_w = grad32.shape
    for ni in range(n):
        for ko in range(k):
            for oh in range(out_h):
                ih = oh * stride_h
                for ow in range(out_w):
                    iw = ow * stride_w
                    g = grad32[ni, ko, oh, ow]
                    h_stop = ih + dilation_h * (r - 1) + 1
                    w_stop = iw + dilation_w * (s - 1) + 1
                    x_window = xpad[ni, :, ih:h_stop:dilation_h, iw:w_stop:dilation_w]
                    xpad_grad[ni, :, ih:h_stop:dilation_h, iw:w_stop:dilation_w] += g * w32[ko]
                    w_grad[ko] += g * x_window

    h_slice = slice(top, top + h)
    w_slice = slice(left, left + width)
    x_grad = xpad_grad[:, :, h_slice, w_slice]
    return x_grad, w_grad


def _conv3d_output_shape(
        x_shape: tuple[int, int, int, int, int], w_shape: tuple[int, int, int, int, int], stride_d: int, stride_h: int,
        stride_w: int, pad_d: int, pad_h: int, pad_w: int) -> tuple[int, int, int, int, int]:
    n, _, d, h, width = x_shape
    k, _, t, r, s = w_shape
    out_d = (d + 2 * pad_d - t) // stride_d + 1
    out_h = (h + 2 * pad_h - r) // stride_h + 1
    out_w = (width + 2 * pad_w - s) // stride_w + 1
    return n, k, out_d, out_h, out_w


def _conv3d_ncdhw_ref(
        x: np.ndarray,
        w: np.ndarray,
        stride_d: int = 1,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_d: int = 0,
        pad_h: int = 0,
        pad_w: int = 0,
        groups: int = 1) -> np.ndarray:
    """Reference matching Thor conv3d semantics: cross-correlation with natural KCTRS filter order."""
    x32 = x.astype(np.float32)
    w32 = w.astype(np.float32)

    n, c, depth, h, width = x32.shape
    k, c_per_group, t, r, s = w32.shape
    assert groups > 0
    assert c % groups == 0
    assert k % groups == 0
    assert c_per_group == c // groups

    out_d = (depth + 2 * pad_d - t) // stride_d + 1
    out_h = (h + 2 * pad_h - r) // stride_h + 1
    out_w = (width + 2 * pad_w - s) // stride_w + 1

    xpad = np.pad(x32, ((0, 0), (0, 0), (pad_d, pad_d), (pad_h, pad_h), (pad_w, pad_w)))

    out = np.zeros((n, k, out_d, out_h, out_w), dtype=np.float32)
    for ni in range(n):
        for ko in range(k):
            group = ko // (k // groups)
            c_begin = group * c_per_group
            c_end = c_begin + c_per_group
            for od in range(out_d):
                id_ = od * stride_d
                for oh in range(out_h):
                    ih = oh * stride_h
                    for ow in range(out_w):
                        iw = ow * stride_w
                        window = xpad[ni, c_begin:c_end, id_:id_ + t, ih:ih + r, iw:iw + s]
                        out[ni, ko, od, oh, ow] = np.sum(window * w32[ko])
    return out


def _conv3d_grads_ref(
        x: np.ndarray,
        w: np.ndarray,
        grad: np.ndarray,
        stride_d: int = 1,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_d: int = 0,
        pad_h: int = 0,
        pad_w: int = 0,
        groups: int = 1) -> tuple[np.ndarray, np.ndarray]:
    x32 = x.astype(np.float32)
    w32 = w.astype(np.float32)
    grad32 = grad.astype(np.float32)

    n, c, depth, h, width = x32.shape
    k, c_per_group, t, r, s = w32.shape
    assert groups > 0
    assert c % groups == 0
    assert k % groups == 0
    assert c_per_group == c // groups

    xpad = np.pad(x32, ((0, 0), (0, 0), (pad_d, pad_d), (pad_h, pad_h), (pad_w, pad_w)))
    xpad_grad = np.zeros_like(xpad, dtype=np.float32)
    w_grad = np.zeros_like(w32, dtype=np.float32)

    _, _, out_d, out_h, out_w = grad32.shape
    for ni in range(n):
        for ko in range(k):
            group = ko // (k // groups)
            c_begin = group * c_per_group
            c_end = c_begin + c_per_group
            for od in range(out_d):
                id_ = od * stride_d
                for oh in range(out_h):
                    ih = oh * stride_h
                    for ow in range(out_w):
                        iw = ow * stride_w
                        g = grad32[ni, ko, od, oh, ow]
                        x_window = xpad[ni, c_begin:c_end, id_:id_ + t, ih:ih + r, iw:iw + s]
                        xpad_grad[ni, c_begin:c_end, id_:id_ + t, ih:ih + r, iw:iw + s] += g * w32[ko]
                        w_grad[ko] += g * x_window

    if pad_d == 0:
        d_slice = slice(None)
    else:
        d_slice = slice(pad_d, pad_d + depth)
    if pad_h == 0:
        h_slice = slice(None)
    else:
        h_slice = slice(pad_h, pad_h + h)
    if pad_w == 0:
        w_slice = slice(None)
    else:
        w_slice = slice(pad_w, pad_w + width)

    x_grad = xpad_grad[:, :, d_slice, h_slice, w_slice]
    return x_grad, w_grad


def _conv2d_loss_with_upstream_ref(
        x: np.ndarray,
        w: np.ndarray,
        grad: np.ndarray,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_h: int = 0,
        pad_w: int = 0,
        dilation_h: int = 1,
        dilation_w: int = 1,
        padding=None) -> float:
    return float(
        np.sum(
            _conv2d_nchw_ref(
                x,
                w,
                stride_h=stride_h,
                stride_w=stride_w,
                padding=padding if padding is not None else (pad_h, pad_h, pad_w, pad_w),
                dilation_h=dilation_h,
                dilation_w=dilation_w) * grad.astype(np.float32)))


def _finite_difference_conv2d_grads(
        x: np.ndarray,
        w: np.ndarray,
        grad: np.ndarray,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_h: int = 0,
        pad_w: int = 0,
        dilation_h: int = 1,
        dilation_w: int = 1,
        eps: float = 1e-2,
        padding=None) -> tuple[np.ndarray, np.ndarray]:
    x32 = x.astype(np.float32).copy()
    w32 = w.astype(np.float32).copy()
    grad32 = grad.astype(np.float32)

    x_grad = np.zeros_like(x32, dtype=np.float32)
    w_grad = np.zeros_like(w32, dtype=np.float32)

    for idx in np.ndindex(*x32.shape):
        xp = x32.copy()
        xm = x32.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp = _conv2d_loss_with_upstream_ref(
            xp,
            w32,
            grad32,
            stride_h=stride_h,
            stride_w=stride_w,
            padding=padding if padding is not None else (pad_h, pad_h, pad_w, pad_w),
            dilation_h=dilation_h,
            dilation_w=dilation_w)
        lm = _conv2d_loss_with_upstream_ref(
            xm,
            w32,
            grad32,
            stride_h=stride_h,
            stride_w=stride_w,
            padding=padding if padding is not None else (pad_h, pad_h, pad_w, pad_w),
            dilation_h=dilation_h,
            dilation_w=dilation_w)
        x_grad[idx] = (lp - lm) / (2.0 * eps)

    for idx in np.ndindex(*w32.shape):
        wp = w32.copy()
        wm = w32.copy()
        wp[idx] += eps
        wm[idx] -= eps
        lp = _conv2d_loss_with_upstream_ref(
            x32,
            wp,
            grad32,
            stride_h=stride_h,
            stride_w=stride_w,
            padding=padding if padding is not None else (pad_h, pad_h, pad_w, pad_w),
            dilation_h=dilation_h,
            dilation_w=dilation_w)
        lm = _conv2d_loss_with_upstream_ref(
            x32,
            wm,
            grad32,
            stride_h=stride_h,
            stride_w=stride_w,
            padding=padding if padding is not None else (pad_h, pad_h, pad_w, pad_w),
            dilation_h=dilation_h,
            dilation_w=dilation_w)
        w_grad[idx] = (lp - lm) / (2.0 * eps)

    return x_grad, w_grad


def _conv_pointwise_loss_with_upstream_ref(
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        grad: np.ndarray,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_h: int = 0,
        pad_w: int = 0) -> float:
    conv = _conv2d_nchw_ref(x, w, stride_h=stride_h, stride_w=stride_w, padding=(pad_h, pad_h, pad_w, pad_w))
    y = np.exp(conv + b.astype(np.float32))
    return float(np.sum(y * grad.astype(np.float32)))


def _finite_difference_conv_pointwise_grads(
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        grad: np.ndarray,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_h: int = 0,
        pad_w: int = 0,
        eps: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x32 = x.astype(np.float32).copy()
    w32 = w.astype(np.float32).copy()
    b32 = b.astype(np.float32).copy()
    grad32 = grad.astype(np.float32)

    x_grad = np.zeros_like(x32, dtype=np.float32)
    w_grad = np.zeros_like(w32, dtype=np.float32)
    b_grad = np.zeros_like(b32, dtype=np.float32)

    for idx in np.ndindex(*x32.shape):
        xp = x32.copy()
        xm = x32.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp = _conv_pointwise_loss_with_upstream_ref(xp, w32, b32, grad32, stride_h, stride_w, pad_h, pad_w)
        lm = _conv_pointwise_loss_with_upstream_ref(xm, w32, b32, grad32, stride_h, stride_w, pad_h, pad_w)
        x_grad[idx] = (lp - lm) / (2.0 * eps)

    for idx in np.ndindex(*w32.shape):
        wp = w32.copy()
        wm = w32.copy()
        wp[idx] += eps
        wm[idx] -= eps
        lp = _conv_pointwise_loss_with_upstream_ref(x32, wp, b32, grad32, stride_h, stride_w, pad_h, pad_w)
        lm = _conv_pointwise_loss_with_upstream_ref(x32, wm, b32, grad32, stride_h, stride_w, pad_h, pad_w)
        w_grad[idx] = (lp - lm) / (2.0 * eps)

    for idx in np.ndindex(*b32.shape):
        bp = b32.copy()
        bm = b32.copy()
        bp[idx] += eps
        bm[idx] -= eps
        lp = _conv_pointwise_loss_with_upstream_ref(x32, w32, bp, grad32, stride_h, stride_w, pad_h, pad_w)
        lm = _conv_pointwise_loss_with_upstream_ref(x32, w32, bm, grad32, stride_h, stride_w, pad_h, pad_w)
        b_grad[idx] = (lp - lm) / (2.0 * eps)

    return x_grad, w_grad, b_grad


def _fp16_exp_expected(pre_exp: np.ndarray) -> np.ndarray:
    pre_exp32 = pre_exp.astype(np.float32)
    fp16_log_max = np.log(np.finfo(np.float16).max).astype(np.float32)
    expected = np.full(pre_exp32.shape, np.inf, dtype=np.float32)
    finite_mask = pre_exp32 <= fp16_log_max
    expected[finite_mask] = np.exp(pre_exp32[finite_mask]).astype(np.float32)
    return expected


@pytest.mark.cuda
def test_conv2d_binding_exists_and_returns_expression():
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(x, w)
    assert isinstance(out, thor.physical.Expression)


@pytest.mark.cuda
def test_conv3d_binding_exists_and_returns_expression():
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv3d(x, w)
    assert isinstance(out, thor.physical.Expression)


@pytest.mark.parametrize(
    ("stride_d", "stride_h", "stride_w", "pad_d", "pad_h", "pad_w", "match"),
    [
        (0, 1, 1, 0, 0, 0, "stride must be positive"),
        (1, 0, 1, 0, 0, 0, "stride must be positive"),
        (1, 1, 0, 0, 0, 0, "stride must be positive"),
        (1, 1, 1, -1, 0, 0, "non-negative"),
        (1, 1, 1, 0, -1, 0, "non-negative"),
        (1, 1, 1, 0, 0, -1, "non-negative"),
    ],
)
def test_conv3d_invalid_stride_or_padding_rejected(
        stride_d: int, stride_h: int, stride_w: int, pad_d: int, pad_h: int, pad_w: int, match: str):
    x = ex.input("x")
    w = ex.input("w")
    with pytest.raises(RuntimeError, match=match):
        ex.conv3d(
            x,
            w,
            stride_d=stride_d,
            stride_h=stride_h,
            stride_w=stride_w,
            pad_d=pad_d,
            pad_h=pad_h,
            pad_w=pad_w,
        )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        pytest.param(thor.DataType.fp16, 7e-2, 7e-2, id="fp16"),
        pytest.param(thor.DataType.bf16, 1.5e-1, 1.5e-1, id="bf16"),
        pytest.param(thor.DataType.fp32, 5e-4, 5e-4, id="fp32"),
    ],
)
def test_conv3d_forward_numerical_cudnn_frontend_float_dtypes(dtype: thor.DataType, rtol: float, atol: float):
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv3d(x, w, stride_d=1, stride_h=1, stride_w=1, pad_d=1, pad_h=1, pad_w=1, output_dtype=dtype)
    eq = ex.compile(out, device_num=0)

    x_shape = (1, 2, 3, 4, 4)
    w_shape = (3, 2, 2, 3, 3)
    storage_dtype = _numpy_storage_dtype(dtype)
    x_np = np.linspace(-0.35, 0.40, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape).astype(storage_dtype)
    w_np = np.linspace(-0.20, 0.25, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape).astype(storage_dtype)
    expected = _conv3d_ncdhw_ref(x_np, w_np, stride_d=1, stride_h=1, stride_w=1, pad_d=1, pad_h=1, pad_w=1)
    expected = expected.astype(storage_dtype).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
    }

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    assert got.shape == _conv3d_output_shape(x_shape, w_shape, 1, 1, 1, 1, 1, 1)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        pytest.param(thor.DataType.fp16, 2.5e-1, 2.5e-1, id="fp16"),
        pytest.param(thor.DataType.fp32, 1e-3, 1e-3, id="fp32"),
    ],
)
def test_conv3d_backward_numerical_cudnn_frontend(dtype: thor.DataType, rtol: float, atol: float):
    upstream_name = "__grad_output"

    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv3d(x, w, stride_d=1, stride_h=1, stride_w=1, pad_d=1, pad_h=1, pad_w=1, output_dtype=dtype)

    fwd_eq = ex.compile(out, device_num=0)
    bwd_eq = fwd_eq.compile_backward(["x", "w"], error_input_name=upstream_name)
    assert bwd_eq.output_names() == ["x_grad", "w_grad"]

    x_shape = (1, 1, 3, 3, 3)
    w_shape = (2, 1, 2, 2, 2)
    y_shape = _conv3d_output_shape(x_shape, w_shape, 1, 1, 1, 1, 1, 1)
    storage_dtype = _numpy_storage_dtype(dtype)
    x_np = np.linspace(-0.25, 0.30, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape).astype(storage_dtype)
    w_np = np.linspace(-0.20, 0.35, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape).astype(storage_dtype)
    grad_np = np.linspace(-0.40, 0.45, num=np.prod(y_shape), dtype=np.float32).reshape(y_shape).astype(storage_dtype)

    expected_x, expected_w = _conv3d_grads_ref(
        x_np, w_np, grad_np, stride_d=1, stride_h=1, stride_w=1, pad_d=1, pad_h=1, pad_w=1)
    expected_x = expected_x.astype(storage_dtype).astype(np.float32)
    expected_w = expected_w.astype(storage_dtype).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        upstream_name: _host_to_gpu_channels_last(grad_np, dtype, stream),
    }

    stamped = bwd_eq.stamp(inputs_gpu, stream)
    stamped.run()

    got_x = _copy_to_host_fp32_channels_first(stamped.output("x_grad"), stream)
    got_w = _copy_to_host_fp32_channels_first(stamped.output("w_grad"), stream)

    np.testing.assert_allclose(got_x, expected_x, rtol=rtol, atol=atol)
    np.testing.assert_allclose(got_w, expected_w, rtol=rtol, atol=atol)


@pytest.mark.cuda
def test_conv3d_grouped_forward_and_backward_match_independent_reference():
    groups = 2
    upstream_name = "__grad_output"
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv3d(
        x, w, stride_d=1, stride_h=1, stride_w=1, pad_d=1, pad_h=1, pad_w=1, output_dtype=thor.DataType.fp32, groups=groups)

    fwd_eq = ex.compile(out, device_num=0)
    bwd_eq = fwd_eq.compile_backward(["x", "w"], error_input_name=upstream_name)

    x_shape = (1, 4, 3, 4, 4)
    w_shape = (6, 2, 2, 3, 3)
    y_shape = _conv3d_output_shape(x_shape, w_shape, 1, 1, 1, 1, 1, 1)
    x_np = np.linspace(-0.35, 0.40, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape)
    w_np = np.linspace(-0.25, 0.30, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape)
    grad_np = np.linspace(-0.40, 0.45, num=np.prod(y_shape), dtype=np.float32).reshape(y_shape)

    # Held to TF32: cuDNN may run an FP32 convolution on tensor cores, which keep ten bits of an operand's mantissa.
    expected_y = _conv3d_ncdhw_ref(x_np, w_np, pad_d=1, pad_h=1, pad_w=1, groups=groups)
    expected_x, expected_w = _conv3d_grads_ref(x_np, w_np, grad_np, pad_d=1, pad_h=1, pad_w=1, groups=groups)

    stream = Stream(gpu_num=0)
    fwd = fwd_eq.stamp({"x": _host_to_gpu_channels_last(x_np, thor.DataType.fp32, stream), "w": _host_to_gpu_channels_last(w_np, thor.DataType.fp32, stream)}, stream)
    fwd.run()
    np.testing.assert_allclose(_copy_to_host_fp32_channels_first(fwd.output(), stream), expected_y, rtol=1e-3, atol=1e-3)

    bwd = bwd_eq.stamp(
        {
            "x": _host_to_gpu_channels_last(x_np, thor.DataType.fp32, stream),
            "w": _host_to_gpu_channels_last(w_np, thor.DataType.fp32, stream),
            upstream_name: _host_to_gpu_channels_last(grad_np, thor.DataType.fp32, stream),
        },
        stream,
    )
    bwd.run()
    np.testing.assert_allclose(_copy_to_host_fp32_channels_first(bwd.output("x_grad"), stream), expected_x, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(_copy_to_host_fp32_channels_first(bwd.output("w_grad"), stream), expected_w, rtol=1e-3, atol=1e-3)


def test_conv3d_rejects_zero_groups():
    x = ex.input("x")
    w = ex.input("w")
    with pytest.raises(RuntimeError, match="groups must be positive"):
        ex.conv3d(x, w, groups=0)


def _host_to_gpu_channels_last(arr: np.ndarray, dtype: thor.DataType, stream: Stream, gpu_num: int = 0) -> PhysicalTensor:
    """Thor's conv2d/conv3d are channels-last ([N, spatial..., C] data, [K, taps..., C/groups] filters); the
    convolution tests keep their arrays and references channels-first, so rank-4 and rank-5 arrays (a [1, K, 1, 1]
    bias included) move their channel axis last on the way in."""
    if arr.ndim >= 4:
        arr = np.ascontiguousarray(np.moveaxis(arr, 1, -1))
    return _host_to_gpu(arr, dtype, stream, gpu_num)


def _copy_to_host_fp32_channels_first(device_tensor: PhysicalTensor, stream: Stream) -> np.ndarray:
    """The inverse of _host_to_gpu_channels_last for a result: the channel axis moves back to position 1."""
    host = _copy_to_host_fp32(device_tensor, stream)
    return np.ascontiguousarray(np.moveaxis(host, -1, 1)) if host.ndim >= 4 else host


@pytest.mark.cuda
def test_conv2d_is_channels_last():
    """x [N, H, W, C] and w [K, R, S, C] give [N, H_out, W_out, K]; every extent differs so a misread axis fails."""
    dtype = thor.DataType.fp32
    eq = ex.compile(ex.conv2d(ex.input("x"), ex.input("w"), output_dtype=dtype), device_num=0)
    x_nchw = np.linspace(-0.3, 0.4, num=2 * 3 * 5 * 4, dtype=np.float32).reshape(2, 3, 5, 4)
    w_kcrs = np.linspace(-0.2, 0.25, num=6 * 3 * 3 * 2, dtype=np.float32).reshape(6, 3, 3, 2)
    stream = Stream(gpu_num=0)
    stamped = eq.stamp({
        "x": _host_to_gpu(np.ascontiguousarray(x_nchw.transpose(0, 2, 3, 1)), dtype, stream),
        "w": _host_to_gpu(np.ascontiguousarray(w_kcrs.transpose(0, 2, 3, 1)), dtype, stream),
    }, stream)
    stamped.run()
    got = _copy_to_host_fp32(stamped.output(), stream)
    assert got.shape == (2, 3, 3, 6)
    np.testing.assert_allclose(got, _conv2d_nchw_ref(x_nchw, w_kcrs).transpose(0, 2, 3, 1), rtol=5e-4, atol=5e-4)


@pytest.mark.parametrize(
    ("stride_h", "stride_w", "padding", "error_type", "match"),
    [
        (0, 1, (0, 0, 0, 0), RuntimeError, "stride must be positive"),
        (1, 0, (0, 0, 0, 0), RuntimeError, "stride must be positive"),
        (1, 1, (-1, 0, 0, 0), ValueError, "non-negative"),
        (1, 1, (0, -1, 0, 0), ValueError, "non-negative"),
        (1, 1, (0, 0, -1, 0), ValueError, "non-negative"),
        (1, 1, (0, 0, 0, -1), ValueError, "non-negative"),
    ],
)
def test_conv2d_invalid_stride_or_padding_rejected(
        stride_h: int, stride_w: int, padding: tuple[int, int, int, int], error_type: type[Exception], match: str):
    x = ex.input("x")
    w = ex.input("w")
    with pytest.raises(error_type, match=match):
        ex.conv2d(x, w, stride_h=stride_h, stride_w=stride_w, padding=padding)


def test_conv2d_legacy_pad_h_pad_w_keywords_are_not_supported():
    x = ex.input("x")
    w = ex.input("w")
    with pytest.raises(TypeError):
        ex.conv2d(x, w, pad_h=1)
    with pytest.raises(TypeError):
        ex.conv2d(x, w, pad_w=1)


@pytest.mark.cuda
def test_conv2d_asymmetric_padding_python_surface_matches_reference():
    dtype = thor.DataType.fp32
    x = ex.input("x")
    w = ex.input("w")
    padding = (1, 2, 3, 0)
    out = ex.conv2d(x, w, padding=padding, output_dtype=dtype)
    eq = ex.compile(out, device_num=0)

    x_shape = (1, 1, 4, 5)
    w_shape = (2, 1, 2, 3)
    x_np = np.linspace(-0.3, 0.4, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape)
    w_np = np.linspace(-0.2, 0.25, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape)
    expected = _conv2d_nchw_ref(x_np, w_np, padding=padding)

    stream = Stream(gpu_num=0)
    stamped = eq.stamp({
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream)
    }, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    np.testing.assert_allclose(got, expected, rtol=5e-4, atol=5e-4)


@pytest.mark.parametrize(("dilation_h", "dilation_w"), [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_conv2d_invalid_dilation_rejected(dilation_h: int, dilation_w: int):
    x = ex.input("x")
    w = ex.input("w")
    with pytest.raises(RuntimeError, match="dilation must be positive"):
        ex.conv2d(x, w, dilation_h=dilation_h, dilation_w=dilation_w)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dilation_h", "dilation_w", "stride_h", "stride_w", "pad_h", "pad_w"),
    [
        pytest.param(2, 2, 1, 1, 2, 2, id="dilation_2x2"),
        pytest.param(2, 3, 1, 1, 2, 3, id="mixed_dilation_2x3"),
        pytest.param(2, 2, 2, 1, 1, 2, id="stride_and_dilation"),
    ],
)
def test_conv2d_dilation_forward_numerical_fp32(
        dilation_h: int, dilation_w: int, stride_h: int, stride_w: int, pad_h: int, pad_w: int):
    dtype = thor.DataType.fp32
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(
        x,
        w,
        stride_h=stride_h,
        stride_w=stride_w,
        padding=(pad_h, pad_h, pad_w, pad_w),
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        output_dtype=dtype)
    eq = ex.compile(out, device_num=0)

    x_shape = (1, 2, 8, 9)
    w_shape = (3, 2, 3, 2)
    x_np = np.linspace(-0.35, 0.40, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape)
    w_np = np.linspace(-0.20, 0.25, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape)
    expected = _conv2d_nchw_ref(
        x_np,
        w_np,
        stride_h=stride_h,
        stride_w=stride_w,
        padding=(pad_h, pad_h, pad_w, pad_w),
        dilation_h=dilation_h,
        dilation_w=dilation_w)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
    }
    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    assert got.shape == _conv2d_output_shape(x_shape, w_shape, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w)
    np.testing.assert_allclose(got, expected, rtol=5e-4, atol=5e-4)


@pytest.mark.cuda
def test_conv2d_dilation_backward_data_and_filter_numerical_fp32():
    dtype = thor.DataType.fp32
    upstream_name = "__grad_output"
    dilation_h, dilation_w = 2, 3
    stride_h, stride_w = 1, 1
    pad_h, pad_w = 2, 3

    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(
        x,
        w,
        stride_h=stride_h,
        stride_w=stride_w,
        padding=(pad_h, pad_h, pad_w, pad_w),
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        output_dtype=dtype)
    fwd_eq = ex.compile(out, device_num=0)
    bwd_eq = fwd_eq.compile_backward(["x", "w"], error_input_name=upstream_name)

    x_shape = (1, 1, 6, 7)
    w_shape = (2, 1, 2, 2)
    y_shape = _conv2d_output_shape(x_shape, w_shape, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w)
    x_np = np.linspace(-0.25, 0.30, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape)
    w_np = np.linspace(-0.20, 0.35, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape)
    grad_np = np.linspace(-0.40, 0.45, num=np.prod(y_shape), dtype=np.float32).reshape(y_shape)

    expected_x, expected_w = _conv2d_grads_ref(
        x_np,
        w_np,
        grad_np,
        stride_h=stride_h,
        stride_w=stride_w,
        padding=(pad_h, pad_h, pad_w, pad_w),
        dilation_h=dilation_h,
        dilation_w=dilation_w)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        upstream_name: _host_to_gpu_channels_last(grad_np, dtype, stream),
    }
    stamped = bwd_eq.stamp(inputs_gpu, stream)
    stamped.run()

    got_x = _copy_to_host_fp32_channels_first(stamped.output("x_grad"), stream)
    got_w = _copy_to_host_fp32_channels_first(stamped.output("w_grad"), stream)
    np.testing.assert_allclose(got_x, expected_x, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(got_w, expected_w, rtol=1e-3, atol=1e-3)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        pytest.param(thor.DataType.fp16, 7e-2, 7e-2, id="fp16"),
        pytest.param(thor.DataType.bf16, 1.5e-1, 1.5e-1, id="bf16"),
        pytest.param(thor.DataType.fp32, 5e-4, 5e-4, id="fp32"),
    ],
)
def test_conv2d_dilation_forward_numerical_float_dtypes(dtype: thor.DataType, rtol: float, atol: float):
    dilation_h, dilation_w = 2, 3
    pad_h, pad_w = 2, 3
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(
        x,
        w,
        stride_h=1,
        stride_w=1,
        padding=(pad_h, pad_h, pad_w, pad_w),
        dilation_h=dilation_h,
        dilation_w=dilation_w,
        output_dtype=dtype)
    eq = ex.compile(out, device_num=0)

    x_shape = (1, 2, 6, 7)
    w_shape = (3, 2, 2, 2)
    storage_dtype = _numpy_storage_dtype(dtype)
    x_np = np.linspace(-0.35, 0.40, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape).astype(storage_dtype)
    w_np = np.linspace(-0.20, 0.25, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape).astype(storage_dtype)
    expected = _conv2d_nchw_ref(
        x_np, w_np, padding=(pad_h, pad_h, pad_w, pad_w), dilation_h=dilation_h, dilation_w=dilation_w)
    expected = expected.astype(storage_dtype).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
    }
    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    assert got.shape == _conv2d_output_shape(x_shape, w_shape, 1, 1, pad_h, pad_w, dilation_h, dilation_w)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


@pytest.mark.cuda
def test_conv2d_dilation_with_pointwise_epilogue_numerical_fp16():
    dtype = thor.DataType.fp16
    x = ex.input("x")
    w = ex.input("w")
    b = ex.input("b")
    conv = ex.conv2d(x, w, padding=(2, 2, 2, 2), dilation_h=2, dilation_w=2, output_dtype=dtype)
    out = (conv + b) * 0.5
    eq = ex.compile(out, device_num=0)

    x_shape = (1, 2, 5, 5)
    w_shape = (3, 2, 3, 3)
    x_np = np.linspace(-0.25, 0.30, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape).astype(np.float16)
    w_np = np.linspace(-0.20, 0.20, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape).astype(np.float16)
    b_np = np.array([0.10, -0.05, 0.02], dtype=np.float32).reshape(1, 3, 1, 1).astype(np.float16)
    conv_ref = _conv2d_nchw_ref(x_np, w_np, padding=(2, 2, 2, 2), dilation_h=2, dilation_w=2)
    expected = ((conv_ref + b_np.astype(np.float32)) * 0.5).astype(np.float16).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        "b": _host_to_gpu_channels_last(b_np, dtype, stream),
    }
    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)
    np.testing.assert_allclose(got, expected, rtol=FP16_RTOL, atol=FP16_ATOL)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        pytest.param(thor.DataType.fp16, 7e-2, 7e-2, id="fp16"),
        pytest.param(thor.DataType.bf16, 1.5e-1, 1.5e-1, id="bf16"),
        pytest.param(thor.DataType.fp32, 5e-4, 5e-4, id="fp32"),
    ],
)
def test_conv2d_forward_numerical_cudnn_frontend_float_dtypes(dtype: thor.DataType, rtol: float, atol: float):
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(x, w, stride_h=1, stride_w=1, padding=(1, 1, 1, 1), output_dtype=dtype)
    eq = ex.compile(out, device_num=0)

    x_shape = (1, 4, 4, 4)
    w_shape = (3, 4, 3, 3)
    storage_dtype = _numpy_storage_dtype(dtype)
    x_np = np.linspace(-0.35, 0.40, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape).astype(storage_dtype)
    w_np = np.linspace(-0.20, 0.25, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape).astype(storage_dtype)
    expected = _conv2d_nchw_ref(x_np, w_np, stride_h=1, stride_w=1, padding=(1, 1, 1, 1))
    expected = expected.astype(storage_dtype).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
    }

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    assert got.shape == _conv2d_output_shape(x_shape, w_shape, 1, 1, 1, 1)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        pytest.param(thor.DataType.fp16, 2.5e-1, 2.5e-1, id="fp16"),
        pytest.param(thor.DataType.bf16, 3.5e-1, 3.5e-1, id="bf16"),
        pytest.param(thor.DataType.fp32, 1e-3, 1e-3, id="fp32"),
    ],
)
def test_conv2d_backward_numerical_cudnn_frontend_float_dtypes(dtype: thor.DataType, rtol: float, atol: float):
    upstream_name = "__grad_output"

    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(x, w, stride_h=1, stride_w=1, padding=(1, 1, 1, 1), output_dtype=dtype)

    fwd_eq = ex.compile(out, device_num=0)
    bwd_eq = fwd_eq.compile_backward(["x", "w"], error_input_name=upstream_name)
    assert bwd_eq.output_names() == ["x_grad", "w_grad"]

    x_shape = (1, 4, 4, 4)
    w_shape = (3, 4, 2, 2)
    y_shape = _conv2d_output_shape(x_shape, w_shape, 1, 1, 1, 1)
    storage_dtype = _numpy_storage_dtype(dtype)
    x_np = np.linspace(-0.25, 0.30, num=np.prod(x_shape), dtype=np.float32).reshape(x_shape).astype(storage_dtype)
    w_np = np.linspace(-0.20, 0.35, num=np.prod(w_shape), dtype=np.float32).reshape(w_shape).astype(storage_dtype)
    grad_np = np.linspace(-0.40, 0.45, num=np.prod(y_shape), dtype=np.float32).reshape(y_shape).astype(storage_dtype)

    expected_x, expected_w = _conv2d_grads_ref(x_np, w_np, grad_np, stride_h=1, stride_w=1, padding=(1, 1, 1, 1))
    expected_x = expected_x.astype(storage_dtype).astype(np.float32)
    expected_w = expected_w.astype(storage_dtype).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        upstream_name: _host_to_gpu_channels_last(grad_np, dtype, stream),
    }

    stamped = bwd_eq.stamp(inputs_gpu, stream)
    stamped.run()

    got_x = _copy_to_host_fp32_channels_first(stamped.output("x_grad"), stream)
    got_w = _copy_to_host_fp32_channels_first(stamped.output("w_grad"), stream)

    np.testing.assert_allclose(got_x, expected_x, rtol=rtol, atol=atol)
    np.testing.assert_allclose(got_w, expected_w, rtol=rtol, atol=atol)


@pytest.mark.cuda
@pytest.mark.parametrize("case", FORWARD_CASES, ids=[case["name"] for case in FORWARD_CASES])
def test_conv2d_forward_numerical_fp16(case: dict):
    dtype = thor.DataType.fp16
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(
        x,
        w,
        stride_h=case["stride_h"],
        stride_w=case["stride_w"],
        padding=(case["pad_h"], case["pad_h"], case["pad_w"], case["pad_w"]),
    )
    eq = ex.compile(out, device_num=0)

    x_np = (np.arange(np.prod(case["x_shape"]), dtype=np.float32).reshape(case["x_shape"]) / case["x_scale"]).astype(
        np.float16)
    w_np = (np.arange(np.prod(case["w_shape"]), dtype=np.float32).reshape(case["w_shape"]) / case["w_scale"]).astype(
        np.float16)
    expected = _conv2d_nchw_ref(
        x_np,
        w_np,
        stride_h=case["stride_h"],
        stride_w=case["stride_w"],
        padding=(case["pad_h"], case["pad_h"], case["pad_w"], case["pad_w"]),
    )

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
    }

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    assert got.shape == _conv2d_output_shape(
        case["x_shape"], case["w_shape"], case["stride_h"], case["stride_w"], case["pad_h"], case["pad_w"])
    np.testing.assert_allclose(got, expected.astype(np.float32), rtol=FP16_RTOL, atol=FP16_ATOL)


@pytest.mark.cuda
def test_conv2d_followed_by_finite_pointwise_broadcast_numerical_fp16():
    dtype = thor.DataType.fp16
    x = ex.input("x")
    w = ex.input("w")
    b = ex.input("b")

    out = (ex.conv2d(x, w, stride_h=1, stride_w=1, padding=(1, 1, 1, 1)) + b) * 0.5 - 0.125
    eq = ex.compile(out, device_num=0)

    x_np = np.linspace(-0.25, 0.30, num=1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4).astype(np.float16)
    w_np = np.linspace(-0.20, 0.20, num=3 * 2 * 3 * 3, dtype=np.float32).reshape(3, 2, 3, 3).astype(np.float16)
    b_np = np.array([0.10, -0.05, 0.02], dtype=np.float32).reshape(1, 3, 1, 1).astype(np.float16)

    conv_ref = _conv2d_nchw_ref(x_np, w_np, stride_h=1, stride_w=1, padding=(1, 1, 1, 1))
    expected = ((conv_ref + b_np.astype(np.float32)) * 0.5 - 0.125).astype(np.float16).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        "b": _host_to_gpu_channels_last(b_np, dtype, stream),
    }

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    np.testing.assert_allclose(got, expected, rtol=FP16_RTOL, atol=FP16_ATOL)


@pytest.mark.cuda
def test_conv2d_followed_by_exp_matches_fp16_overflow_semantics():
    dtype = thor.DataType.fp16
    x = ex.input("x")
    w = ex.input("w")
    b = ex.input("b")

    out = ex.exp(ex.conv2d(x, w, stride_h=1, stride_w=1, padding=(1, 1, 1, 1)) + b)
    eq = ex.compile(out, device_num=0)

    x_np = ((np.arange(1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4) - 8.0) / 20.0).astype(np.float16)
    w_np = ((np.arange(3 * 2 * 3 * 3, dtype=np.float32).reshape(3, 2, 3, 3) - 10.0) / 30.0).astype(np.float16)
    b_np = np.array([0.1, -0.2, 0.05], dtype=np.float32).reshape(1, 3, 1, 1).astype(np.float16)

    conv_ref = _conv2d_nchw_ref(x_np, w_np, stride_h=1, stride_w=1, padding=(1, 1, 1, 1))
    expected = _fp16_exp_expected(conv_ref + b_np.astype(np.float32))

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        "b": _host_to_gpu_channels_last(b_np, dtype, stream),
    }

    stamped = eq.stamp(inputs_gpu, stream)
    stamped.run()
    got = _copy_to_host_fp32_channels_first(stamped.output(), stream)

    np.testing.assert_allclose(got, expected, rtol=7e-2, atol=7e-2)


@pytest.mark.cuda
@pytest.mark.parametrize("case", FAN_CASES, ids=[f"wshape_{'x'.join(map(str, case['w_shape']))}" for case in FAN_CASES])
def test_conv2d_parameter_fan_override_filter(case: dict):
    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(x, w, stride_h=1, stride_w=1, padding=(1, 1, 1, 1))
    eq = ex.compile(out, device_num=0)

    stream = Stream(gpu_num=0)
    x_shape = (2, case["w_shape"][1], 8, 7)
    x_np = np.zeros(x_shape, dtype=np.float16)
    w_np = np.zeros(case["w_shape"], dtype=np.float16)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, thor.DataType.fp16, stream),
        "w": _host_to_gpu_channels_last(w_np, thor.DataType.fp16, stream),
    }

    fan = eq.get_parameter_fan_overrides(inputs_gpu, ["w"])
    assert fan["w"]["fan_in"] == case["expected_fan_in"]
    assert fan["w"]["fan_out"] == case["expected_fan_out"]


@pytest.mark.cuda
@pytest.mark.parametrize("case", BACKWARD_CASES, ids=[case["name"] for case in BACKWARD_CASES])
def test_conv2d_backward_numerical_fp16(case: dict):
    dtype = thor.DataType.fp16
    upstream_name = "__grad_output"

    x = ex.input("x")
    w = ex.input("w")
    out = ex.conv2d(
        x,
        w,
        stride_h=case["stride_h"],
        stride_w=case["stride_w"],
        padding=(case["pad_h"], case["pad_h"], case["pad_w"], case["pad_w"]),
    )

    fwd_eq = ex.compile(out, device_num=0)
    bwd_eq = fwd_eq.compile_backward(["x", "w"], error_input_name=upstream_name)
    assert bwd_eq.output_names() == ["x_grad", "w_grad"]

    x_np = case["x"].astype(np.float16)
    w_np = case["w"].astype(np.float16)
    grad_np = case["grad"].astype(np.float16)

    expected_x, expected_w = _finite_difference_conv2d_grads(
        x_np,
        w_np,
        grad_np,
        stride_h=case["stride_h"],
        stride_w=case["stride_w"],
        pad_h=case["pad_h"],
        pad_w=case["pad_w"],
        eps=case["eps"],
    )
    expected_x = expected_x.astype(np.float16).astype(np.float32)
    expected_w = expected_w.astype(np.float16).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        upstream_name: _host_to_gpu_channels_last(grad_np, dtype, stream),
    }

    stamped = bwd_eq.stamp(inputs_gpu, stream)
    stamped.run()

    got_x = _copy_to_host_fp32_channels_first(stamped.output("x_grad"), stream)
    got_w = _copy_to_host_fp32_channels_first(stamped.output("w_grad"), stream)

    np.testing.assert_allclose(got_x, expected_x, rtol=FP16_BWD_RTOL, atol=FP16_BWD_ATOL)
    np.testing.assert_allclose(got_w, expected_w, rtol=FP16_BWD_RTOL, atol=FP16_BWD_ATOL)


@pytest.mark.cuda
def test_conv2d_backward_through_pointwise_chain_numerical_fp16():
    dtype = thor.DataType.fp16
    upstream_name = "__grad_output"

    x = ex.input("x")
    w = ex.input("w")
    b = ex.input("b")
    out = ex.exp(ex.conv2d(x, w, stride_h=1, stride_w=1, padding=(0, 0, 0, 0)) + b)

    fwd_eq = ex.compile(out, device_num=0)
    bwd_eq = fwd_eq.compile_backward(["x", "w", "b"], error_input_name=upstream_name)
    assert bwd_eq.output_names() == ["x_grad", "w_grad", "b_grad"]

    x_np = np.array([[[[0.10, -0.05, 0.15], [0.00, 0.20, -0.10], [0.05, -0.15, 0.25]]]],
                    dtype=np.float32).astype(np.float16)
    w_np = np.array(
        [[[[0.10, -0.20], [0.30, 0.05]]], [[[0.05, 0.10], [-0.15, 0.20]]]],
        dtype=np.float32,
    ).astype(np.float16)
    b_np = np.array([0.02, -0.03], dtype=np.float32).reshape(1, 2, 1, 1).astype(np.float16)
    grad_np = np.array(
        [[[[0.20, -0.10], [0.05, 0.15]], [[-0.05, 0.10], [0.25, -0.20]]]],
        dtype=np.float32,
    ).astype(np.float16)

    expected_x, expected_w, expected_b = _finite_difference_conv_pointwise_grads(
        x_np, w_np, b_np, grad_np, stride_h=1, stride_w=1, pad_h=0, pad_w=0, eps=1e-2)
    expected_x = expected_x.astype(np.float16).astype(np.float32)
    expected_w = expected_w.astype(np.float16).astype(np.float32)
    expected_b = expected_b.astype(np.float16).astype(np.float32)

    stream = Stream(gpu_num=0)
    inputs_gpu = {
        "x": _host_to_gpu_channels_last(x_np, dtype, stream),
        "w": _host_to_gpu_channels_last(w_np, dtype, stream),
        "b": _host_to_gpu_channels_last(b_np, dtype, stream),
        upstream_name: _host_to_gpu_channels_last(grad_np, dtype, stream),
    }

    forward_stamped, stamped = bwd_eq.stamp_forward_backward_pair(inputs_gpu, stream)
    forward_stamped.run()
    stamped.run()

    got_x = _copy_to_host_fp32_channels_first(stamped.output("x_grad"), stream)
    got_w = _copy_to_host_fp32_channels_first(stamped.output("w_grad"), stream)
    got_b = _copy_to_host_fp32_channels_first(stamped.output("b_grad"), stream)

    np.testing.assert_allclose(got_x, expected_x, rtol=FP16_BWD_RTOL, atol=FP16_BWD_ATOL)
    np.testing.assert_allclose(got_w, expected_w, rtol=FP16_BWD_RTOL, atol=FP16_BWD_ATOL)
    np.testing.assert_allclose(got_b, expected_b, rtol=FP16_BWD_RTOL, atol=FP16_BWD_ATOL)
