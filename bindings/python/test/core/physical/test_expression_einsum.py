"""Expression.einsum: an einsum stage inside an expression (plans/Thor_Expression_Einsum_Staged_Design_2026-12-20.md).

The stage runs the plan the Einsum layer runs, so the forward and the gradients are checked against numpy here, and
bitwise against the layer's own objects in the C++ ExpressionEinsumTest.
"""

import json

import numpy as np
import pytest
import thor
from thor.physical import DeviceType, Expression as ex, Outputs, PhysicalTensor, Placement, Stream, numpy_dtypes

DTYPES = [thor.DataType.fp32, thor.DataType.fp16, thor.DataType.bf16]

# equation, operand shapes, and each operand's gradient: an einsum of dy then the other operands in order, or a
# function of (dy, others, shape) where numpy's einsum cannot say it (a label only the operand has).
CASES = [
    ("ij,jk->ik", [[9, 6], [6, 5]], ["ik,jk->ij", "ik,ij->jk"]),
    ("bhqd,bhkd->bhqk", [[2, 3, 5, 4], [2, 3, 7, 4]], ["bhqk,bhkd->bhqd", "bhqk,bhqd->bhkd"]),
    ("bi,ij,bj->b", [[4, 3], [3, 5], [4, 5]], ["b,ij,bj->bi", "b,bi,bj->ij", "b,bi,ij->bj"]),
    ("ijk->kj", [[3, 4, 5]], [lambda dy, others, shape: np.broadcast_to(dy.T[np.newaxis, :, :], shape)]),
]


def _storage(dtype: thor.DataType) -> np.dtype:
    return numpy_dtypes.from_thor(dtype)


def _host_to_gpu(arr: np.ndarray, dtype: thor.DataType, stream: Stream) -> PhysicalTensor:
    desc = PhysicalTensor.Descriptor(dtype, list(arr.shape))
    host = PhysicalTensor(Placement(DeviceType.cpu, 0), desc)
    host.numpy()[...] = arr
    device = PhysicalTensor(Placement(DeviceType.gpu, 0), desc)
    device.copy_from_async(host, stream)
    return device


def _to_host(tensor: PhysicalTensor, stream: Stream) -> np.ndarray:
    desc = PhysicalTensor.Descriptor(tensor.dtype, list(tensor.dimensions))
    host = PhysicalTensor(Placement(DeviceType.cpu, 0), desc)
    host.copy_from_async(tensor, stream)
    stream.synchronize()
    return host.numpy().astype(np.float32)


def _values(shape: list[int], seed: int, dtype: thor.DataType) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.integers(-8, 9, size=shape).astype(np.float32) / 8.0).astype(_storage(dtype))


def _tolerance(dtype: thor.DataType) -> dict:
    if dtype == thor.DataType.fp32:
        return {"rtol": 1e-5, "atol": 1e-5}
    if dtype == thor.DataType.fp16:
        return {"rtol": 1e-2, "atol": 2e-2}
    return {"rtol": 2e-2, "atol": 8e-2}


def _gradient_reference(gradient, dy: np.ndarray, others: list[np.ndarray], shape: list[int]) -> np.ndarray:
    if callable(gradient):
        return gradient(dy, others, shape)
    return np.broadcast_to(np.einsum(gradient, dy, *others), shape)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("equation,shapes,gradient_equations", CASES)
def test_einsum_forward_and_gradients_match_numpy(dtype, equation, shapes, gradient_equations):
    names = [f"x{i}" for i in range(len(shapes))]
    operands = [_values(shape, 3 + i, dtype) for i, shape in enumerate(shapes)]
    operands32 = [operand.astype(np.float32) for operand in operands]
    expected = np.einsum(equation, *operands32)
    dy = _values(list(expected.shape), 99, dtype)

    forward = ex.compile(ex.einsum(equation, *[ex.input(name) for name in names]), device_num=0)
    backward = forward.compile_backward(names, error_input_name="dy")
    assert backward.output_names() == [f"{name}_grad" for name in names]

    stream = Stream(gpu_num=0)
    inputs = {name: _host_to_gpu(operand, dtype, stream) for name, operand in zip(names, operands)}
    assert forward._debug_stage_kinds(inputs) == ["Einsum"]

    stamped = forward.stamp(inputs, stream)
    stamped.run()
    got = _to_host(stamped.output(), stream)
    np.testing.assert_allclose(got, expected.astype(_storage(dtype)).astype(np.float32), **_tolerance(dtype))

    backward_inputs = dict(inputs)
    backward_inputs["dy"] = _host_to_gpu(dy, dtype, stream)
    assert backward._debug_stage_kinds(backward_inputs).count("EinsumBackward") == len(names)
    backward_plan = backward.stamp(backward_inputs, stream)
    backward_plan.run()
    dy32 = dy.astype(np.float32)
    for i, name in enumerate(names):
        others = [operands32[j] for j in range(len(operands32)) if j != i]
        expected_grad = _gradient_reference(gradient_equations[i], dy32, others, shapes[i])
        got_grad = _to_host(backward_plan.output(f"{name}_grad"), stream)
        np.testing.assert_allclose(got_grad, expected_grad.astype(_storage(dtype)).astype(np.float32), **_tolerance(dtype))


@pytest.mark.cuda
def test_einsum_promotes_mixed_operands_and_takes_an_output_dtype():
    a = _values([5, 4], 1, thor.DataType.fp16)
    b = _values([4, 6], 2, thor.DataType.fp32)
    expected = a.astype(np.float32) @ b
    stream = Stream(gpu_num=0)
    inputs = {"a": _host_to_gpu(a, thor.DataType.fp16, stream), "b": _host_to_gpu(b, thor.DataType.fp32, stream)}

    promoted = ex.compile(ex.einsum("ik,kj->ij", ex.input("a"), ex.input("b")), device_num=0).stamp(inputs, stream)
    promoted.run()
    assert promoted.output().dtype == thor.DataType.fp32
    np.testing.assert_allclose(_to_host(promoted.output(), stream), expected, rtol=1e-6, atol=1e-6)

    narrowed = ex.compile(
        ex.einsum("ik,kj->ij", ex.input("a"), ex.input("b"), output_dtype=thor.DataType.bf16), device_num=0).stamp(inputs, stream)
    narrowed.run()
    assert narrowed.output().dtype == thor.DataType.bf16
    np.testing.assert_allclose(_to_host(narrowed.output(), stream), expected.astype(_storage(thor.DataType.bf16)).astype(np.float32))


@pytest.mark.cuda
def test_einsum_round_trips_through_expression_json():
    outputs = ex.outputs({"y": ex.einsum("bi,ij->bj", ex.input("x"), ex.input("w")) * 2.0})
    payload = outputs.to_json()
    nodes = json.loads(payload)["nodes"]
    einsum_nodes = [node for node in nodes if node.get("einsum_equation")]
    assert len(einsum_nodes) == 1
    assert einsum_nodes[0]["einsum_equation"] == "bi,ij->bj"
    assert len(einsum_nodes[0]["operand_list_nodes"]) == 2

    x = _values([3, 4], 5, thor.DataType.fp32)
    w = _values([4, 2], 6, thor.DataType.fp32)
    stream = Stream(gpu_num=0)
    inputs = {"x": _host_to_gpu(x, thor.DataType.fp32, stream), "w": _host_to_gpu(w, thor.DataType.fp32, stream)}
    results = []
    for restored in [outputs, Outputs.from_json(payload)]:
        stamped = ex.compile(restored, device_num=0).stamp(inputs, stream)
        stamped.run()
        results.append(_to_host(stamped.output("y"), stream))
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_allclose(results[0], (x @ w) * 2.0, rtol=1e-6, atol=1e-6)


def test_einsum_refusals():
    a = ex.input("a")
    b = ex.input("b")
    with pytest.raises(ValueError):
        ex.einsum("ij,jk->ik", a)
    with pytest.raises(ValueError):
        ex.einsum("ij,jk-", a, b)
    with pytest.raises(ValueError):
        ex.einsum("ij,jk->iq", a, b)
    with pytest.raises(ValueError):
        ex.einsum("ij,jk->ik", a, b, compute_dtype=thor.DataType.fp16)
    with pytest.raises(TypeError):
        ex.einsum("ij,jk->ik", a, 2.0)
    # compute_dtype and output_dtype are keyword-only: a third positional operand is an operand.
    with pytest.raises(TypeError):
        ex.einsum("ij,jk->ik", a, b, thor.DataType.fp32)
