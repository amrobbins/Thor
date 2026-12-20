"""thor.physical.RaggedExpression: packed values on a row partition, and ragged attention on it, alone and in a
ragged CustomLayer (whose build(context) gets its ragged inputs as RaggedExpressions)."""

import math

import numpy as np
import pytest

import thor
from thor.physical import DeviceType, Expression as ex, PhysicalTensor, Placement, RaggedExpression, Stream, numpy_dtypes

FP16 = thor.DataType.fp16
FP32 = thor.DataType.fp32
HEADS = 2
HEAD_DIM = 16


def _ragged(name: str, offsets: str, trailing: list[int], batch: int, max_per_row: int,
            dtype: thor.DataType = FP16, offsets_dtype: thor.DataType = thor.DataType.uint32) -> RaggedExpression:
    return RaggedExpression(ex.input(name), ex.input(offsets), dtype, trailing, batch, max_per_row, offsets_dtype)


def test_ragged_expression_describes_its_values_and_partition():
    q = _ragged("q", "q_offsets", [HEADS, HEAD_DIM], batch=3, max_per_row=4)
    assert q.batch_size == 3
    assert q.max_values_per_row == 4
    assert q.max_total_values == 12
    assert q.trailing_dimensions == [HEADS, HEAD_DIM]
    assert q.values_dtype == FP16
    assert q.offsets_dtype == thor.DataType.uint32
    assert isinstance(q.values, ex)
    assert isinstance(q.offsets, ex)


def test_ragged_expression_valuewise_ops_keep_the_partition_and_segment_ops_reduce_rows():
    x = _ragged("x", "offsets", [4], batch=2, max_per_row=5, dtype=FP32)
    bias = ex.input("bias")
    for y in (x + x, x - x, x * x, x / (x + 1.0), x * 2.0, 2.0 * x, 1.0 - x, x + bias, -x, x.relu(), x.abs(), x.exp(),
              x.map_values(lambda v: v * v), x.cast(FP16), x.slice_last_dimension(1, 2)):
        assert isinstance(y, RaggedExpression)
        assert y.max_total_values == x.max_total_values
        assert y.batch_size == x.batch_size
    assert x.slice_last_dimension(1, 2).trailing_dimensions == [2]
    for reduced in (x.segment_sum(), x.segment_min(), x.segment_max(), x.segment_mean()):
        assert isinstance(reduced, ex)
    scores = _ragged("s", "offsets", [], batch=2, max_per_row=5, dtype=FP32)
    assert isinstance(scores.segment_softmax(), RaggedExpression)

    # Two ragged operands must share one partition expression.
    other = _ragged("y", "other_offsets", [4], batch=2, max_per_row=5, dtype=FP32)
    with pytest.raises(Exception):
        x + other


def test_ragged_attention_result_is_on_the_query_side():
    q = _ragged("q", "q_offsets", [HEADS, HEAD_DIM], batch=2, max_per_row=4)
    # k and v share their partition: one offsets expression.
    kv_offsets = ex.input("kv_offsets")
    k = RaggedExpression(ex.input("k"), kv_offsets, FP16, [HEADS, HEAD_DIM], 2, 6)
    v = RaggedExpression(ex.input("v"), kv_offsets, FP16, [HEADS, HEAD_DIM], 2, 6)

    cross = RaggedExpression.scaled_dot_product_attention(q, k, v, compute_dtype=FP32, output_dtype=FP16)
    assert isinstance(cross, RaggedExpression)
    assert cross.max_total_values == q.max_total_values

    dense_k, dense_v = ex.input("dense_k"), ex.input("dense_v")
    ragged_q = RaggedExpression.scaled_dot_product_attention(q, dense_k, dense_v, value_head_dim=HEAD_DIM)
    assert isinstance(ragged_q, RaggedExpression)
    dense_q = RaggedExpression.scaled_dot_product_attention(ex.input("dense_q"), k, v)
    assert isinstance(dense_q, ex)

    with pytest.raises(ValueError, match="value_head_dim"):
        RaggedExpression.scaled_dot_product_attention(q, dense_k, dense_v)
    with pytest.raises(TypeError, match="both be ragged or both dense"):
        RaggedExpression.scaled_dot_product_attention(q, k, dense_v)
    with pytest.raises(TypeError, match="needs a ragged side"):
        RaggedExpression.scaled_dot_product_attention(ex.input("a"), dense_k, dense_v)


def _gpu(arr: np.ndarray, dtype: thor.DataType, stream: Stream) -> PhysicalTensor:
    host = PhysicalTensor(Placement(DeviceType.cpu, 0), PhysicalTensor.Descriptor(dtype, list(arr.shape)))
    host.numpy()[...] = arr.astype(numpy_dtypes.from_thor(dtype))
    device = PhysicalTensor(Placement(DeviceType.gpu, 0), PhysicalTensor.Descriptor(dtype, list(arr.shape)))
    device.copy_from_async(host, stream)
    return device


def _host(tensor: PhysicalTensor, dtype: thor.DataType, stream: Stream) -> np.ndarray:
    host = PhysicalTensor(Placement(DeviceType.cpu, 0), PhysicalTensor.Descriptor(dtype, list(tensor.dimensions)))
    host.copy_from_async(tensor, stream)
    stream.synchronize()
    return host.numpy().copy()


def _packed(rng: np.random.Generator, lengths: list[int], max_per_row: int) -> np.ndarray:
    values = np.full((len(lengths) * max_per_row, HEADS, HEAD_DIM), np.nan, dtype=np.float32)
    active = int(sum(lengths))
    values[:active] = rng.uniform(-1.0, 1.0, size=(active, HEADS, HEAD_DIM)).astype(np.float16).astype(np.float32)
    return values


def _offsets(lengths: list[int], dtype) -> np.ndarray:
    offsets = np.zeros(len(lengths) + 1, dtype=dtype)
    offsets[1:] = np.cumsum(lengths)
    return offsets


def _reference(q: np.ndarray, k: np.ndarray, v: np.ndarray, q_lengths: list[int], kv_lengths: list[int]) -> np.ndarray:
    out = np.zeros_like(q)
    q_start = kv_start = 0
    for q_len, kv_len in zip(q_lengths, kv_lengths):
        for h in range(HEADS):
            scores = q[q_start:q_start + q_len, h] @ k[kv_start:kv_start + kv_len, h].T / math.sqrt(HEAD_DIM)
            scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
            out[q_start:q_start + q_len, h] = (scores / scores.sum(axis=-1, keepdims=True)) @ v[kv_start:kv_start + kv_len, h]
        q_start += q_len
        kv_start += kv_len
    return out


@pytest.mark.cuda
def test_ragged_cross_attention_expression_matches_reference():
    batch, mq, mkv = 3, 4, 6
    q_lengths, kv_lengths = [0, 3, 4], [2, 6, 5]
    rng = np.random.default_rng(7)
    q_np, k_np, v_np = _packed(rng, q_lengths, mq), _packed(rng, kv_lengths, mkv), _packed(rng, kv_lengths, mkv)

    q_offsets = ex.input("q_offsets")
    kv_offsets = ex.input("kv_offsets")
    q = RaggedExpression(ex.input("q"), q_offsets, FP16, [HEADS, HEAD_DIM], batch, mq)
    k = RaggedExpression(ex.input("k"), kv_offsets, FP16, [HEADS, HEAD_DIM], batch, mkv, thor.DataType.uint64)
    v = RaggedExpression(ex.input("v"), kv_offsets, FP16, [HEADS, HEAD_DIM], batch, mkv, thor.DataType.uint64)
    out = RaggedExpression.scaled_dot_product_attention(q, k, v, compute_dtype=FP32, output_dtype=FP16)
    eq = ex.compile(out.values, device_num=0)

    stream = Stream(gpu_num=0)
    inputs = {
        "q": _gpu(q_np, FP16, stream),
        "k": _gpu(k_np, FP16, stream),
        "v": _gpu(v_np, FP16, stream),
        "q_offsets": _gpu(_offsets(q_lengths, np.uint32), thor.DataType.uint32, stream),
        "kv_offsets": _gpu(_offsets(kv_lengths, np.uint64), thor.DataType.uint64, stream),
    }
    assert eq.output_shape(inputs) == [batch * mq, HEADS, HEAD_DIM]
    stamped = eq.stamp(inputs, stream)
    stamped.run()
    got = _host(stamped.output(), FP16, stream).astype(np.float32)
    active = sum(q_lengths)
    expected = _reference(q_np, k_np, v_np, q_lengths, kv_lengths)
    np.testing.assert_allclose(got[:active], expected[:active], rtol=5e-2, atol=5e-2)


@pytest.mark.cuda
def test_ragged_cross_attention_in_a_custom_layer_matches_reference(tmp_path):
    batch, mq, mkv = 3, 4, 6
    q_lengths, kv_lengths = [0, 3, 4], [2, 6, 5]
    network_name = "python-ragged-cross-attention-custom-layer"
    network = thor.Network(network_name)
    q_in = thor.layers.RaggedNetworkInput(network, "q", FP16, [HEADS, HEAD_DIM], max_values_per_row=mq,
                                          offsets_data_type=thor.DataType.uint32)
    kv_in = thor.layers.RaggedNetworkInput(network, "kv", FP16, [HEADS, HEAD_DIM], max_values_per_row=mkv,
                                           offsets_data_type=thor.DataType.uint64)

    def build(context: thor.layers.CustomLayerRaggedBuildContext):
        q, kv = context.ragged("q"), context.ragged("kv")
        return {"out": RaggedExpression.scaled_dot_product_attention(q, kv, kv, compute_dtype=FP32, output_dtype=FP16)}

    layer = thor.layers.CustomLayer(network=network, inputs={"q": q_in, "kv": kv_in}, build=build)
    out = layer["out"]
    assert isinstance(out, thor.RaggedTensor)
    assert out.shares_partition_with(q_in)
    assert not out.shares_partition_with(kv_in)
    thor.layers.RaggedNetworkOutput(network, "out", out)

    rng = np.random.default_rng(11)
    q_np, kv_np = _packed(rng, q_lengths, mq), _packed(rng, kv_lengths, mkv)

    def ragged_input(values: np.ndarray, lengths: list[int], max_per_row: int, offsets_dtype, thor_offsets_dtype):
        cpu = Placement(DeviceType.cpu, 0)
        values_tensor = PhysicalTensor(cpu, PhysicalTensor.Descriptor(FP16, list(values.shape)))
        values_tensor.numpy()[...] = values.astype(np.float16)
        offsets = _offsets(lengths, offsets_dtype)
        offsets_tensor = PhysicalTensor(cpu, PhysicalTensor.Descriptor(thor_offsets_dtype, [len(offsets)]))
        offsets_tensor.numpy()[...] = offsets
        return thor.physical.PhysicalRaggedTensor(values_tensor, offsets_tensor, max_values_per_row=max_per_row)

    feed = {
        "q": ragged_input(q_np, q_lengths, mq, np.uint32, thor.DataType.uint32),
        "kv": ragged_input(kv_np, kv_lengths, mkv, np.uint64, thor.DataType.uint64),
    }
    expected = _reference(q_np, kv_np, kv_np, q_lengths, kv_lengths)
    active = sum(q_lengths)

    placed = network.place(batch, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    result = placed.infer(feed)["out"]
    np.testing.assert_allclose(result.values.numpy()[:active].astype(np.float32), expected[:active], rtol=5e-2, atol=5e-2)

    save_dir = tmp_path / "ragged_cross_attention"
    placed.save(str(save_dir), overwrite=False, save_optimizer_state=False)
    loaded = thor.Network(network_name)
    loaded.load(str(save_dir))
    loaded_placed = loaded.place(batch, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    loaded_result = loaded_placed.infer(feed)["out"]
    np.testing.assert_allclose(
        loaded_result.values.numpy()[:active].astype(np.float32), expected[:active], rtol=5e-2, atol=5e-2)
