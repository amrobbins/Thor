"""A network's seed: the same seed gives the same initial weights bitwise; unseeded placements draw one each."""

import numpy as np
import pytest
import thor


def _cpu_tensor(values: np.ndarray, dtype: thor.DataType) -> thor.physical.PhysicalTensor:
    values = np.asarray(values, dtype=thor.physical.numpy_dtypes.from_thor(dtype), order="C")
    placement = thor.physical.Placement(thor.physical.DeviceType.cpu, 0)
    descriptor = thor.physical.PhysicalTensor.Descriptor(dtype, list(values.shape))
    tensor = thor.physical.PhysicalTensor(placement, descriptor)
    tensor.numpy()[...] = values
    return tensor


def _network(name, seed=None):
    n = thor.Network(name, seed=seed)
    x = thor.layers.NetworkInput(n, "input", [8], thor.DataType.fp32).get_feature_output()
    x = thor.layers.FullyConnected(n, x, 16, True, activation=None).get_feature_output()
    x = thor.layers.FullyConnected(n, x, 4, True, activation=None).get_feature_output()
    thor.layers.NetworkOutput(n, "output", x, thor.DataType.fp32)
    return n


_INPUT = np.linspace(-1.0, 1.0, 3 * 8, dtype=np.float32).reshape(3, 8)


def _outputs(network):
    placed = network.place(3, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    return np.array(placed.infer({"input": _cpu_tensor(_INPUT, thor.DataType.fp32)})["output"].numpy(), copy=True)


def test_seed_property():
    assert thor.Network("seed_default").seed is None
    assert thor.Network("seed_default").last_placement_seed is None
    n = thor.Network("seed_set", seed=7)
    assert n.seed == 7
    n.seed = 2**64 - 1
    assert n.seed == 2**64 - 1
    n.seed = None
    assert n.seed is None
    with pytest.raises(TypeError):
        thor.Network("seed_negative", seed=-1)


@pytest.mark.cuda
def test_the_same_seed_gives_the_same_weights_bitwise():
    a = _outputs(_network("seed_same_a", seed=1234))
    b = _outputs(_network("seed_same_b", seed=1234))
    c = _outputs(_network("seed_other", seed=1235))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.cuda
def test_an_unseeded_placement_is_reproduced_by_its_seed():
    unseeded = _network("seed_unseeded")
    first = _outputs(unseeded)
    drawn = unseeded.last_placement_seed
    assert drawn is not None
    assert unseeded.seed is None
    assert np.array_equal(first, _outputs(_network("seed_reproduced", seed=drawn)))


@pytest.mark.cuda
def test_the_seed_is_saved_with_the_network(tmp_path):
    name = "seed_saved"
    n = _network(name, seed=42)
    placed = n.place(3, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    placed.save(str(tmp_path / "saved"), overwrite=False, save_optimizer_state=False)
    loaded = thor.Network(name)
    loaded.load(str(tmp_path / "saved"))
    assert loaded.seed == 42


def test_unset_dropout_seeds_are_none():
    """A dropout seed not given stays unset (each stamp's comes from the network's seed); a given one is kept."""
    n = thor.Network("dropout_seed_unset", seed=3)
    q = thor.layers.NetworkInput(n, "q", [4, 8, 32], thor.DataType.fp16).get_feature_output()
    seq = thor.layers.NetworkInput(n, "seq", [1], thor.DataType.int32).get_feature_output()
    sdpa = thor.layers.ScaledDotProductAttention(n, q, sequence_lengths=seq, dropout_probability=0.125)
    assert sdpa.get_dropout_seed() is None
    given = thor.layers.ScaledDotProductAttention(n, q, sequence_lengths=seq, dropout_probability=0.125, dropout_seed=9)
    assert given.get_dropout_seed() == 9

    tokens = thor.layers.NetworkInput(n, "tokens", [5, 8], thor.DataType.bf16).get_feature_output()
    attention = thor.layers.Attention(
        n,
        tokens,
        tokens,
        tokens,
        2,
        head_dim=4,
        output_data_type=thor.DataType.bf16,
        sdpa_dropout_probability=0.25,
        output_dropout_probability=0.25,
    )
    assert attention.get_sdpa_dropout_seed() is None
    assert attention.get_dropout_seed() is None
    assert attention.get_output_dropout_seed() is None

    x = thor.layers.NetworkInput(n, "features", [8], thor.DataType.fp32).get_feature_output()
    fc = thor.layers.FullyConnected(n, x, 8, True, activation=None, output_dropout_probability=0.25)
    assert fc.get_output_dropout_seed() is None
