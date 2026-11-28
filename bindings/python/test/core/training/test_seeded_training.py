"""A seeded network's training run repeats bitwise: its initial weights, its dropout masks and the order of its shuffled
training batches all come from the network's seed. An unseeded run is reproduced by setting its placement seed."""

import numpy as np
import pytest
import thor
from conftest import make_numpy_training_data

_EXAMPLES = 64
_BATCH = 8
_EPOCHS = 3


def _data():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((_EXAMPLES + 16, 8)).astype(np.float32)
    y = (x[:, :1] * 0.5 - x[:, 1:2] + 0.25).astype(np.float32)
    return make_numpy_training_data(
        {"examples": x, "labels": y},
        np.arange(_EXAMPLES, dtype=np.int64),
        np.arange(_EXAMPLES, _EXAMPLES + 16, dtype=np.int64),
        _BATCH,
        randomize_train=True,  # shuffled, with no seed of its own: the order comes from the network's seed
        dataset_name="seeded_training",
    )


def _network(name, seed):
    n = thor.Network(name, seed=seed)
    examples = thor.layers.NetworkInput(n, "examples", [8], thor.DataType.fp32)
    labels = thor.layers.NetworkInput(n, "labels", [1], thor.DataType.fp32)
    hidden = thor.layers.FullyConnected(n, examples.get_feature_output(), 16, True).get_feature_output()
    hidden = thor.layers.DropOut(n, hidden, 0.5).get_feature_output()
    predictions = thor.layers.FullyConnected(n, hidden, 1, True, activation=None).get_feature_output()
    loss = thor.losses.MSE(n, predictions, labels.get_feature_output(), thor.DataType.fp32)
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), thor.DataType.fp32)
    thor.layers.NetworkOutput(n, "predictions", predictions, thor.DataType.fp32)
    return n


def _cpu_tensor(values):
    values = np.ascontiguousarray(values, dtype=np.float32)
    placement = thor.physical.Placement(thor.physical.DeviceType.cpu, 0)
    tensor = thor.physical.PhysicalTensor(
        placement, thor.physical.PhysicalTensor.Descriptor(thor.DataType.fp32, list(values.shape)))
    tensor.numpy()[...] = values
    return tensor


def _train(network, directory):
    """Trains, saves the model, and returns its predictions on fixed inputs (the trained weights' fingerprint)."""
    trainer = thor.training.Trainer(
        network,
        data=_data(),
        optimizer=thor.optimizers.Sgd(initial_learning_rate=0.002, momentum=0.9),  # small: no run may diverge
        stats_interval_s=0.0,
        stats_color="never",
    )
    trainer.fit(epochs=_EPOCHS)
    assert trainer.completed_training_epochs == _EPOCHS
    trainer.save_model(str(directory), overwrite=False, save_optimizer_state=False)
    loaded = thor.Network(network.get_network_name())
    loaded.load(str(directory))
    placed = loaded.place(_BATCH, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    x = np.linspace(-2.0, 2.0, _BATCH * 8, dtype=np.float32).reshape(_BATCH, 8)
    # The saved model's inference graph keeps only what the predictions need (no labels, no loss).
    outputs = placed.infer({"examples": _cpu_tensor(x)})
    return np.array(outputs["predictions"].numpy(), copy=True)


@pytest.mark.cuda
def test_a_seeded_training_run_repeats_bitwise(tmp_path):
    first = _train(_network("seeded_training_a", 2024), tmp_path / "a")
    second = _train(_network("seeded_training_b", 2024), tmp_path / "b")
    other = _train(_network("seeded_training_c", 2025), tmp_path / "c")
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


@pytest.mark.cuda
def test_an_unseeded_training_run_is_reproduced_by_its_placement_seed(tmp_path):
    unseeded = _network("unseeded_training", None)
    first = _train(unseeded, tmp_path / "a")
    drawn = unseeded.last_placement_seed
    assert drawn is not None
    assert unseeded.seed is None
    assert np.array_equal(first, _train(_network("unseeded_training_again", drawn), tmp_path / "b"))
