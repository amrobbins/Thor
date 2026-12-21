"""A FullyConnected with block-scaled FP8 GEMMs (fp8_block_scaling), trained from Python against the same layer without
them: the same seed, data and optimizer, so the two differ only by FP8's rounding. Needs compute capability 10 or later
(Blackwell's 32-element UE8M0 block scales)."""

import subprocess

import numpy as np
import pytest
import thor


def _gpu_runs_fp8_block_scales(gpu_num: int = 0) -> bool:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--id={gpu_num}", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
            check=True,
        )
        major_s, _minor_s = (result.stdout or "").strip().splitlines()[0].strip().split(".", 1)
        return int(major_s) >= 10
    except Exception:
        return False


ROWS = 256
IN_FEATURES = 64
HIDDEN = 128
OUT_FEATURES = 64


def _build(name: str, fp8_block_scaling):
    network = thor.Network(name, seed=20261220)
    features = thor.layers.NetworkInput(network, "features", [IN_FEATURES], thor.DataType.bf16).get_feature_output()
    labels = thor.layers.NetworkInput(network, "labels", [OUT_FEATURES], thor.DataType.bf16).get_feature_output()
    hidden = thor.layers.FullyConnected(
        network, features, HIDDEN, True, activation=thor.activations.Relu(), fp8_block_scaling=fp8_block_scaling
    )
    predictions = thor.layers.FullyConnected(
        network, hidden.get_feature_output(), OUT_FEATURES, True, activation=None, fp8_block_scaling=fp8_block_scaling
    )
    loss = thor.losses.MSE(network, predictions.get_feature_output(), labels, thor.DataType.fp32)
    thor.layers.NetworkOutput(network, "loss", loss.get_loss(), thor.DataType.fp32)
    return network


def _training_data():
    rng = np.random.default_rng(7)
    features = rng.uniform(-1.0, 1.0, (ROWS, IN_FEATURES)).astype(np.float32)
    teacher = rng.uniform(-1.0, 1.0, (IN_FEATURES, OUT_FEATURES)).astype(np.float32) / np.sqrt(IN_FEATURES)
    labels = np.tanh(features @ teacher).astype(np.float32)
    bf16 = thor.physical.numpy_dtypes.from_thor(thor.DataType.bf16)
    dataset = thor.data.NumpyDataset({"features": features.astype(bf16), "labels": labels.astype(bf16)})
    indices = np.arange(ROWS, dtype=np.int64)
    splits = thor.data.DatasetSplitManifest(dataset=dataset, train_indices=indices, validate_indices=indices)
    return thor.data.TrainingData(
        dataset=dataset,
        splits=splits,
        batching=thor.data.BatchPolicy(batch_size=64, randomize_train=False),
        dataset_name="fc_fp8_teacher",
        device_storage="off",
    )


def _fit(name: str, fp8_block_scaling) -> float:
    trainer = thor.training.Trainer(
        _build(name, fp8_block_scaling),
        data=_training_data(),
        optimizer=thor.optimizers.Sgd(initial_learning_rate=0.01, momentum=0.0),
        stats_interval_s=0.0,
        max_in_flight_batches=1,
        scalar_tensors_to_report=["loss"],
        stats_color="never",
    )
    result = trainer.fit(epochs=3, check_best_model_every_epochs=0)
    assert result.status == "completed"
    assert np.isfinite(result.final_training_loss)
    return float(result.final_training_loss)


@pytest.mark.cuda
def test_an_fp8_fully_connected_trains_as_the_plain_one_does():
    if not _gpu_runs_fp8_block_scales(0):
        pytest.skip("32-element UE8M0 block scales need compute capability 10 or later.")
    plain = _fit("fc_fp8_training_plain", None)
    fp8_all = _fit("fc_fp8_training_all", True)
    fp8_forward = _fit("fc_fp8_training_forward", thor.physical.Fp8MatmulRecipe(lhs_gradient=False, rhs_gradient=False))
    print(f"final training loss: plain {plain:.6g}, fp8 all {fp8_all:.6g}, fp8 forward {fp8_forward:.6g}")
    for fp8 in (fp8_all, fp8_forward):
        # FP8's rounding moves the loss a little (it ran FP8), and only a little (it trained as the plain layer does).
        assert fp8 != plain
        assert fp8 == pytest.approx(plain, rel=0.05)
