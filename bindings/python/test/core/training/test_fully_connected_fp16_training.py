"""A FullyConnected with GEMMs on tensor-scaled FP16 copies (fp16_tensor_scaling), trained from Python against the same
FP32 layer without them: the same seed, data and optimizer, so the two differ only by FP16's rounding of each GEMM's
operands (11 bits, as TF32's). Any GPU."""

import numpy as np
import pytest
import thor

ROWS = 256
IN_FEATURES = 64
HIDDEN = 128
OUT_FEATURES = 64


def _build(name: str, fp16_tensor_scaling):
    network = thor.Network(name, seed=20261228)
    features = thor.layers.NetworkInput(network, "features", [IN_FEATURES], thor.DataType.fp32).get_feature_output()
    labels = thor.layers.NetworkInput(network, "labels", [OUT_FEATURES], thor.DataType.fp32).get_feature_output()
    hidden = thor.layers.FullyConnected(
        network, features, HIDDEN, True, activation=thor.activations.Relu(), fp16_tensor_scaling=fp16_tensor_scaling
    )
    predictions = thor.layers.FullyConnected(
        network, hidden.get_feature_output(), OUT_FEATURES, True, activation=None, fp16_tensor_scaling=fp16_tensor_scaling
    )
    for layer in (hidden, predictions):
        assert layer.get_weights_data_type() == thor.DataType.fp32
        assert layer.get_output_data_type() == thor.DataType.fp32
        assert (layer.get_fp16_tensor_scaling() is None) == (not fp16_tensor_scaling)
    loss = thor.losses.MSE(network, predictions.get_feature_output(), labels)
    thor.layers.NetworkOutput(network, "loss", loss.get_loss(), thor.DataType.fp32)
    return network


def _training_data():
    rng = np.random.default_rng(7)
    features = rng.uniform(-1.0, 1.0, (ROWS, IN_FEATURES)).astype(np.float32)
    teacher = rng.uniform(-1.0, 1.0, (IN_FEATURES, OUT_FEATURES)).astype(np.float32) / np.sqrt(IN_FEATURES)
    labels = np.tanh(features @ teacher).astype(np.float32)
    dataset = thor.data.NumpyDataset({"features": features, "labels": labels})
    indices = np.arange(ROWS, dtype=np.int64)
    splits = thor.data.DatasetSplitManifest(dataset=dataset, train_indices=indices, validate_indices=indices)
    return thor.data.TrainingData(
        dataset=dataset,
        splits=splits,
        batching=thor.data.BatchPolicy(batch_size=64, randomize_train=False),
        dataset_name="fc_fp16_teacher",
        device_storage="off",
    )


def _fit(name: str, fp16_tensor_scaling) -> float:
    trainer = thor.training.Trainer(
        _build(name, fp16_tensor_scaling),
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
def test_an_fp16_tensor_scaled_fully_connected_trains_as_the_fp32_one_does():
    plain = _fit("fc_fp16_training_plain", None)
    fp16_all = _fit("fc_fp16_training_all", True)
    fp16_forward = _fit(
        "fc_fp16_training_forward", thor.physical.Fp16MatmulRecipe(lhs_gradient=False, rhs_gradient=False)
    )
    print(f"final training loss: plain {plain:.6g}, fp16 all {fp16_all:.6g}, fp16 forward {fp16_forward:.6g}")
    for fp16 in (fp16_all, fp16_forward):
        # 11-bit operands move the loss by very little.
        assert fp16 == pytest.approx(plain, rel=0.02)
