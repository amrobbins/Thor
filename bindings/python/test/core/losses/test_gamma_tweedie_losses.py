import math
import json

import numpy as np
import pytest
import thor


def _net(name: str):
    return thor.Network(name)


def _tensor_1d(size: int, dtype=thor.DataType.fp32):
    return thor.Tensor([size], dtype)


def _cpu_tensor(values: np.ndarray, dtype: thor.DataType) -> thor.physical.PhysicalTensor:
    values = np.asarray(values, dtype=thor.physical.numpy_dtypes.from_thor(dtype), order="C")
    placement = thor.physical.Placement(thor.physical.DeviceType.cpu, 0)
    descriptor = thor.physical.PhysicalTensor.Descriptor(dtype, list(values.shape))
    tensor = thor.physical.PhysicalTensor(placement, descriptor)
    tensor.numpy()[...] = values
    return tensor


def _reduce_loss(raw: np.ndarray, reported_loss_shape: thor.losses.LossShape) -> np.ndarray:
    if reported_loss_shape == thor.losses.LossShape.raw:
        return raw
    if reported_loss_shape == thor.losses.LossShape.per_example:
        return np.sum(raw, axis=1, keepdims=True)

    batch_size = raw.shape[0]
    if reported_loss_shape == thor.losses.LossShape.per_output:
        return (np.sum(raw, axis=0, keepdims=True) / batch_size).astype(np.float32)
    if reported_loss_shape == thor.losses.LossShape.batch:
        return np.array([[np.sum(raw) / batch_size]], dtype=np.float32)
    raise AssertionError(f"Unhandled loss shape: {reported_loss_shape}")


def _gamma_nll_reference(predictions: np.ndarray, labels: np.ndarray, eps: float) -> np.ndarray:
    mean = np.maximum(predictions.astype(np.float32), eps)
    target = labels.astype(np.float32)
    return (np.log(mean) + target / mean).astype(np.float32)


def _tweedie_reference(predictions: np.ndarray, labels: np.ndarray, power: float, eps: float) -> np.ndarray:
    mean = np.maximum(predictions.astype(np.float32), eps)
    target = np.maximum(labels.astype(np.float32), 0.0)
    safe_target = np.maximum(target, eps)

    if np.isclose(power, 0.0, atol=1.0e-6):
        loss = (target - mean) ** 2
    elif np.isclose(power, 1.0, atol=1.0e-6):
        loss = 2.0 * (target * np.log(safe_target / mean) - target + mean)
    elif np.isclose(power, 2.0, atol=1.0e-6):
        loss = 2.0 * (np.log(mean / safe_target) + target / mean - 1.0)
    else:
        p = np.float32(power)
        loss = 2.0 * (
            safe_target ** (2.0 - p) / ((1.0 - p) * (2.0 - p))
            - target * mean ** (1.0 - p) / (1.0 - p)
            + mean ** (2.0 - p) / (2.0 - p)
        )
    return loss.astype(np.float32)


def _run_gamma_nll_loss_network(
    predictions: np.ndarray,
    labels: np.ndarray,
    eps: float,
    reported_loss_shape: thor.losses.LossShape,
) -> np.ndarray:
    shape_name = str(reported_loss_shape).split(".")[-1]
    n = thor.Network(f"test_net_gamma_nll_loss_numerical_{shape_name}")
    dtype = thor.DataType.fp32
    feature_dims = list(predictions.shape[1:])
    predictions_input = thor.layers.NetworkInput(n, "predictions", feature_dims, dtype)
    labels_input = thor.layers.NetworkInput(n, "labels", feature_dims, dtype)
    loss = thor.losses.distribution.GammaNLLLoss(
        n,
        predictions_input.get_feature_output(),
        labels_input.get_feature_output(),
        eps,
        dtype,
        reported_loss_shape,
    )
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), dtype)

    placed = n.place(
        predictions.shape[0],
        inference_only=True,
        forced_devices=[0],
        forced_num_stamps_per_gpu=1,
    )
    outputs = placed.infer({"predictions": _cpu_tensor(predictions, dtype), "labels": _cpu_tensor(labels, dtype)})
    assert set(outputs.keys()) == {"loss"}
    return np.array(outputs["loss"].numpy(), copy=True)


def _run_tweedie_loss_network(
    predictions: np.ndarray,
    labels: np.ndarray,
    power: float,
    eps: float,
    reported_loss_shape: thor.losses.LossShape,
) -> np.ndarray:
    shape_name = str(reported_loss_shape).split(".")[-1]
    n = thor.Network(f"test_net_tweedie_loss_numerical_{shape_name}_{power}")
    dtype = thor.DataType.fp32
    feature_dims = list(predictions.shape[1:])
    predictions_input = thor.layers.NetworkInput(n, "predictions", feature_dims, dtype)
    labels_input = thor.layers.NetworkInput(n, "labels", feature_dims, dtype)
    loss = thor.losses.distribution.TweedieLoss(
        n,
        predictions_input.get_feature_output(),
        labels_input.get_feature_output(),
        power,
        eps,
        dtype,
        reported_loss_shape,
    )
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), dtype)

    placed = n.place(
        predictions.shape[0],
        inference_only=True,
        forced_devices=[0],
        forced_num_stamps_per_gpu=1,
    )
    outputs = placed.infer({"predictions": _cpu_tensor(predictions, dtype), "labels": _cpu_tensor(labels, dtype)})
    assert set(outputs.keys()) == {"loss"}
    return np.array(outputs["loss"].numpy(), copy=True)


def test_gamma_nll_loss_constructs_defaults():
    n = _net("test_net_gamma_nll_loss")
    preds = _tensor_1d(5)
    labels = _tensor_1d(5)

    loss = thor.losses.distribution.GammaNLLLoss(n, preds, labels)
    assert isinstance(loss, thor.losses.distribution.GammaNLLLoss)
    assert loss.eps == pytest.approx(1.0e-6)


def test_gamma_nll_loss_constructs_with_options_loss_dtype_and_shape():
    n = _net("test_net_gamma_nll_loss_options")
    preds = _tensor_1d(4, thor.DataType.fp16)
    labels = _tensor_1d(4, thor.DataType.fp16)

    loss = thor.losses.distribution.GammaNLLLoss(
        n,
        preds,
        labels,
        1.0e-5,
        thor.DataType.fp32,
        thor.losses.LossShape.per_example,
    )
    assert isinstance(loss, thor.losses.distribution.GammaNLLLoss)
    assert loss.eps == pytest.approx(1.0e-5)


def test_tweedie_loss_constructs_defaults():
    n = _net("test_net_tweedie_loss")
    preds = _tensor_1d(5)
    labels = _tensor_1d(5)

    loss = thor.losses.distribution.TweedieLoss(n, preds, labels)
    assert isinstance(loss, thor.losses.distribution.TweedieLoss)
    assert loss.power == pytest.approx(1.5)
    assert loss.eps == pytest.approx(1.0e-6)


def test_tweedie_loss_constructs_with_options_loss_dtype_and_shape():
    n = _net("test_net_tweedie_loss_options")
    preds = _tensor_1d(4, thor.DataType.fp16)
    labels = _tensor_1d(4, thor.DataType.fp16)

    loss = thor.losses.distribution.TweedieLoss(
        n,
        preds,
        labels,
        2.0,
        1.0e-5,
        thor.DataType.fp32,
        thor.losses.LossShape.per_example,
    )
    assert isinstance(loss, thor.losses.distribution.TweedieLoss)
    assert loss.power == pytest.approx(2.0)
    assert loss.eps == pytest.approx(1.0e-5)


def test_tweedie_loss_accepts_per_output_example_weights():
    n = _net("test_net_tweedie_loss_example_weights")
    preds = _tensor_1d(4)
    labels = _tensor_1d(4)
    weights = _tensor_1d(4)

    loss = thor.losses.distribution.TweedieLoss(
        n,
        preds,
        labels,
        power=1.5,
        example_weights=weights,
    )

    assert loss.get_example_weights() == weights


@pytest.mark.parametrize("loss_class", [thor.losses.distribution.GammaNLLLoss, thor.losses.distribution.TweedieLoss])
@pytest.mark.parametrize("shape", ["batch", "per_output", "per_example", "raw"])
def test_gamma_tweedie_loss_reported_loss_shape_variants_construct(loss_class, shape):
    n = _net(f"test_net_{loss_class.__name__}_{shape}")
    preds = _tensor_1d(3)
    labels = _tensor_1d(3)
    loss_shape = getattr(thor.losses.LossShape, shape)

    if loss_class is thor.losses.distribution.TweedieLoss:
        loss = loss_class(n, preds, labels, 1.5, 1.0e-6, None, loss_shape)
    else:
        loss = loss_class(n, preds, labels, 1.0e-6, None, loss_shape)
    assert isinstance(loss, loss_class)


@pytest.mark.parametrize("loss_class", [thor.losses.distribution.GammaNLLLoss, thor.losses.distribution.TweedieLoss])
def test_gamma_tweedie_loss_rejects_mismatched_labels(loss_class):
    n = _net(f"test_net_{loss_class.__name__}_mismatch")
    preds = _tensor_1d(2)
    labels = _tensor_1d(3)

    with pytest.raises(ValueError, match=r"labels dimensions [\s\S]* must match predictions dimensions"):
        loss_class(n, preds, labels)


@pytest.mark.parametrize("loss_class", [thor.losses.distribution.GammaNLLLoss, thor.losses.distribution.TweedieLoss])
def test_gamma_tweedie_loss_accepts_multidimensional_predictions(loss_class):
    n = _net(f"test_net_{loss_class.__name__}_multidimensional")
    preds = thor.Tensor([2, 3, 4], thor.DataType.fp32)
    labels = thor.Tensor([2, 3, 4], thor.DataType.fp32)

    loss = loss_class(n, preds, labels, reported_loss_shape=thor.losses.LossShape.raw)
    assert loss.get_loss().get_dimensions() == [2, 3, 4]


@pytest.mark.parametrize("loss_class", [thor.losses.distribution.GammaNLLLoss, thor.losses.distribution.TweedieLoss])
def test_gamma_tweedie_loss_rejects_integer_predictions(loss_class):
    n = _net(f"test_net_{loss_class.__name__}_int_pred")
    preds = _tensor_1d(3, thor.DataType.uint16)
    labels = _tensor_1d(3)

    with pytest.raises(ValueError, match=r"predictions must use fp16 or fp32 dtype"):
        loss_class(n, preds, labels)


@pytest.mark.parametrize("loss_class", [thor.losses.distribution.GammaNLLLoss, thor.losses.distribution.TweedieLoss])
def test_gamma_tweedie_loss_rejects_invalid_loss_data_type(loss_class):
    n = _net(f"test_net_{loss_class.__name__}_invalid_loss_dtype")
    preds = _tensor_1d(1)
    labels = _tensor_1d(1)

    with pytest.raises(ValueError, match=r"loss_data_type must be fp16 or fp32"):
        if loss_class is thor.losses.distribution.TweedieLoss:
            loss_class(n, preds, labels, 1.5, 1.0e-6, thor.DataType.int32)
        else:
            loss_class(n, preds, labels, 1.0e-6, thor.DataType.int32)


@pytest.mark.parametrize("loss_class", [thor.losses.distribution.GammaNLLLoss, thor.losses.distribution.TweedieLoss])
def test_gamma_tweedie_loss_rejects_non_positive_eps(loss_class):
    n = _net(f"test_net_{loss_class.__name__}_bad_eps")
    preds = _tensor_1d(1)
    labels = _tensor_1d(1)

    with pytest.raises(ValueError, match=r"eps must be greater than zero"):
        if loss_class is thor.losses.distribution.TweedieLoss:
            loss_class(n, preds, labels, 1.5, 0.0)
        else:
            loss_class(n, preds, labels, 0.0)


def test_tweedie_loss_rejects_non_finite_power():
    n = _net("test_net_tweedie_loss_non_finite_power")
    preds = _tensor_1d(1)
    labels = _tensor_1d(1)

    with pytest.raises(ValueError, match=r"power must be finite"):
        thor.losses.distribution.TweedieLoss(n, preds, labels, float("nan"))


@pytest.mark.cuda
@pytest.mark.parametrize(
    "reported_loss_shape",
    [
        thor.losses.LossShape.raw,
        thor.losses.LossShape.per_example,
        thor.losses.LossShape.per_output,
        thor.losses.LossShape.batch,
    ],
)
def test_gamma_nll_loss_numerical_forward_matches_reference(reported_loss_shape):
    eps = 1.0e-5
    predictions = np.array(
        [
            [0.5, 1.25, 3.5, 0.75],
            [2.0, 0.25, 1.5, 4.0],
        ],
        dtype=np.float32,
    )
    labels = np.array(
        [
            [0.25, 1.0, 2.0, 4.0],
            [3.0, 0.5, 5.0, 1.0],
        ],
        dtype=np.float32,
    )

    raw_expected = _gamma_nll_reference(predictions, labels, eps)
    expected = _reduce_loss(raw_expected, reported_loss_shape)
    actual = _run_gamma_nll_loss_network(predictions, labels, eps, reported_loss_shape)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "reported_loss_shape",
    [
        thor.losses.LossShape.raw,
        thor.losses.LossShape.per_example,
        thor.losses.LossShape.per_output,
        thor.losses.LossShape.batch,
    ],
)
@pytest.mark.parametrize("power", [0.0, 1.0, 1.5, 2.0])
def test_tweedie_loss_numerical_forward_matches_reference(reported_loss_shape, power):
    eps = 1.0e-5
    predictions = np.array(
        [
            [0.5, 1.25, 3.5, 0.75],
            [2.0, 0.25, 1.5, 4.0],
        ],
        dtype=np.float32,
    )
    labels = np.array(
        [
            [0.25, 1.0, 2.0, 4.0],
            [3.0, 0.5, 5.0, 1.0],
        ],
        dtype=np.float32,
    )

    raw_expected = _tweedie_reference(predictions, labels, power, eps)
    expected = _reduce_loss(raw_expected, reported_loss_shape)
    actual = _run_tweedie_loss_network(predictions, labels, power, eps, reported_loss_shape)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.cuda
def test_tweedie_loss_example_weights_mask_forward_loss():
    eps = 1.0e-5
    power = 1.5
    predictions = np.array([[0.5, 1.25, 3.5, 0.75], [2.0, 0.25, 1.5, 4.0]], dtype=np.float32)
    labels = np.array([[0.25, 1.0, 2.0, 4.0], [3.0, 0.5, 5.0, 1.0]], dtype=np.float32)
    weights = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]], dtype=np.float32)

    n = thor.Network("test_net_tweedie_loss_weighted_numerical")
    dtype = thor.DataType.fp32
    predictions_input = thor.layers.NetworkInput(n, "predictions", [4], dtype)
    labels_input = thor.layers.NetworkInput(n, "labels", [4], dtype)
    weights_input = thor.layers.NetworkInput(n, "weights", [4], dtype)
    loss = thor.losses.distribution.TweedieLoss(
        n,
        predictions_input.get_feature_output(),
        labels_input.get_feature_output(),
        power=power,
        eps=eps,
        loss_data_type=dtype,
        reported_loss_shape=thor.losses.LossShape.raw,
        example_weights=weights_input.get_feature_output(),
    )
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), dtype)

    placed = n.place(2, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    outputs = placed.infer(
        {
            "predictions": _cpu_tensor(predictions, dtype),
            "labels": _cpu_tensor(labels, dtype),
            "weights": _cpu_tensor(weights, dtype),
        }
    )
    expected = _tweedie_reference(predictions, labels, power, eps) * weights
    np.testing.assert_allclose(np.array(outputs["loss"].numpy(), copy=True), expected, rtol=1e-5, atol=1e-6)


def test_gamma_nll_loss_save_load_round_trip_serializes_support_layers(tmp_path):
    n = thor.Network("test_net_gamma_nll_loss_round_trip")
    dtype = thor.DataType.fp32
    predictions_input = thor.layers.NetworkInput(n, "predictions", [4], dtype)
    labels_input = thor.layers.NetworkInput(n, "labels", [4], dtype)
    loss = thor.losses.distribution.GammaNLLLoss(
        n,
        predictions_input.get_feature_output(),
        labels_input.get_feature_output(),
        1.0e-5,
        dtype,
        thor.losses.LossShape.per_example,
    )
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), dtype)

    arch = json.loads(n.get_architecture_json())
    assert sum(1 for layer in arch["layers"] if layer["layer_type"] == "custom_loss") == 1
    assert sum(1 for layer in arch["layers"] if layer["layer_type"] == "loss_shaper") == 1

    save_dir = tmp_path / "gamma_nll_model"
    n.save(str(save_dir), overwrite=False)
    loaded = thor.Network("test_net_gamma_nll_loss_round_trip")
    loaded.load(str(save_dir))
    loaded_arch = json.loads(loaded.get_architecture_json())
    assert sum(1 for layer in loaded_arch["layers"] if layer["layer_type"] == "custom_loss") == 1
    assert sum(1 for layer in loaded_arch["layers"] if layer["layer_type"] == "loss_shaper") == 1


def test_tweedie_loss_save_load_round_trip_serializes_support_layers(tmp_path):
    n = thor.Network("test_net_tweedie_loss_round_trip")
    dtype = thor.DataType.fp32
    predictions_input = thor.layers.NetworkInput(n, "predictions", [4], dtype)
    labels_input = thor.layers.NetworkInput(n, "labels", [4], dtype)
    loss = thor.losses.distribution.TweedieLoss(
        n,
        predictions_input.get_feature_output(),
        labels_input.get_feature_output(),
        1.5,
        1.0e-5,
        dtype,
        thor.losses.LossShape.per_example,
    )
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), dtype)

    arch = json.loads(n.get_architecture_json())
    assert sum(1 for layer in arch["layers"] if layer["layer_type"] == "custom_loss") == 1
    assert sum(1 for layer in arch["layers"] if layer["layer_type"] == "loss_shaper") == 1

    save_dir = tmp_path / "tweedie_model"
    n.save(str(save_dir), overwrite=False)
    loaded = thor.Network("test_net_tweedie_loss_round_trip")
    loaded.load(str(save_dir))
    loaded_arch = json.loads(loaded.get_architecture_json())
    assert sum(1 for layer in loaded_arch["layers"] if layer["layer_type"] == "custom_loss") == 1
    assert sum(1 for layer in loaded_arch["layers"] if layer["layer_type"] == "loss_shaper") == 1


def test_tweedie_loss_weighted_save_load_round_trip_serializes_support_layers(tmp_path):
    n = thor.Network("test_net_tweedie_loss_weighted_round_trip")
    dtype = thor.DataType.fp32
    predictions_input = thor.layers.NetworkInput(n, "predictions", [4], dtype)
    labels_input = thor.layers.NetworkInput(n, "labels", [4], dtype)
    weights_input = thor.layers.NetworkInput(n, "weights", [4], dtype)
    loss = thor.losses.distribution.TweedieLoss(
        n,
        predictions_input.get_feature_output(),
        labels_input.get_feature_output(),
        power=1.5,
        eps=1.0e-5,
        loss_data_type=dtype,
        reported_loss_shape=thor.losses.LossShape.per_example,
        example_weights=weights_input.get_feature_output(),
    )
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), dtype)

    arch = json.loads(n.get_architecture_json())
    assert sum(1 for layer in arch["layers"] if layer["layer_type"] == "multi_input_custom_loss") == 1
    assert sum(1 for layer in arch["layers"] if layer["layer_type"] == "loss_shaper") == 1

    save_dir = tmp_path / "tweedie_weighted_model"
    n.save(str(save_dir), overwrite=False)
    loaded = thor.Network("test_net_tweedie_loss_weighted_round_trip")
    loaded.load(str(save_dir))
    loaded_arch = json.loads(loaded.get_architecture_json())
    assert sum(1 for layer in loaded_arch["layers"] if layer["layer_type"] == "multi_input_custom_loss") == 1
    assert sum(1 for layer in loaded_arch["layers"] if layer["layer_type"] == "loss_shaper") == 1


def _gamma_mean_dispersion_reference(mean, labels, dispersion, eps):
    mean = np.asarray(mean, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    safe_labels = np.maximum(labels, eps)
    dispersion = np.asarray(dispersion, dtype=np.float64)
    concentration = 1.0 / dispersion
    lgamma = np.vectorize(math.lgamma)
    return (
        lgamma(concentration)
        + concentration * (np.log(mean) + np.log(dispersion))
        - (concentration - 1.0) * np.log(safe_labels)
        + labels / (mean * dispersion)
    ).astype(np.float32)


def test_gamma_nll_loss_accepts_learned_dispersion_log_parameters_and_weights():
    n = _net("test_gamma_generalized_api")
    log_mean = _tensor_1d(4)
    labels = _tensor_1d(4)
    log_dispersion = _tensor_1d(4)
    weights = _tensor_1d(1)

    loss = thor.losses.distribution.GammaNLLLoss(
        n,
        log_mean,
        labels,
        dispersion=log_dispersion,
        log_mean=True,
        log_dispersion=True,
        example_weights=weights,
    )

    assert loss.log_mean is True
    assert loss.log_dispersion is True
    assert loss.dispersion == log_dispersion
    assert loss.get_example_weights() == weights


def test_gamma_nll_loss_rejects_log_dispersion_without_dispersion_tensor():
    n = _net("test_gamma_log_dispersion_requires_tensor")
    mean = _tensor_1d(2)
    labels = _tensor_1d(2)
    with pytest.raises(ValueError, match=r"log_dispersion=True requires dispersion"):
        thor.losses.distribution.GammaNLLLoss(n, mean, labels, log_dispersion=True)


@pytest.mark.cuda
def test_gamma_nll_loss_learned_log_dispersion_matches_reference():
    eps = 1.0e-6
    mean = np.array([[0.5, 1.25, 3.5], [2.0, 0.75, 4.0]], dtype=np.float32)
    labels = np.array([[0.25, 1.0, 2.0], [3.0, 0.5, 5.0]], dtype=np.float32)
    dispersion = np.array([[0.2, 0.5, 1.1], [0.75, 0.3, 0.6]], dtype=np.float32)
    weights = np.array([[1.0, 0.5, 0.0], [1.5, 0.25, 1.0]], dtype=np.float32)

    n = thor.Network("test_gamma_generalized_forward")
    dtype = thor.DataType.fp32
    mean_input = thor.layers.NetworkInput(n, "log_mean", [3], dtype)
    labels_input = thor.layers.NetworkInput(n, "labels", [3], dtype)
    dispersion_input = thor.layers.NetworkInput(n, "log_dispersion", [3], dtype)
    weights_input = thor.layers.NetworkInput(n, "weights", [3], dtype)
    loss = thor.losses.distribution.GammaNLLLoss(
        n,
        mean_input.get_feature_output(),
        labels_input.get_feature_output(),
        dispersion=dispersion_input.get_feature_output(),
        log_mean=True,
        log_dispersion=True,
        example_weights=weights_input.get_feature_output(),
        reported_loss_shape=thor.losses.LossShape.raw,
    )
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), dtype)
    placed = n.place(2, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    outputs = placed.infer(
        {
            "log_mean": _cpu_tensor(np.log(mean), dtype),
            "labels": _cpu_tensor(labels, dtype),
            "log_dispersion": _cpu_tensor(np.log(dispersion), dtype),
            "weights": _cpu_tensor(weights, dtype),
        }
    )

    expected = _gamma_mean_dispersion_reference(mean, labels, dispersion, eps) * weights
    np.testing.assert_allclose(np.array(outputs["loss"].numpy(), copy=True), expected, rtol=2e-5, atol=2e-5)


def _ragged_pair(network, prefix="ragged", dtype=thor.DataType.fp32):
    predictions = thor.layers.RaggedNetworkInput(
        network,
        f"{prefix}_predictions",
        dtype,
        [2],
        max_values_per_row=4,
    )
    labels = thor.layers.RaggedNetworkInput(
        network,
        f"{prefix}_labels",
        dtype,
        [2],
        partition=predictions,
    )
    return predictions, labels


def test_tweedie_loss_constructs_ragged_raw_and_preserves_partition():
    n = _net("ragged_tweedie")
    predictions, labels = _ragged_pair(n, "tweedie")
    loss = thor.losses.distribution.TweedieLoss(
        n,
        predictions,
        labels,
        power=1.5,
        reported_loss_shape=thor.losses.LossShape.raw,
    )
    assert loss.is_ragged
    assert loss.get_predictions() == predictions
    assert loss.get_labels() == labels
    assert isinstance(loss.get_loss(), thor.RaggedTensor)
    assert loss.get_loss().row_partition_token == predictions.row_partition_token


def test_gamma_nll_loss_constructs_ragged_dispersion_and_preserves_partition():
    n = _net("ragged_gamma")
    mean, labels = _ragged_pair(n, "gamma")
    dispersion = thor.layers.RaggedNetworkInput(
        n,
        "gamma_dispersion",
        thor.DataType.fp32,
        [2],
        partition=mean,
    )
    weights = thor.layers.NetworkInput(n, "gamma_weights", [1], thor.DataType.fp16).get_feature_output()
    loss = thor.losses.distribution.GammaNLLLoss(
        n,
        mean,
        labels,
        dispersion=dispersion,
        example_weights=weights,
        reported_loss_shape=thor.losses.LossShape.raw,
    )
    assert loss.is_ragged
    assert loss.dispersion == dispersion
    assert isinstance(loss.get_loss(), thor.RaggedTensor)
    assert loss.get_loss().row_partition_token == mean.row_partition_token
    assert loss.example_weights == weights


def test_gamma_tweedie_reject_per_output_and_mismatched_partition():
    n = _net("ragged_distribution_reject")
    predictions, labels = _ragged_pair(n, "base")
    with pytest.raises(ValueError, match=r"per_output.*undefined"):
        thor.losses.distribution.TweedieLoss(
            n, predictions, labels, reported_loss_shape=thor.losses.LossShape.per_output
        )
    different = thor.layers.RaggedNetworkInput(
        n,
        "different_partition",
        thor.DataType.fp32,
        [2],
        max_values_per_row=4,
    )
    with pytest.raises(ValueError, match=r"exact same row partition"):
        thor.losses.distribution.GammaNLLLoss(n, predictions, labels, dispersion=different)


@pytest.mark.parametrize(
    "case",
    [
        "poisson_labels",
        "gaussian_variance",
        "laplace_scale",
        "negative_binomial_dispersion",
        "student_t_log_scale",
        "student_t_learned_dof",
        "gamma_labels",
        "gamma_dispersion",
        "tweedie_labels",
    ],
)
def test_distribution_ragged_bindings_reject_mismatched_logical_values_geometry(case):
    """All distribution wrappers compare semantic [M, ...features], not archived B or capacity."""
    n = _net(f"distribution_logical_geometry_{case}")
    source = thor.layers.RaggedNetworkInput(
        n, "source", thor.DataType.fp32, [2], max_values_per_row=4
    )
    same = thor.layers.RaggedNetworkInput(
        n, "same", thor.DataType.fp32, [2], partition=source
    )
    different = thor.layers.RaggedNetworkInput(
        n, "different", thor.DataType.fp32, [3], partition=source
    )
    losses = thor.losses.distribution
    constructors = {
        "poisson_labels": lambda: losses.PoissonNLLLoss(n, source, different),
        "gaussian_variance": lambda: losses.GaussianNLLLoss(n, source, same, different),
        "laplace_scale": lambda: losses.LaplaceNLLLoss(n, source, different, same),
        "negative_binomial_dispersion": lambda: losses.NegativeBinomialNLLLoss(n, source, different, same),
        "student_t_log_scale": lambda: losses.StudentTNLLLoss(n, source, different, same),
        "student_t_learned_dof": lambda: losses.StudentTNLLLoss(
            n, source, same, same, learned_log_degrees_of_freedom=different
        ),
        "gamma_labels": lambda: losses.GammaNLLLoss(n, source, different),
        "gamma_dispersion": lambda: losses.GammaNLLLoss(n, source, same, dispersion=different),
        "tweedie_labels": lambda: losses.TweedieLoss(n, source, different, power=1.5),
    }
    with pytest.raises(ValueError, match="identical value geometry"):
        constructors[case]()
