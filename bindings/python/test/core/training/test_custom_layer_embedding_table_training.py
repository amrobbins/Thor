import math

import numpy as np
import pytest
import thor
from thor.physical import Expression as ex


# A trainable parameter that is the table of an embedding lookup in a CustomLayer trains as an Embedding layer's
# weights do: its gradient goes to Thor's embedding backward, which updates the rows the batch hit. The C++ tests cover
# the layer (CustomLayerTest, EmbeddingTableTrainsThroughTheEmbeddingBackward...); this one trains it from Python.
#
# log_rate = base + table[id], with every example looking up the same row: that row is the scalar bias of
# test_fully_connected_epilogue_training.py's single-parameter head, so one SGD step has the same expected loss.

VOCABULARY_SIZE = 5
ROW = 2
ROWS = 4


def _build_table_bias_poisson_head(name: str, *, initial_bias: float):
    network = thor.Network(name)
    ids = thor.layers.NetworkInput(network, "ids", [1], thor.DataType.uint32).get_feature_output()
    base = thor.layers.NetworkInput(network, "base_log_rate", [1, 1], thor.DataType.fp32).get_feature_output()
    labels = thor.layers.NetworkInput(network, "labels", [1, 1], thor.DataType.fp32).get_feature_output()

    table = thor.parameters.ParameterSpecification(
        name="table",
        shape=[VOCABULARY_SIZE, 1],
        dtype=thor.DataType.fp32,
        initializer=thor.initializers.UniformRandom(initial_bias, initial_bias),
        trainable=True,
    )

    def build(context):
        return {"log_rate": context.input("base") + ex.embedding_lookup(context.input("ids"), context.param("table"))}

    log_rate = thor.layers.CustomLayer(
        network=network,
        inputs={"base": base, "ids": ids},
        output_names=["log_rate"],
        parameters=[table],
        build=build,
    )["log_rate"]

    loss = thor.losses.distribution.PoissonNLLLoss(
        network,
        log_rate,
        labels,
        log_input=True,
        full=False,
        eps=1.0e-8,
        loss_data_type=thor.DataType.fp32,
    )
    thor.layers.NetworkOutput(network, "loss", loss.get_loss(), thor.DataType.fp32)
    return network


def _training_data(*, target: float):
    tensors = {
        "ids": np.full((ROWS, 1), ROW, dtype=np.uint32),
        "base_log_rate": np.full((ROWS, 1, 1), math.log(10.0), dtype=np.float32),
        "labels": np.full((ROWS, 1, 1), target, dtype=np.float32),
    }
    dataset = thor.data.NumpyDataset(tensors)
    indices = np.arange(ROWS, dtype=np.int64)
    splits = thor.data.DatasetSplitManifest(
        dataset=dataset,
        train_indices=indices,
        validate_indices=indices,
    )
    return thor.data.TrainingData(
        dataset=dataset,
        splits=splits,
        batching=thor.data.BatchPolicy(batch_size=ROWS, randomize_train=False),
        dataset_name="custom_layer_embedding_table_poisson",
        device_storage="off",
    )


def _expected_loss_after_one_sgd_update(*, target: float, initial_bias: float, lr: float):
    rate = math.exp(math.log(10.0) + initial_bias)
    updated_bias = initial_bias - lr * (rate - target)
    updated_log_rate = math.log(10.0) + updated_bias
    return math.exp(updated_log_rate) - target * updated_log_rate


@pytest.mark.cuda
def test_custom_layer_embedding_table_trains_through_the_embedding_backward():
    target = 20.0
    initial_bias = -0.5
    lr = 0.01
    trainer = thor.training.Trainer(
        _build_table_bias_poisson_head("custom_layer_embedding_table", initial_bias=initial_bias),
        data=_training_data(target=target),
        optimizer=thor.optimizers.Sgd(initial_learning_rate=lr, momentum=0.0),
        debug_synchronous=False,
        stats_interval_s=0.0,
        max_in_flight_batches=1,
        scalar_tensors_to_report=["loss"],
        stats_color="never",
    )
    result = trainer.fit(epochs=1, check_best_model_every_epochs=0)
    assert result.status == "completed"

    expected_loss = _expected_loss_after_one_sgd_update(target=target, initial_bias=initial_bias, lr=lr)
    observed_loss = float(result.final_validation_loss)
    assert observed_loss == pytest.approx(expected_loss, rel=2.0e-5, abs=2.0e-5), (
        f"the table row did not take one SGD step: observed={observed_loss:.9f} expected={expected_loss:.9f}"
    )
