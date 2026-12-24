"""Every loss's floating inputs take every Thor floating dtype (fp8_e4m3, fp8_e5m2, fp16, bf16, fp32); every loss stores
its loss in fp32 (plans/Thor_Loss_DType_And_Fused_Reduction_Log_2026-12-23.md).

For each loss: it builds with all of its floating inputs in each dtype, its loss is fp32, and placed with the same input
values in each dtype (values every fp8 format holds exactly) it reports the loss of its fp32 run, to fp32 rounding: the
loss reads its inputs in fp32 whatever they are stored in. Integer inputs (class indices) keep their own dtype.
"""

import numpy as np
import pytest
import thor

_FLOATING_DTYPES = [
    thor.DataType.fp8_e4m3,
    thor.DataType.fp8_e5m2,
    thor.DataType.fp16,
    thor.DataType.bf16,
    thor.DataType.fp32,
]

_BATCH = 4

# Magnitudes with at most 2 significant bits after the leading one: exact in fp8_e5m2, and so in every floating dtype.
_EXACT = np.array([0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0], dtype=np.float32)


def _values(kind: str, dims, salt: int) -> np.ndarray:
    shape = [_BATCH, *dims]
    count = int(np.prod(shape))
    index = np.arange(count) * 5 + salt * 7
    if kind == "signed":
        values = np.where(index % 3 == 0, -1.0, 1.0) * _EXACT[index % len(_EXACT)]
    elif kind == "positive":
        values = _EXACT[index % len(_EXACT)]
    elif kind == "probability":  # in (0, 1)
        values = _EXACT[index % 7]
    elif kind == "small_signed":  # |x| < 1
        values = np.where(index % 2 == 0, -0.25, 0.25) * _EXACT[index % 7]
    elif kind == "negative":  # log-probabilities
        values = -_EXACT[index % len(_EXACT)]
    elif kind == "binary":
        values = (index // 5) % 2
    elif kind == "plus_minus_one":
        values = np.where((index // 5) % 2 == 0, 1.0, -1.0)
    elif kind == "counts":
        values = (index // 5) % 4
    elif kind == "distribution":  # 0.5 / 0.25 / 0.25 on three classes of the last axis
        classes = dims[-1]
        rows = np.zeros((count // classes, classes), dtype=np.float32)
        for r in range(rows.shape[0]):
            first = (r + salt) % classes
            rows[r, first] = 0.5
            rows[r, (first + 1) % classes] += 0.25
            rows[r, (first + 2) % classes] += 0.25
        values = rows.reshape(-1)
    elif kind == "box":  # xyxy with x1 < x2, y1 < y2, every coordinate exact
        boxes = np.array(
            [[0.25, 0.5, 1.5, 1.75], [0.5, 0.25, 1.75, 1.5], [0.125, 0.125, 1.0, 1.25], [0.75, 0.5, 2.0, 1.5]], dtype=np.float32
        )
        values = boxes[(np.arange(count // 4) + salt) % len(boxes)].reshape(-1)
    elif kind == "class":
        values = (np.arange(count) * 2 + 1 + salt) % dims[-1] if dims != [1] else (np.arange(count) * 2 + 1 + salt) % 5
    else:
        raise AssertionError(kind)
    return np.asarray(values, dtype=np.float32).reshape(shape)


# A loss: its inputs (name, dims, value kind, fixed dtype or None for "the dtype under test") and its constructor.
def _cases():
    S = thor.losses
    shape_arg = "reported_loss_shape"

    def two(name, ctor, p="signed", y="signed", dims=(3,), **kw):
        return (name, [("predictions", list(dims), p, None), ("labels", list(dims), y, None)], lambda n, t, s: ctor(n, t["predictions"], t["labels"], **kw, **{shape_arg: s}))

    cases = [
        two("MSE", S.MSE),
        two("MAE", S.MAE),
        two("MAPE", S.MAPE, y="positive"),
        two("MeanPowerError", S.MeanPowerError, exponent=1.5),
        two("SmoothL1Loss", S.SmoothL1Loss, beta=0.5),
        two("HuberLoss", S.HuberLoss, delta=0.5),
        two("QuantileLoss", S.QuantileLoss, quantile=0.25),
        two("ExpectileLoss", S.ExpectileLoss, expectile=0.75),
        two("AsymmetricPowerLoss", S.AsymmetricPowerLoss, level=0.75, exponent=1.5),
        two("BinaryCrossEntropy", S.BinaryCrossEntropy, p="probability", y="binary"),
        two("CategoricalCrossEntropy", S.CategoricalCrossEntropy, y="distribution", dims=(5,)),
        two("SoftTargetCrossEntropy", S.SoftTargetCrossEntropy, y="distribution", dims=(5,)),
        two("KLDivLoss", S.KLDivLoss, p="negative", y="distribution", dims=(4,)),
        two("BinaryFocalLoss", S.classification.BinaryFocalLoss, y="binary", gamma=2.0, alpha=0.25),
        two("CategoricalFocalLoss", S.classification.CategoricalFocalLoss, y="distribution", dims=(4,), gamma=2.0, alpha=0.75),
        two("IoULoss", S.detection.IoULoss, p="box", y="box", dims=(4,)),
        two("GIoULoss", S.detection.GIoULoss, p="box", y="box", dims=(4,)),
        two("DIoULoss", S.detection.DIoULoss, p="box", y="box", dims=(4,)),
        two("CIoULoss", S.detection.CIoULoss, p="box", y="box", dims=(4,)),
        two("GammaNLLLoss", S.distribution.GammaNLLLoss, p="positive", y="positive"),
        two("PoissonNLLLoss", S.distribution.PoissonNLLLoss, y="counts"),
        two("TweedieLoss", S.distribution.TweedieLoss, p="positive", y="positive", power=1.5),
        two("ContrastiveLoss", S.metric_learning.ContrastiveLoss, p="positive", y="binary", margin=1.25),
        two("InfoNCELoss", S.metric_learning.InfoNCELoss, y="distribution", dims=(4,), temperature=0.5),
        two("ListNetLoss", S.ranking.ListNetLoss, y="positive", dims=(4,), score_temperature=0.75, label_temperature=0.5),
        two("ListwiseSoftmaxCrossEntropyLoss", S.ranking.ListwiseSoftmaxCrossEntropyLoss, y="positive", dims=(4,), temperature=0.75),
        two("DiceLoss", S.segmentation.DiceLoss, p="probability", y="binary", dims=(2, 2, 2), smooth=0.5),
        two("TverskyLoss", S.segmentation.TverskyLoss, p="probability", y="binary", dims=(2, 2, 2), alpha=0.25, beta=0.75),
        two("FocalTverskyLoss", S.segmentation.FocalTverskyLoss, p="probability", y="binary", dims=(2, 2, 2)),
        (
            "SparseCategoricalCrossEntropy",
            [("predictions", [5], "signed", None), ("labels", [1], "class", thor.DataType.uint32)],
            lambda n, t, s: S.SparseCategoricalCrossEntropy(n, t["predictions"], t["labels"], 5, s),
        ),
        (
            "GaussianNLLLoss",
            [("predictions", [3], "signed", None), ("labels", [3], "signed", None), ("variance", [3], "positive", None)],
            lambda n, t, s: S.distribution.GaussianNLLLoss(n, t["predictions"], t["labels"], t["variance"], reported_loss_shape=s),
        ),
        (
            "LaplaceNLLLoss",
            [("location", [3], "signed", None), ("scale", [3], "small_signed", None), ("labels", [3], "signed", None)],
            lambda n, t, s: S.distribution.LaplaceNLLLoss(n, t["location"], t["scale"], t["labels"], reported_loss_shape=s),
        ),
        (
            "NegativeBinomialNLLLoss",
            [("mean", [3], "small_signed", None), ("dispersion", [3], "small_signed", None), ("labels", [3], "counts", None)],
            lambda n, t, s: S.distribution.NegativeBinomialNLLLoss(n, t["mean"], t["dispersion"], t["labels"], reported_loss_shape=s),
        ),
        (
            "StudentTNLLLoss",
            [("location", [3], "signed", None), ("log_scale", [3], "small_signed", None), ("labels", [3], "signed", None)],
            lambda n, t, s: S.distribution.StudentTNLLLoss(n, t["location"], t["log_scale"], t["labels"], 3.0, s),
        ),
        (
            "HingeGANDiscriminatorLoss",
            [("real_scores", [3], "small_signed", None), ("fake_scores", [3], "small_signed", None)],
            lambda n, t, s: S.gan.HingeGANDiscriminatorLoss(n, t["real_scores"], t["fake_scores"], s),
        ),
        (
            "HingeGANGeneratorLoss",
            [("fake_scores", [3], "signed", None)],
            lambda n, t, s: S.gan.HingeGANGeneratorLoss(n, t["fake_scores"], s),
        ),
        (
            "LSGANDiscriminatorLoss",
            [("real_scores", [3], "signed", None), ("fake_scores", [3], "signed", None)],
            lambda n, t, s: S.gan.LSGANDiscriminatorLoss(n, t["real_scores"], t["fake_scores"], s),
        ),
        (
            "LSGANGeneratorLoss",
            [("fake_scores", [3], "signed", None)],
            lambda n, t, s: S.gan.LSGANGeneratorLoss(n, t["fake_scores"], s),
        ),
        (
            "WassersteinGANCriticLoss",
            [("real_scores", [3], "signed", None), ("fake_scores", [3], "signed", None)],
            lambda n, t, s: S.gan.WassersteinGANCriticLoss(n, t["real_scores"], t["fake_scores"], s),
        ),
        (
            "WassersteinGANGeneratorLoss",
            [("fake_scores", [3], "signed", None)],
            lambda n, t, s: S.gan.WassersteinGANGeneratorLoss(n, t["fake_scores"], s),
        ),
        (
            "WassersteinGANCriticGradientPenaltyLoss",
            [("real_scores", [1], "signed", None), ("fake_scores", [1], "signed", None), ("sample_gradients", [2, 2], "signed", None)],
            lambda n, t, s: S.gan.WassersteinGANCriticGradientPenaltyLoss(
                n, t["real_scores"], t["fake_scores"], t["sample_gradients"], reported_loss_shape=s
            ),
        ),
        (
            "CosineEmbeddingLoss",
            [("input1", [4], "signed", None), ("input2", [4], "signed", None), ("target", [1], "plus_minus_one", None)],
            lambda n, t, s: S.metric_learning.CosineEmbeddingLoss(n, t["input1"], t["input2"], t["target"], reported_loss_shape=s),
        ),
        (
            "TripletLoss",
            [("anchor", [4], "signed", None), ("positive", [4], "signed", None), ("negative", [4], "signed", None)],
            lambda n, t, s: S.metric_learning.TripletLoss(n, t["anchor"], t["positive"], t["negative"], reported_loss_shape=s),
        ),
        (
            "MarginRankingLoss",
            [("input1", [3], "signed", None), ("input2", [3], "signed", None), ("target", [3], "plus_minus_one", None)],
            lambda n, t, s: S.ranking.MarginRankingLoss(n, t["input1"], t["input2"], t["target"], 0.25, s),
        ),
    ]
    return cases


_CASES = _cases()
_CASE_IDS = [case[0] for case in _CASES]


def _input_dtype(fixed, dtype):
    return fixed if fixed is not None else dtype


def _cpu_tensor(values: np.ndarray, dtype: thor.DataType) -> thor.physical.PhysicalTensor:
    values = np.asarray(values, dtype=thor.physical.numpy_dtypes.from_thor(dtype), order="C")
    placement = thor.physical.Placement(thor.physical.DeviceType.cpu, 0)
    descriptor = thor.physical.PhysicalTensor.Descriptor(dtype, list(values.shape))
    tensor = thor.physical.PhysicalTensor(placement, descriptor)
    tensor.numpy()[...] = values
    return tensor


def _build(case, dtype, shape, network_inputs: bool):
    name, inputs, ctor = case
    n = thor.Network(f"test_loss_dtype_matrix_{name}_{dtype}")
    tensors = {}
    for input_name, dims, _, fixed in inputs:
        input_dtype = _input_dtype(fixed, dtype)
        if network_inputs:
            tensors[input_name] = thor.layers.NetworkInput(n, input_name, dims, input_dtype).get_feature_output()
        else:
            tensors[input_name] = thor.Tensor(dims, input_dtype)
    return n, ctor(n, tensors, shape)


@pytest.mark.parametrize("case", _CASES, ids=_CASE_IDS)
@pytest.mark.parametrize("dtype", _FLOATING_DTYPES)
def test_every_loss_accepts_every_floating_dtype_and_stores_its_loss_in_fp32(case, dtype):
    for shape in [thor.losses.LossShape.batch, thor.losses.LossShape.per_example, thor.losses.LossShape.raw]:
        _, loss = _build(case, dtype, shape, network_inputs=False)
        assert isinstance(loss, thor.losses.Loss)
        assert loss.get_loss().get_data_type() == thor.DataType.fp32


@pytest.mark.parametrize("dtype", _FLOATING_DTYPES)
def test_ctc_loss_accepts_every_floating_logits_dtype(dtype):
    n = thor.Network(f"test_loss_dtype_matrix_ctc_{dtype}")
    logits = thor.layers.NetworkInput(n, "logits", [12, 20], dtype).get_feature_output()
    labels = thor.layers.RaggedNetworkInput(
        n, "labels", thor.DataType.int32, [], offsets_data_type=thor.DataType.uint64, max_values_per_row=12
    )
    input_lengths = thor.layers.NetworkInput(n, "input_lengths", [1], thor.DataType.int32).get_feature_output()
    loss = thor.losses.CtcLoss(n, logits, labels, input_lengths, reported_loss_shape=thor.losses.LossShape.per_example)
    assert loss.get_loss().get_data_type() == thor.DataType.fp32


def _run(case, dtype, shape) -> np.ndarray:
    name, inputs, _ = case
    n, loss = _build(case, dtype, shape, network_inputs=True)
    thor.layers.NetworkOutput(n, "loss", loss.get_loss(), thor.DataType.fp32)
    placed = n.place(_BATCH, inference_only=True, forced_devices=[0], forced_num_stamps_per_gpu=1)
    feeds = {}
    for salt, (input_name, dims, kind, fixed) in enumerate(inputs):
        feeds[input_name] = _cpu_tensor(_values(kind, dims, salt), _input_dtype(fixed, dtype))
    outputs = placed.infer(feeds)
    return np.array(outputs["loss"].numpy(), dtype=np.float32, copy=True)


@pytest.mark.cuda
@pytest.mark.parametrize("case", _CASES, ids=_CASE_IDS)
def test_every_loss_reports_its_fp32_loss_for_every_floating_input_dtype(case):
    for shape in [thor.losses.LossShape.batch, thor.losses.LossShape.per_example]:
        reference = _run(case, thor.DataType.fp32, shape)
        assert np.all(np.isfinite(reference)), f"{case[0]} {shape}: the fp32 loss is not finite"
        for dtype in _FLOATING_DTYPES[:-1]:
            actual = _run(case, dtype, shape)
            np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-6, err_msg=f"{case[0]} {dtype} {shape}")


@pytest.mark.parametrize("case", _CASES, ids=_CASE_IDS)
def test_every_loss_rejects_integer_and_fp64_floating_inputs(case):
    name, inputs, ctor = case
    floating = [i for i, (_, _, _, fixed) in enumerate(inputs) if fixed is None]
    for bad_dtype in [thor.DataType.int32, thor.DataType.fp64]:
        n = thor.Network(f"test_loss_dtype_matrix_reject_{name}")
        tensors = {}
        for i, (input_name, dims, _, fixed) in enumerate(inputs):
            tensors[input_name] = thor.Tensor(dims, bad_dtype if i == floating[0] else _input_dtype(fixed, thor.DataType.fp32))
        with pytest.raises((ValueError, RuntimeError)):
            ctor(n, tensors, thor.losses.LossShape.batch)
