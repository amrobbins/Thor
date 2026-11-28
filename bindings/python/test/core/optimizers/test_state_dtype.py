"""state_dtype on every optimizer: the dtype its per-weight state (moments, velocities, accumulators) is stored in."""

import pytest
import thor

OPTIMIZERS = [
    "Adam",
    "AdamW",
    "NAdam",
    "RAdam",
    "Adamax",
    "Lamb",
    "Lars",
    "Muon",
    "ASGD",
    "RMSprop",
    "Adagrad",
    "Adadelta",
    "Adafactor",
    "Sgd",
]


def _make(name, **kwargs):
    return getattr(thor.optimizers, name)(**kwargs)


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_state_dtype_defaults_to_following_the_weights(name):
    # None: bf16 for weights of 16 bits or fewer (fp16, bf16, fp8), fp32 otherwise.
    assert _make(name).state_dtype is None
    assert _make(name, network=thor.Network(f"test_net_state_dtype_{name}")).state_dtype is None


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_state_dtype_choices(name):
    assert _make(name, state_dtype=thor.DataType.fp32).state_dtype == thor.DataType.fp32
    assert _make(name, state_dtype=thor.DataType.bf16).state_dtype == thor.DataType.bf16
    assert _make(name, state_dtype=None).state_dtype is None


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_state_dtype_rejects_unsupported(name):
    with pytest.raises(ValueError, match=r"state_dtype"):
        _make(name, state_dtype=thor.DataType.fp16)
    with pytest.raises(ValueError, match=r"state_dtype"):
        _make(name, state_dtype=thor.DataType.fp8_e4m3)
    with pytest.raises(TypeError):
        _make(name, state_dtype="bf16")
