import pytest
import thor


def test_gelu_constructs():
    a = thor.activations.Gelu()
    assert a is not None
    assert isinstance(a, thor.activations.Gelu)


def test_gelu_rejects_unexpected_args():
    # __new__ takes only cls, so passing args should TypeError at the Python binding level
    with pytest.raises(TypeError):
        thor.activations.Gelu(123)

    with pytest.raises(TypeError):
        thor.activations.Gelu(alpha=1.0)


def test_gelu_is_activation_subclass():
    assert isinstance(thor.activations.Gelu(), thor.activations.Activation)
