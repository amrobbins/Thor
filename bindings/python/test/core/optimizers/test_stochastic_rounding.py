"""thor.optimizers' stochastic-rounding setting: per narrow dtype, whether accumulating stores round stochastically."""

import pytest
import thor

NARROW = [thor.DataType.bf16, thor.DataType.fp16, thor.DataType.fp8_e4m3, thor.DataType.fp8_e5m2]


@pytest.fixture(autouse=True)
def _restore_defaults():
    thor.optimizers.reset_stochastic_rounding()
    yield
    thor.optimizers.reset_stochastic_rounding()


def test_defaults():
    assert thor.optimizers.uses_stochastic_rounding(thor.DataType.bf16)
    assert not thor.optimizers.uses_stochastic_rounding(thor.DataType.fp16)
    assert thor.optimizers.uses_stochastic_rounding(thor.DataType.fp8_e4m3)
    assert thor.optimizers.uses_stochastic_rounding(thor.DataType.fp8_e5m2)


@pytest.mark.parametrize("dtype", NARROW)
def test_each_dtype_is_set_on_its_own(dtype):
    before = {other: thor.optimizers.uses_stochastic_rounding(other) for other in NARROW}
    for stochastic in (False, True, False):
        thor.optimizers.set_stochastic_rounding(dtype, stochastic)
        assert thor.optimizers.uses_stochastic_rounding(dtype) == stochastic
        for other in NARROW:
            if other != dtype:
                assert thor.optimizers.uses_stochastic_rounding(other) == before[other]


def test_reset_puts_back_the_defaults():
    for dtype in NARROW:
        thor.optimizers.set_stochastic_rounding(dtype, dtype == thor.DataType.fp16)
    thor.optimizers.reset_stochastic_rounding()
    test_defaults()


@pytest.mark.parametrize("dtype", [thor.DataType.fp32, thor.DataType.fp64, thor.DataType.int32, thor.DataType.bool])
def test_other_dtypes_are_rejected(dtype):
    with pytest.raises(ValueError):
        thor.optimizers.set_stochastic_rounding(dtype, True)
    with pytest.raises(ValueError):
        thor.optimizers.uses_stochastic_rounding(dtype)
