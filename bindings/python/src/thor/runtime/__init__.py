"""Runtime execution namespace."""

from __future__ import annotations

from .. import _thor as _thor

PlacedNetwork = _thor.PlacedNetwork
ReductionTuningDepth = _thor.ReductionTuningDepth
StatusCode = _thor.StatusCode

__all__ = [
    "PlacedNetwork",
    "ReductionTuningDepth",
    "StatusCode",
    "set_strict_fp32",
    "strict_fp32",
]


def set_strict_fp32(strict: bool) -> None:
    """Run GEMMs on FP32 in strict FP32 (``True``) or on TF32 tensor cores (``False``, the default).

    One process-wide switch. It applies to cuBLASLt GEMMs whose operands and output are FP32 and whose compute dtype is
    FP32 (a FullyConnected or matmul with no compute dtype given included). A GEMM reads it when it is stamped, so set
    it before a network is placed; a placed network keeps the mode it was stamped with. A compute dtype of TF32 is TF32
    either way. GEMMs on other dtypes, and Thor's own kernels (convolutions, reductions), are not affected.
    """
    if not isinstance(strict, bool):
        raise TypeError(f"thor.runtime.set_strict_fp32() takes a bool, got {type(strict).__name__}")
    _thor._set_strict_fp32(strict)


def strict_fp32() -> bool:
    """Whether GEMMs on FP32 are stamped in strict FP32 (``thor.runtime.set_strict_fp32``)."""
    return _thor._strict_fp32()


def _set_public_name(obj: object, name: str) -> None:
    for attr, value in (("__module__", __name__), ("__qualname__", name), ("__name__", name)):
        try:
            setattr(obj, attr, value)
        except (AttributeError, TypeError):
            pass


for _obj, _name in (
    (PlacedNetwork, "PlacedNetwork"),
    (ReductionTuningDepth, "ReductionTuningDepth"),
    (StatusCode, "StatusCode"),
):
    _set_public_name(_obj, _name)


def __dir__() -> list[str]:
    return sorted(__all__)


del _obj, _name
