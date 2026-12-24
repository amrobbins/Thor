"""Runtime execution namespace."""

from collections.abc import Sequence
import enum

import thor
import thor.parameters


class PlacedNetwork:
    def save(self, directory: str, overwrite: bool = False, save_optimizer_state: bool = False) -> None: ...

    def get_num_stamps(self) -> int: ...

    def set_training_dropout_enabled(self, enabled: bool) -> None:
        """
        Drain work already submitted by this placement, then enable or disable training-time dropout
        for all controllable physical layers. Configured dropout probabilities are unchanged. Callers
        must not submit batches concurrently with this operation.
        """

    def is_training_dropout_enabled(self) -> bool: ...

    def get_num_training_dropout_controllable_layers(self) -> int: ...

    def infer(self, batch_inputs: dict, stamp_index: int = 0) -> dict:
        """
        Run one inference batch through this placed network stamp.

        Parameters
        ----------
        batch_inputs : dict[str, thor.physical.PhysicalTensor | thor.physical.PhysicalRaggedTensor]
            Logical dense or ragged input fields keyed by NetworkInput/RaggedNetworkInput name.
            A RaggedNetworkInput declared with ``partition=...`` may be supplied as just
            its packed PhysicalTensor values; the referenced partition-owning input
            supplies offsets for that batch.
        stamp_index : int, default 0
            Stamped network instance to execute.

        Returns
        -------
        dict[str, thor.physical.PhysicalTensor | thor.physical.PhysicalRaggedTensor]
            Logical external outputs keyed by NetworkOutput/RaggedNetworkOutput name. Ragged component tensors remain implementation details.
        """

    def get_stamped_network(self, i: int) -> "ThorImplementation::StampedNetwork": ...

    def get_network_name(self) -> str: ...

    def get_num_trainable_layers(self) -> int: ...

    def resolve_parameter_reference(self, parameter_reference: thor.parameters.ParameterReference) -> thor.parameters.BoundParameter: ...

    def resolve_parameter_references(self, parameter_references: Sequence[thor.parameters.ParameterReference]) -> list[thor.parameters.BoundParameter]: ...

    def has_api_tensor(self, tensor: thor.Tensor) -> bool: ...

    def resolve_api_tensor(self, tensor: thor.Tensor) -> thor.Tensor: ...

    def resolve_api_tensors(self, tensors: Sequence[thor.Tensor]) -> list[thor.Tensor]: ...

    def has_network_input(self, name: str) -> bool: ...

    def get_network_input_names(self, stamp_index: int = 0) -> list[str]: ...

class ReductionTuningDepth(enum.Enum):
    quick = 1

    regular = 0

    ultra = 2

class StatusCode(enum.Enum):
    success = 0

    floating_input = 1

    dangling_output = 2

    gpu_out_of_memory = 3

    duplicate_named_network_input = 4

    duplicate_named_network_output = 5

    deadlock_cycle = 6

__all__: list = ['PlacedNetwork', 'ReductionTuningDepth', 'StatusCode', 'set_strict_fp32', 'strict_fp32']

def set_strict_fp32(strict: bool) -> None:
    """
    Run GEMMs on FP32 in strict FP32 (``True``) or on TF32 tensor cores (``False``, the default).

        One process-wide switch. It applies to cuBLASLt GEMMs whose operands and output are FP32 and whose compute dtype is
        FP32 (a FullyConnected or matmul with no compute dtype given included). A GEMM reads it when it is stamped, so set
        it before a network is placed; a placed network keeps the mode it was stamped with. A compute dtype of TF32 is TF32
        either way. GEMMs on other dtypes, and Thor's own kernels (convolutions, reductions), are not affected.
    """

def strict_fp32() -> bool:
    """
    Whether GEMMs on FP32 are stamped in strict FP32 (``thor.runtime.set_strict_fp32``).
    """

def __dir__() -> list[str]: ...
