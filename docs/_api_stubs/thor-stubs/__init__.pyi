"""Public Thor Python API."""

from collections.abc import Sequence
import enum

from . import (
    activations as activations,
    constraints as constraints,
    data as data,
    ensembles as ensembles,
    initializers as initializers,
    layers as layers,
    losses as losses,
    metrics as metrics,
    optimizers as optimizers,
    parameters as parameters,
    physical as physical,
    random as random,
    runtime as runtime,
    training as training
)
from .ensembles._manifest import EnsembleModel as EnsembleModel
from .runtime import (
    ReductionTuningDepth as ReductionTuningDepth,
    StatusCode as StatusCode
)


BATCH_VALIDITY_MASK_NAME: str = '__thor_batch_validity_mask'

METRIC_AGGREGATION_DENOMINATOR_NAME: str = '__thor_metric_aggregation_denominator'

METRIC_AGGREGATION_NUMERATOR_NAME: str = '__thor_metric_aggregation_numerator'

class DataType(enum.Enum):
    bool = 21

    int8 = 13

    uint8 = 17

    int16 = 14

    uint16 = 18

    int32 = 15

    uint32 = 19

    int64 = 16

    uint64 = 20

    fp16 = 10

    fp32 = 11

    fp64 = 12

    bf16 = 24

    tf32 = 25

    fp8_e4m3 = 22

    fp8_e5m2 = 23

class MetricAggregation(enum.Enum):
    MEAN_BY_EXAMPLE = 0

    SUM = 1

    MIN = 2

    MAX = 3

    RATIO = 4

class Network:
    def __init__(self, name: str, seed: int | None = None) -> None: ...

    @property
    def seed(self) -> int | None:
        """
        The seed of everything random a placement draws, or None to draw a new one for each placement.
        """

    @seed.setter
    def seed(self, seed: int | None) -> None: ...

    @property
    def last_placement_seed(self) -> int | None:
        """The seed the last placement used (None before the first placement)."""

    def get_network_name(self) -> str: ...

    def get_num_trainable_layers(self) -> int: ...

    def status_code_to_string(self, status_code: runtime.StatusCode) -> str: ...

    def get_last_graph_validation_error(self) -> str:
        """
        Return the detailed diagnostic from the most recent failed graph validation.

        Returns an empty string when no validation failure has been recorded.
        """

    def get_architecture_json(self) -> str: ...

    def save(self, directory: str, overwrite: bool = False) -> None: ...

    def cuda_kernel_source_info(self) -> list: ...

    def cuda_kernel_sources(self) -> list[str]: ...

    def cuda_kernel_source_info_json(self) -> str: ...

    def has_cuda_kernel_expressions(self) -> bool: ...

    def capture_cuda_kernel_save_keys_to_file(self, path: str, overwrite: bool = False) -> None:
        """
        Configure a required out-of-band key capture file for models containing
        CudaKernelExpression CUDA source. Training placement refuses to proceed for
        such networks until this is configured. The file is created immediately with a
        pending marker and overwritten with the final save-time keys when save() runs.
        """

    def clear_cuda_kernel_save_key_capture(self) -> None: ...

    def cuda_kernel_save_key_capture_configured(self) -> bool: ...

    def cuda_kernel_signing_public_keys(self) -> list[str]: ...

    def cuda_kernel_out_of_band_keys(self) -> list: ...

    def get_default_optimizer(self) -> optimizers.Optimizer: ...

    def freeze_training(self) -> None: ...

    def unfreeze_training(self) -> None: ...

    def reset_optimizers(self) -> None:
        """
        Request fresh optimizer state for the next successfully completed training phase.

        Learned parameter values are preserved. Adam moments, momentum/accumulator tensors,
        and optimizer runtime counters are initialized as they are for a newly placed network.
        If the training attempt fails and is retried, the retry also starts with fresh optimizer
        state. The request is consumed only after a training phase completes successfully.
        """

    def set_training_dropout_enabled(self, enabled: bool) -> None:
        """
        Set transient training-time dropout policy for every controllable layer in this API network.

        This does not change configured dropout probabilities and is not serialized. Validation and
        inference remain deterministic. The setting is copied into subsequently placed physical layers.
        """

    def is_training_dropout_enabled(self) -> bool: ...

    def set_reduction_tuning_depth(self, depth: runtime.ReductionTuningDepth | None) -> None:
        """
        Set how much stamp-time autotuning this network's reductions may spend: Network.ReductionTuningDepth.quick (the
        fewest candidates and rounds), .regular (the default) or .ultra (the most). None clears the setting, which means
        regular. A selection tuned at a deeper depth is reused for shallower requests in the same process.

        Every reduction stamped when the network is placed uses this depth, including placements made by trainers and
        training runs; a network composed from several networks uses the deepest depth set on any of them. The setting
        applies to future placements and is not serialized.
        """

    def get_reduction_tuning_depth(self) -> runtime.ReductionTuningDepth:
        """
        Return the depth this network's next placement tunes its reductions at (regular when no depth is set).
        """

    def is_reduction_tuning_depth_set(self) -> bool: ...

    def set_kernel_fusion_enabled(self, enabled: bool) -> None:
        """
        Set whether placing this network fuses kernels across its layers (on by default): neighbouring kernels that fit run as
        one, and what only they read is not written to memory. Where a fused kernel would hold a convolution, placement times it
        against the kernels apart and keeps the fastest.

        Between fused kernels a value keeps its FP32 precision instead of the tensor's data type, so results differ in their last
        bits from the same network placed without fusing. A network composed from several networks is placed without where any of
        them is. The setting applies to future placements, including those made by trainers and training runs, and is not
        serialized. The environment variable THOR_KERNEL_FUSION=0 turns fusing off for every network of the process.
        """

    def is_kernel_fusion_enabled(self) -> bool: ...

    def set_gradient_streams_enabled(self, enabled: bool) -> None:
        """
        Set whether a training placement of this network gives gradient work streams of its own (on by default). On, a layer
        updates its parameters on one of three gradient-update streams the model shares, beside the backward of the layers
        before it, and a layer's backward runs its independent stages (the weights' gradients beside the input's) on helper
        streams. Off, both run on the layer's data stream: the updates right after its backward, and the backward's stages one
        after another.

        Each kernel computes the same either way; the order of work on the GPU, and so what is in the L2 cache, is not. A
        network composed from several networks is placed with them off where any of them has them off. The setting applies to
        future placements and is not serialized. The environment variable THOR_GRADIENT_STREAMS=0 turns them off for every
        network of the process.
        """

    def is_gradient_streams_enabled(self) -> bool: ...

    def get_num_training_dropout_controllable_layers(self) -> int: ...

    def get_trainable_parameter_references(self, training_enabled_only: bool = True) -> list[parameters.ParameterReference]: ...

    def place(self, batch_size: int, inference_only: bool = False, forced_devices: Sequence[int] = [], forced_num_stamps_per_gpu: int = 0, network_outputs_on_gpu: bool = False) -> runtime.PlacedNetwork:
        """
        Place / compile the network for execution.

        Parameters
        ----------
        batch_size : int
        inference_only : bool, default False
        forced_devices : list[int], default []
            Device ids to force placement onto. Thor places on one GPU today, so this is
            [] or [0].
        forced_num_stamps_per_gpu : int, default 0
            Stamps per GPU; 0 or 1 today.
        network_outputs_on_gpu : bool, default False
            Stamp NetworkOutput layers to GPU instead of CPU. When the producer tensor is
            already on that GPU, NetworkOutput aliases the producer instead of copying, so
            ensemble runtime can aggregate member outputs on device before one final
            materialization copy.

        Returns
        -------
        thor.runtime.PlacedNetwork
            Its parameters are initialized when this returns.
        """

    load: _NetworkLoadDescriptor = ...

class RaggedTensor:
    def __init__(self, values: Tensor, row_partition_token: Tensor, max_values_per_row: int) -> None:
        """
        Construct a logical rank-1 ragged tensor with explicit semantic M and a canonical
        row-partition token. The values have shape ``[M, *trailing_dimensions]`` and the
        token has shape ``[1]`` with dtype uint32 or uint64. Neither is a packed runtime
        buffer: placement determines B, physical ``[B*M, ...]`` capacity and, if required,
        ``[B+1]`` offsets. To reuse a partition across values, pass the same token.
        """

    @property
    def values(self) -> Tensor: ...

    @property
    def row_partition_token(self) -> Tensor: ...

    @property
    def row_partition_id(self) -> int: ...

    @property
    def values_data_type(self) -> DataType: ...

    @property
    def offsets_data_type(self) -> DataType: ...

    @property
    def trailing_dimensions(self) -> list[int]: ...

    @property
    def max_values_per_row(self) -> int: ...

    @property
    def ragged_rank(self) -> int: ...

    def get_values(self) -> Tensor: ...

    def get_row_partition_token(self) -> Tensor: ...

    def get_row_partition_id(self) -> int: ...

    def shares_partition_with(self, other: RaggedTensor) -> bool: ...

    def get_values_data_type(self) -> DataType: ...

    def get_offsets_data_type(self) -> DataType: ...

    def get_trailing_dimensions(self) -> list[int]: ...

    def get_ragged_rank(self) -> int: ...

    def get_id(self) -> int: ...

    def __eq__(self, other: RaggedTensor) -> bool: ...

    def __ne__(self, other: RaggedTensor) -> bool: ...

    def version(self) -> "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >": ...

class Tensor:
    def __init__(self, dimensions: list[int], data_type: DataType ) -> None:
        """
        A Tensor that is used to describe the shape of data and to record the
        connections between API elements.

        This tensor does not directly represent a single piece of allocated
        memory - it is possible that multiple instances of physical tensors will
        exist that represent this tensor.

        The actual allocated memory belongs to a physical tensor that is part
        of a stamped network; a corresponding physical tensor can be looked up in
        a stamped network using the ID of this API tensor.

        Parameters
        ----------
        dimensions : list[int]
            The dimensions of the tensor.
            The batch size dimension is **NOT** included here; the batch dimension
            will be created upon realization of a network via the stamping process.
        data_type : thor.DataType
            Data type of all elements in the tensor.
        """

    def get_id(self) -> int: ...

    def __eq__(self, other: Tensor) -> bool: ...

    def __ne__(self, other: Tensor) -> bool: ...

    def get_dimensions(self) -> list[int]: ...

    def get_data_type(self) -> DataType: ...

    def get_total_num_elements(self) -> int: ...

    @staticmethod
    def bytes_per_element(data_type: DataType) -> float: ...

    def get_bytes_per_element(self) -> float: ...

    def get_total_size_in_bytes(self) -> int: ...

    def version(self) -> str: ...

__git_version__: str = 'unknown'

def einsum(equation: str, *operands: Tensor, network: Network | None = None) -> Tensor:
    """
    Create a symbolic einsum operation and return its output tensor.

        The equation describes feature dimensions only; Thor's batch dimension is
        implicit and is preserved. The operation owns no trainable parameters and
        remains differentiable with respect to every operand on a live gradient path.

        When ``network`` is omitted, Thor infers the unique live Python-created
        network that contains every operand. Pass ``network=...`` explicitly when
        working with ambiguous loaded/cloned networks or tensors that are not yet
        associated with a network.
    """

__all__: list = ['BATCH_VALIDITY_MASK_NAME', 'METRIC_AGGREGATION_DENOMINATOR_NAME', 'METRIC_AGGREGATION_NUMERATOR_NAME', 'DataType', 'MetricAggregation', 'EnsembleModel', 'Network', 'RaggedTensor', 'Tensor', '__git_version__', '__version__', 'activations', 'constraints', 'data', 'ensembles', 'einsum', 'initializers', 'layers', 'losses', 'metrics', 'optimizers', 'parameters', 'physical', 'random', 'runtime', 'training']

def __dir__() -> list[str]: ...
