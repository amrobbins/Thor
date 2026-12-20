#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/TakeAlongAxisBackwardKernel.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingKernels.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t MIB = 1024ULL * 1024ULL;
constexpr uint64_t DEFAULT_L2_WORKING_SET_MULTIPLE = 8;
constexpr uint32_t DEFAULT_MAX_ROTATION_SLOTS = 64;
constexpr int DEFAULT_WARMUP_ROUNDS = 2;
constexpr int DEFAULT_TIMING_SAMPLES = 7;

struct BenchmarkOptions {
    int device = 0;
    uint64_t l2_working_set_multiple = DEFAULT_L2_WORKING_SET_MULTIPLE;
    uint32_t max_rotation_slots = DEFAULT_MAX_ROTATION_SLOTS;
    int warmup_rounds = DEFAULT_WARMUP_ROUNDS;
    int timing_samples = DEFAULT_TIMING_SAMPLES;
    std::optional<std::string> family_filter;
    std::optional<std::string> case_filter;
    bool list_cases = false;
};

struct InputSpec {
    std::string name;
    DataType dtype = DataType::FP32;
    std::vector<uint64_t> dimensions;
    // Number of elements that the target fused kernel can actually touch in one
    // launch.  This may be smaller than the backing allocation for strided-view
    // census cases.  std::nullopt means the whole tensor is touched.
    std::optional<uint64_t> compulsory_elements;
    bool structural_metadata = false;
    std::optional<uint32_t> scalar_u32_value;
    // An index input: filled with pseudo-random indices in [0, index_bound) (UINT32 or UINT64) rather than zeros, so
    // a gather or its gradient touches the spread of positions real indices do.
    std::optional<uint64_t> index_bound;
    // Filled with random values in [-1, 1] (Tensor::fillRandom) rather than zeros, for a kernel whose work depends on
    // its values: the take_along_axis backward's fiber walk skips an exact-zero gradient.
    bool random_values = false;
};

// How a take_along_axis_backward case's indices are laid out along the gather axis.
enum class CensusIndexPattern {
    Random,                     // each entry independently: repeats within a fiber, and elements no index names
    DistinctPerFiber,           // each fiber the first J of its own permutation of the K elements: no repeats
    DistinctSharedAcrossInner,  // the same, drawn once per outer position and shared by every inner position: whole
                                // rows gathered, as selecting tokens of [B, S, H] along S does
    OneElement,                 // every entry names element 0: the most a fiber can repeat
};

// A take_along_axis_backward case: TAKE_ALONG_AXIS's gradient for its source, as the kernel sees it.
struct TakeAlongAxisBackwardCensusShape {
    std::vector<uint64_t> indices_dims;
    uint64_t axis = 0;
    uint64_t source_length = 0;
    DataType grad_dtype = DataType::FP32;
    DataType index_dtype = DataType::UINT32;
    CensusIndexPattern index_pattern = CensusIndexPattern::Random;
    // Set for a row that times one of the kernel's paths whatever it would choose (the production choice otherwise).
    std::optional<TakeAlongAxisBackwardPath> forced_path;
};

struct CensusCase {
    std::string family;
    std::string name;
    std::vector<InputSpec> inputs;
    std::vector<uint64_t> output_dimensions;
    DataType output_dtype = DataType::FP32;
    // Set only when the benchmark deliberately forces an arithmetic precision
    // rather than merely allowing the expression type resolver to choose it.
    std::optional<DataType> explicit_compute_dtype;
    // Targeted ordained-path cases can state their expected packet ownership so
    // the census fails loudly if dispatch silently regresses before timing.
    std::optional<uint32_t> expected_elements_per_thread;
    // Root tensor operands logically read per output element.  This deliberately
    // preserves the historical/effective bandwidth interpretation for broadcast
    // cases.  Structural metadata inputs are excluded.
    std::vector<DataType> effective_input_dtypes;
    std::function<Expression()> build_output;
    // Set for the take_along_axis_backward family. The census then times the gradient of build_output (a
    // take_along_axis of "source") for "source", compiled as autodiff builds it (FusedEquation::compileBackward, the
    // upstream gradient bound as "dy"): one TakeAlongAxisBackward stage, its own kernel rather than a fused one.
    std::optional<TakeAlongAxisBackwardCensusShape> take_along_axis_backward;
    // Set for the embedding_forward family: build_output is an embedding lookup, alone or with an epilogue, which plans
    // as one EmbeddingLookup stage whose generated kernel the row describes (embeddingForwardRow).
    bool embedding_forward = false;
};

// What a row reports about the kernel it timed.
struct KernelRow {
    std::string kernel_name;
    std::string launch_kind;
    std::string selected_path;
    uint32_t elements_per_thread = 0;
    uint32_t packet_scalars = 0;
    std::string input_packet_bytes;
    uint64_t output_packet_bytes = 0;
    uint64_t max_packet_bytes = 0;
    uint32_t grid_x = 1;
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;
    uint32_t block_x = 1;
    uint32_t block_y = 1;
    uint32_t block_z = 1;
    int registers_per_thread = 0;
    int local_bytes_per_thread = 0;
    int static_shared_bytes = 0;
    bool device_runtime_extent = false;
    std::string runtime_extent_source = "none";
    uint64_t runtime_extent_occupancy_grid_blocks = 0;
};

struct TimingSummary {
    double best_ms = 0.0;
    double median_ms = 0.0;
    double worst_ms = 0.0;
};

struct PoolSlot {
    std::unordered_map<std::string, Tensor> inputs;
    std::shared_ptr<StampedExecutionPlan> plan;
};

struct LaunchGeometry {
    uint32_t grid_x = 1;
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;
    uint32_t block_x = 1;
    uint32_t block_y = 1;
    uint32_t block_z = 1;
};

[[nodiscard]] uint64_t checkedMultiply(uint64_t lhs, uint64_t rhs, const char* where) {
    if (rhs != 0 && lhs > std::numeric_limits<uint64_t>::max() / rhs) {
        throw std::overflow_error(std::string(where) + " overflowed uint64_t");
    }
    return lhs * rhs;
}

[[nodiscard]] uint64_t checkedAdd(uint64_t lhs, uint64_t rhs, const char* where) {
    if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
        throw std::overflow_error(std::string(where) + " overflowed uint64_t");
    }
    return lhs + rhs;
}

[[nodiscard]] uint64_t ceilDiv(uint64_t numerator, uint64_t denominator) {
    if (denominator == 0) {
        throw std::invalid_argument("ceilDiv denominator must be non-zero");
    }
    return numerator / denominator + static_cast<uint64_t>(numerator % denominator != 0);
}

[[nodiscard]] uint64_t numElements(const std::vector<uint64_t>& dimensions) {
    uint64_t total = 1;
    for (uint64_t dimension : dimensions) {
        total = checkedMultiply(total, dimension, "numElements");
    }
    return total;
}

[[nodiscard]] uint64_t dataTypeBytes(DataType dtype) {
    return static_cast<uint64_t>(TensorDescriptor::getElementSizeInBytes(dtype));
}

[[nodiscard]] std::string dataTypeName(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "fp16";
        case DataType::FP32:
            return "fp32";
        case DataType::BF16:
            return "bf16";
        case DataType::FP8_E4M3:
            return "fp8_e4m3";
        case DataType::FP8_E5M2:
            return "fp8_e5m2";
        case DataType::UINT32:
            return "uint32";
        case DataType::UINT64:
            return "uint64";
        default:
            return "dtype_" + std::to_string(static_cast<int>(dtype));
    }
}

[[nodiscard]] std::string dimensionsString(const std::vector<uint64_t>& dimensions) {
    std::ostringstream out;
    for (size_t i = 0; i < dimensions.size(); ++i) {
        if (i != 0) out << 'x';
        out << dimensions[i];
    }
    return out.str();
}

[[nodiscard]] std::string inputShapesString(const CensusCase& c) {
    std::ostringstream out;
    bool first = true;
    for (const InputSpec& input : c.inputs) {
        if (!first) out << '|';
        first = false;
        out << input.name << ':' << dataTypeName(input.dtype) << ':' << dimensionsString(input.dimensions);
    }
    return out.str();
}

[[nodiscard]] std::string inputDTypesString(const CensusCase& c) {
    std::ostringstream out;
    bool first = true;
    for (const InputSpec& input : c.inputs) {
        if (input.structural_metadata) continue;
        if (!first) out << '|';
        first = false;
        out << dataTypeName(input.dtype);
    }
    return out.str();
}

[[nodiscard]] std::string launchKindName(CompiledEquation::LaunchKind kind) {
    switch (kind) {
        case CompiledEquation::LaunchKind::Flat:
            return "flat";
        case CompiledEquation::LaunchKind::BroadcastSingle:
            return "broadcast_single";
        case CompiledEquation::LaunchKind::BroadcastGrouped:
            return "broadcast_grouped";
        case CompiledEquation::LaunchKind::FusedTiledTranspose:
            return "fused_tiled_transpose";
    }
    return "unknown";
}

[[nodiscard]] std::string runtimeExtentSourceName(RaggedRuntimeExtentSource source) {
    switch (source) {
        case RaggedRuntimeExtentSource::DEVICE_OFFSETS:
            return "device_offsets";
        case RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT:
            return "device_active_count";
        case RaggedRuntimeExtentSource::HOST_EXTENT:
            return "host_extent";
    }
    return "unknown";
}

[[nodiscard]] std::string selectedPathName(const CensusCase& c, const CompiledEquation& compiled) {
    if (compiled.launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose) {
        return "fused_tiled_transpose";
    }
    // A one-group specialized broadcast currently retains LaunchKind::Flat, so
    // use the census case family to distinguish its actual emitter.  This keeps
    // selected_path tied to the code we timed rather than to legacy launch-kind
    // bookkeeping.
    if (c.family == "ragged_broadcast") {
        if (compiled.elements_per_thread == 8u) return "ragged_broadcast_vector8";
        if (compiled.elements_per_thread == 4u) {
            const bool homogeneous_fp32 = c.output_dtype == DataType::FP32 &&
                std::all_of(c.effective_input_dtypes.begin(), c.effective_input_dtypes.end(),
                            [](DataType dtype) { return dtype == DataType::FP32; });
            return homogeneous_fp32 ? "ragged_broadcast_vector4" : "ragged_mixed_broadcast_vector4";
        }
        return "ragged_broadcast_scalar";
    }
    if (c.family == "broadcast" || c.family == "mixed_broadcast") {
        if (compiled.elements_per_thread == 8u) return "broadcast_vector8";
        if (compiled.elements_per_thread == 4u) return "broadcast_vector4";
        return compiled.elements_per_thread > 1 ? "broadcast_vector2" : "broadcast_scalar";
    }
    if (c.family == "indexed") {
        // Forward STRIDED_VIEW nodes are storage aliases in the compiled plan: by
        // the time a fused kernel is stamped, those cases are ordinary runtime
        // tensor views and use the broadcast/flat machinery appropriate to their
        // visible strides. Reserve the indexed label for genuinely index-aware
        // operations such as TAKE_ALONG_AXIS.
        if (c.name.find("take_along_axis") != std::string::npos) {
            return "indexed_gather_scalar";
        }
        if (compiled.elements_per_thread == 8u) return "strided_alias_vector8";
        if (compiled.elements_per_thread == 4u) return "strided_alias_vector4";
        if (compiled.elements_per_thread == 2u) return "strided_alias_vector2";
        return "strided_alias_scalar";
    }
    if (compiled.uses_device_runtime_extent) {
        if (c.family == "ragged_fp32_compute") {
            if (compiled.elements_per_thread == 8u) return "ragged_fp32_compute_vector8";
            if (compiled.elements_per_thread == 4u) return "ragged_fp32_compute_vector4";
            return "ragged_fp32_compute_scalar";
        }
        if (compiled.elements_per_thread == 8u) return "ragged_flat_vector8";
        if (compiled.elements_per_thread == 4u) {
            return c.family == "ragged_mixed" ? "ragged_mixed_flat_vector4" : "ragged_flat_vector4";
        }
        return "ragged_flat_scalar";
    }
    return compiled.elements_per_thread > 1 ? "flat_vector" : "flat_scalar";
}

[[nodiscard]] uint32_t packetScalars(const CompiledEquation& compiled) {
    if (compiled.launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose) {
        return std::max<uint32_t>(1, compiled.tiled_transpose_pack_scalars);
    }
    return std::max<uint32_t>(1, compiled.elements_per_thread);
}

[[nodiscard]] std::string nominalInputPacketBytes(const CensusCase& c, const CompiledEquation& compiled) {
    const uint32_t scalars = packetScalars(compiled);
    std::ostringstream out;
    bool first = true;
    for (const InputSpec& input : c.inputs) {
        if (input.structural_metadata) continue;
        if (!first) out << '|';
        first = false;
        out << checkedMultiply(scalars, dataTypeBytes(input.dtype), "nominal input packet bytes");
    }
    return out.str();
}

[[nodiscard]] uint64_t outputPacketBytes(const CensusCase& c, const CompiledEquation& compiled) {
    return checkedMultiply(packetScalars(compiled), dataTypeBytes(c.output_dtype), "output packet bytes");
}

[[nodiscard]] uint64_t maxNominalPacketBytes(const CensusCase& c, const CompiledEquation& compiled) {
    const uint32_t scalars = packetScalars(compiled);
    uint64_t max_bytes = outputPacketBytes(c, compiled);
    for (const InputSpec& input : c.inputs) {
        if (input.structural_metadata) continue;
        max_bytes = std::max(max_bytes,
                             checkedMultiply(scalars, dataTypeBytes(input.dtype), "max nominal packet bytes"));
    }
    return max_bytes;
}

[[nodiscard]] std::string explicitComputeDTypeName(const CensusCase& c) {
    return c.explicit_compute_dtype.has_value() ? dataTypeName(c.explicit_compute_dtype.value()) : "resolved";
}

[[nodiscard]] std::string expectedElementsPerThreadName(const CensusCase& c) {
    return c.expected_elements_per_thread.has_value() ? std::to_string(c.expected_elements_per_thread.value()) : "none";
}

void checkCuda(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
    }
}

void checkCu(CUresult status, const char* where) {
    if (status == CUDA_SUCCESS) return;
    const char* error_name = nullptr;
    const char* error_string = nullptr;
    (void)cuGetErrorName(status, &error_name);
    (void)cuGetErrorString(status, &error_string);
    throw std::runtime_error(std::string(where) + ": " +
                             (error_name != nullptr ? error_name : "CUDA_ERROR") + " (" +
                             (error_string != nullptr ? error_string : "unknown driver error") + ")");
}

[[nodiscard]] int functionAttribute(CUfunction function, CUfunction_attribute attribute, const char* where) {
    int value = 0;
    checkCu(cuFuncGetAttribute(&value, attribute, function), where);
    return value;
}

[[nodiscard]] LaunchGeometry launchGeometry(const CensusCase& c, const CompiledEquation& compiled) {
    LaunchGeometry geometry;
    if (compiled.launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose) {
        constexpr uint32_t TILE_DIM = 32;
        constexpr uint32_t BLOCK_ROWS = 8;
        constexpr uint64_t MAX_CUDA_GRID_YZ = 65535ULL;
        if (c.output_dimensions.size() < 2) {
            throw std::runtime_error("Fused tiled-transpose census case requires rank >= 2 output");
        }
        uint64_t batch_count = 1;
        for (size_t i = 0; i + 2 < c.output_dimensions.size(); ++i) {
            batch_count = checkedMultiply(batch_count, c.output_dimensions[i], "transpose batch count");
        }
        const uint64_t num_rows = c.output_dimensions[c.output_dimensions.size() - 1];
        const uint64_t num_cols = c.output_dimensions[c.output_dimensions.size() - 2];
        const uint64_t tile_col_scalars = checkedMultiply(TILE_DIM, packetScalars(compiled), "transpose tile columns");
        const uint64_t row_tiles = ceilDiv(num_rows, TILE_DIM);
        const uint64_t flat_grid_y = checkedMultiply(batch_count, row_tiles, "transpose flat grid y");
        const uint64_t grid_y = std::max<uint64_t>(1, std::min<uint64_t>(flat_grid_y, MAX_CUDA_GRID_YZ));
        const uint64_t grid_z = flat_grid_y == 0 ? 1 : ceilDiv(flat_grid_y, grid_y);
        geometry.grid_x = static_cast<uint32_t>(ceilDiv(num_cols, tile_col_scalars));
        geometry.grid_y = static_cast<uint32_t>(grid_y);
        geometry.grid_z = static_cast<uint32_t>(grid_z);
        geometry.block_x = TILE_DIM;
        geometry.block_y = BLOCK_ROWS;
        return geometry;
    }

    const uint64_t max_numel = numElements(c.output_dimensions);
    const uint64_t launch_numel = ceilDiv(max_numel, std::max<uint32_t>(1, compiled.elements_per_thread));
    geometry.block_x = static_cast<uint32_t>(std::min<uint64_t>(launch_numel, 256ULL));
    uint64_t grid_x = ceilDiv(launch_numel, geometry.block_x);
    if (compiled.uses_device_runtime_extent) {
        if (compiled.device_runtime_extent_occupancy_grid_blocks == 0) {
            throw std::runtime_error("Ragged fused census kernel is missing its stamped occupancy launch grid");
        }
        grid_x = std::min<uint64_t>(grid_x, compiled.device_runtime_extent_occupancy_grid_blocks);
    }
    geometry.grid_x = static_cast<uint32_t>(grid_x);
    return geometry;
}

__global__ void readForL2EvictionKernel(const uint4* __restrict__ words,
                                        uint64_t word_count,
                                        unsigned long long* __restrict__ sink) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    unsigned long long local = 0;
    for (; idx < word_count; idx += stride) {
        const uint4 v = words[idx];
        local += static_cast<unsigned long long>(v.x) + v.y + v.z + v.w;
    }
    // Fold every lane's accumulator into lane 0 before the atomic.  This makes
    // every thread's loads observable to the optimizer while keeping the global
    // side effect to one atomic per warp.  The eviction pass is always outside
    // the timed target interval.
    for (int offset = 16; offset > 0; offset >>= 1) {
        local += __shfl_down_sync(0xffffffffU, local, offset);
    }
    if ((threadIdx.x & 31U) == 0U) atomicAdd(sink, local);
}

class L2Evictor {
   public:
    L2Evictor() = default;

    L2Evictor(uint64_t bytes, int device) : bytes_(bytes) {
        if (bytes_ == 0) return;
        ScopedGpu scoped_gpu(device);
        const TensorPlacement placement(TensorPlacement::MemDevices::GPU, device);
        const uint64_t rounded_bytes = ((bytes_ + 15ULL) / 16ULL) * 16ULL;
        bytes_ = rounded_bytes;
        storage_ = Tensor(placement, TensorDescriptor(DataType::UINT32, {bytes_ / sizeof(uint32_t)}));
        sink_ = Tensor(placement, TensorDescriptor(DataType::UINT64, {1}));
    }

    void prime(Stream& stream) {
        if (bytes_ == 0) return;
        checkCuda(cudaMemsetAsync(storage_.getMemPtr<void>(), 0x5a, storage_.getArraySizeInBytes(), stream.getStream()),
                  "cudaMemsetAsync(L2 eviction storage)");
        checkCuda(cudaMemsetAsync(sink_.getMemPtr<void>(), 0, sink_.getArraySizeInBytes(), stream.getStream()),
                  "cudaMemsetAsync(L2 eviction sink)");
        stream.synchronize();
    }

    void evict(Stream& stream) {
        if (bytes_ == 0) return;
        constexpr uint32_t threads = 256;
        const uint64_t word_count = bytes_ / sizeof(uint4);
        int multiprocessor_count = 0;
        checkCuda(cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, stream.getGpuNum()),
                  "cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount)");
        const uint64_t requested_blocks = ceilDiv(word_count, threads);
        const uint64_t useful_blocks = static_cast<uint64_t>(std::max(1, multiprocessor_count)) * 8ULL;
        const uint32_t blocks = static_cast<uint32_t>(std::max<uint64_t>(1, std::min(requested_blocks, useful_blocks)));
        readForL2EvictionKernel<<<blocks, threads, 0, stream.getStream()>>>(
            reinterpret_cast<const uint4*>(storage_.getMemPtr<void>()),
            word_count,
            reinterpret_cast<unsigned long long*>(sink_.getMemPtr<void>()));
        checkCuda(cudaGetLastError(), "readForL2EvictionKernel launch");
    }


   private:
    uint64_t bytes_ = 0;
    Tensor storage_;
    Tensor sink_;
};

[[nodiscard]] Expression typedInput(const std::string& name, DataType storage_dtype) {
    return Expression::input(name, DataType::FP32, storage_dtype);
}

[[nodiscard]] Expression arithmeticBinary(const Expression& x, const Expression& y, DataType output_dtype) {
    return ((x * Expression(1.25)) + (y * Expression(-0.5))).withOutputDType(output_dtype);
}

[[nodiscard]] Expression arithmeticDeep(const Expression& x, const Expression& y, DataType output_dtype) {
    return (((x * Expression(1.25)) + (y * Expression(-0.5)) + ((x - y) * Expression(0.125)) - Expression(0.25))
                .swish() *
            Expression(0.75))
        .withOutputDType(output_dtype);
}

[[nodiscard]] CensusCase makeDenseUnaryCase(std::string name,
                                            DataType dtype,
                                            const std::vector<uint64_t>& shape) {
    CensusCase c;
    c.family = "dense";
    c.name = std::move(name);
    c.inputs = {{"x", dtype, shape, std::nullopt, false, std::nullopt}};
    c.output_dimensions = shape;
    c.output_dtype = dtype;
    c.effective_input_dtypes = {dtype};
    c.build_output = [dtype] {
        const Expression x = typedInput("x", dtype);
        return (x * Expression(1.125)).relu().withOutputDType(dtype);
    };
    return c;
}

// A compute-bound packed chain: every transcendental the packed (vector2) lane form computes per lane in FP32 (exp,
// ln, sqrt, exp2, log2, exp10, log10, tanh), each node in the packed compute dtype so the stage takes the vector2 form.
// Times the cost of computing those in FP32 (expf, logf, ...) rather than with CUDA's half2 approximations.
[[nodiscard]] CensusCase makeDenseTranscendentalCase(std::string name, DataType dtype, const std::vector<uint64_t>& shape) {
    CensusCase c;
    c.family = "dense_transcendental";
    c.name = std::move(name);
    c.inputs = {{"x", dtype, shape, std::nullopt, false, std::nullopt}};
    c.output_dimensions = shape;
    c.output_dtype = dtype;
    c.explicit_compute_dtype = dtype;
    c.expected_elements_per_thread = 8;
    c.effective_input_dtypes = {dtype};
    c.build_output = [dtype] {
        const auto packed = [dtype](const Expression& e) { return e.withComputeDType(dtype); };
        const Expression x = typedInput("x", dtype);
        Expression v = packed(packed(packed(x * Expression(0.25)).exp()) + Expression(1.0));  // > 1
        v = packed(packed(v.ln()).sqrt());                                                    // > 0
        v = packed(packed(packed(v.exp2()).log2()) * Expression(0.5));                        // > 0
        v = packed(packed(packed(v.exp10()).log10()).tanh());                                 // (0, 1)
        return v.withOutputDType(dtype);
    };
    return c;
}

[[nodiscard]] CensusCase makeDenseBinaryCase(std::string name,
                                             DataType lhs_dtype,
                                             DataType rhs_dtype,
                                             DataType output_dtype,
                                             const std::vector<uint64_t>& shape,
                                             bool deep) {
    CensusCase c;
    c.family = lhs_dtype == rhs_dtype && lhs_dtype == output_dtype ? "dense" : "mixed";
    c.name = std::move(name);
    c.inputs = {
        {"x", lhs_dtype, shape, std::nullopt, false, std::nullopt},
        {"y", rhs_dtype, shape, std::nullopt, false, std::nullopt},
    };
    c.output_dimensions = shape;
    c.output_dtype = output_dtype;
    c.effective_input_dtypes = {lhs_dtype, rhs_dtype};
    c.build_output = [lhs_dtype, rhs_dtype, output_dtype, deep] {
        const Expression x = typedInput("x", lhs_dtype);
        const Expression y = typedInput("y", rhs_dtype);
        return deep ? arithmeticDeep(x, y, output_dtype) : arithmeticBinary(x, y, output_dtype);
    };
    return c;
}

[[nodiscard]] CensusCase makeBroadcastCase(std::string name,
                                           DataType lhs_dtype,
                                           DataType rhs_dtype,
                                           DataType output_dtype,
                                           std::vector<uint64_t> lhs_shape,
                                           std::vector<uint64_t> rhs_shape,
                                           std::vector<uint64_t> output_shape,
                                           bool ragged,
                                           uint64_t ragged_batch_size = 0,
                                           uint64_t ragged_max_active_values = 0,
                                           uint64_t ragged_elements_per_value = 0,
                                           bool deep = false,
                                           bool force_fp32_compute = false) {
    CensusCase c;
    c.family = ragged ? "ragged_broadcast" :
               (lhs_dtype == rhs_dtype && lhs_dtype == output_dtype ? "broadcast" : "mixed_broadcast");
    c.name = std::move(name);
    c.inputs = {
        {"x", lhs_dtype, std::move(lhs_shape), std::nullopt, false, std::nullopt},
        {"y", rhs_dtype, std::move(rhs_shape), std::nullopt, false, std::nullopt},
    };
    if (ragged) {
        c.inputs.push_back(
            {"active_count", DataType::UINT32, {1}, 1, true, static_cast<uint32_t>(ragged_max_active_values)});
    }
    c.output_dimensions = std::move(output_shape);
    c.output_dtype = output_dtype;
    if (force_fp32_compute) {
        c.explicit_compute_dtype = DataType::FP32;
        const bool has_fp32_storage = lhs_dtype == DataType::FP32 || rhs_dtype == DataType::FP32 ||
                                      output_dtype == DataType::FP32;
        c.expected_elements_per_thread = has_fp32_storage ? 4u : 8u;
    }
    c.effective_input_dtypes = {lhs_dtype, rhs_dtype};
    c.build_output = [lhs_dtype,
                      rhs_dtype,
                      output_dtype,
                      ragged,
                      ragged_batch_size,
                      ragged_max_active_values,
                      ragged_elements_per_value,
                      deep,
                      force_fp32_compute] {
        const Expression x = typedInput("x", lhs_dtype);
        const Expression y = typedInput("y", rhs_dtype);
        Expression out = deep ? arithmeticDeep(x, y, output_dtype) : arithmeticBinary(x, y, output_dtype);
        if (force_fp32_compute) {
            out = out.withComputeDType(DataType::FP32);
        }
        if (ragged) {
            const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
            out = out.withRaggedRuntimeExtent(active_count,
                                              ragged_batch_size,
                                              ragged_max_active_values,
                                              ragged_elements_per_value,
                                              RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
        }
        return out;
    };
    return c;
}

[[nodiscard]] CensusCase makeRaggedValuewiseCase(std::string name,
                                                 DataType dtype,
                                                 uint64_t active_values,
                                                 uint64_t width,
                                                 bool deep) {
    const std::vector<uint64_t> shape{active_values, width};
    CensusCase c;
    c.family = "ragged";
    c.name = std::move(name);
    c.inputs = {
        {"x", dtype, shape, std::nullopt, false, std::nullopt},
        {"y", dtype, shape, std::nullopt, false, std::nullopt},
        {"active_count", DataType::UINT32, {1}, 1, true, static_cast<uint32_t>(active_values)},
    };
    c.output_dimensions = shape;
    c.output_dtype = dtype;
    c.effective_input_dtypes = {dtype, dtype};
    c.build_output = [dtype, active_values, width, deep] {
        const Expression x = typedInput("x", dtype);
        const Expression y = typedInput("y", dtype);
        const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
        Expression out = deep ? arithmeticDeep(x, y, dtype) : arithmeticBinary(x, y, dtype);
        return out.withRaggedRuntimeExtent(active_count,
                                           128,
                                           active_values,
                                           width,
                                           RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    };
    return c;
}

[[nodiscard]] CensusCase makeRaggedMixedValuewiseCase(std::string name,
                                                      DataType lhs_dtype,
                                                      DataType rhs_dtype,
                                                      DataType output_dtype,
                                                      uint64_t active_values,
                                                      uint64_t width) {
    const std::vector<uint64_t> shape{active_values, width};
    CensusCase c;
    c.family = "ragged_mixed";
    c.name = std::move(name);
    c.inputs = {
        {"x", lhs_dtype, shape, std::nullopt, false, std::nullopt},
        {"y", rhs_dtype, shape, std::nullopt, false, std::nullopt},
        {"active_count", DataType::UINT32, {1}, 1, true, static_cast<uint32_t>(active_values)},
    };
    c.output_dimensions = shape;
    c.output_dtype = output_dtype;
    c.effective_input_dtypes = {lhs_dtype, rhs_dtype};
    c.build_output = [lhs_dtype, rhs_dtype, output_dtype, active_values, width] {
        const Expression x = typedInput("x", lhs_dtype);
        const Expression y = typedInput("y", rhs_dtype);
        const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
        return arithmeticBinary(x, y, output_dtype)
            .withRaggedRuntimeExtent(active_count,
                                     128,
                                     active_values,
                                     width,
                                     RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    };
    return c;
}

[[nodiscard]] CensusCase makeRaggedFp32ComputeValuewiseCase(std::string name,
                                                            DataType input_storage_dtype,
                                                            DataType output_storage_dtype,
                                                            uint64_t active_values,
                                                            uint64_t width) {
    const std::vector<uint64_t> shape{active_values, width};
    CensusCase c;
    c.family = "ragged_fp32_compute";
    c.name = std::move(name);
    c.inputs = {
        {"x", input_storage_dtype, shape, std::nullopt, false, std::nullopt},
        {"active_count", DataType::UINT32, {1}, 1, true, static_cast<uint32_t>(active_values)},
    };
    c.output_dimensions = shape;
    c.output_dtype = output_storage_dtype;
    c.explicit_compute_dtype = DataType::FP32;
    c.expected_elements_per_thread =
        (input_storage_dtype == DataType::FP32 || output_storage_dtype == DataType::FP32) ? 4u : 8u;
    c.effective_input_dtypes = {input_storage_dtype};
    c.build_output = [input_storage_dtype, output_storage_dtype, active_values, width] {
        const Expression x = Expression::input("x", DataType::FP32, input_storage_dtype);
        const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
        const Expression fp32_valuewise = (x * x).withComputeDType(DataType::FP32).withOutputDType(output_storage_dtype);
        return fp32_valuewise.withRaggedRuntimeExtent(active_count,
                                                       128,
                                                       active_values,
                                                       width,
                                                       RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    };
    return c;
}

[[nodiscard]] CensusCase makeRaggedFp32ComputeBinaryCase(std::string name,
                                                         DataType storage_dtype,
                                                         uint64_t active_values,
                                                         uint64_t width,
                                                         bool deep) {
    const std::vector<uint64_t> shape{active_values, width};
    CensusCase c;
    c.family = "ragged_fp32_compute";
    c.name = std::move(name);
    c.inputs = {
        {"x", storage_dtype, shape, std::nullopt, false, std::nullopt},
        {"y", storage_dtype, shape, std::nullopt, false, std::nullopt},
        {"active_count", DataType::UINT32, {1}, 1, true, static_cast<uint32_t>(active_values)},
    };
    c.output_dimensions = shape;
    c.output_dtype = storage_dtype;
    c.explicit_compute_dtype = DataType::FP32;
    c.expected_elements_per_thread = storage_dtype == DataType::FP32 ? 4u : 8u;
    c.effective_input_dtypes = {storage_dtype, storage_dtype};
    c.build_output = [storage_dtype, active_values, width, deep] {
        const Expression x = Expression::input("x", DataType::FP32, storage_dtype);
        const Expression y = Expression::input("y", DataType::FP32, storage_dtype);
        const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
        Expression out = deep ? arithmeticDeep(x, y, storage_dtype) : arithmeticBinary(x, y, storage_dtype);
        out = out.withComputeDType(DataType::FP32).withOutputDType(storage_dtype);
        return out.withRaggedRuntimeExtent(active_count,
                                           128,
                                           active_values,
                                           width,
                                           RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    };
    return c;
}

[[nodiscard]] CensusCase makeIndexedInnerSpanCase(std::string name,
                                                  DataType dtype,
                                                  uint64_t rows,
                                                  uint64_t width,
                                                  uint64_t element_offset,
                                                  uint64_t source_row_stride = 0,
                                                  uint64_t inner_stride = 1) {
    if (source_row_stride == 0) source_row_stride = width * 2;
    const uint64_t required_row_elements = element_offset + (width - 1ULL) * inner_stride + 1ULL;
    if (source_row_stride < required_row_elements) {
        throw std::invalid_argument("indexed census source row stride is too small for the requested view");
    }
    const std::vector<uint64_t> source_shape{rows, source_row_stride};
    const std::vector<uint64_t> output_shape{rows, width};
    CensusCase c;
    c.family = "indexed";
    c.name = std::move(name);
    c.inputs = {
        {"x_storage", dtype, source_shape, checkedMultiply(rows, width, "indexed source touched elements"), false, std::nullopt},
        {"y", dtype, output_shape, std::nullopt, false, std::nullopt},
    };
    c.output_dimensions = output_shape;
    c.output_dtype = dtype;
    c.effective_input_dtypes = {dtype, dtype};
    c.build_output = [dtype, rows, width, element_offset, source_row_stride, inner_stride] {
        const Expression storage = typedInput("x_storage", dtype);
        const Expression y = typedInput("y", dtype);
        const Expression x = storage.stridedView({rows, width}, {source_row_stride, inner_stride}, element_offset);
        return arithmeticBinary(x, y, dtype);
    };
    return c;
}

[[nodiscard]] CensusCase makeRaggedIndexedSwiGluCase(std::string name,
                                                       DataType dtype,
                                                       uint64_t active_values,
                                                       uint64_t width) {
    const std::vector<uint64_t> source_shape{active_values, width * 2};
    const std::vector<uint64_t> output_shape{active_values, width};
    CensusCase c;
    c.family = "indexed";
    c.name = std::move(name);
    c.inputs = {
        {"x_storage", dtype, source_shape, std::nullopt, false, std::nullopt},
        {"active_count", DataType::UINT32, {1}, 1, true, static_cast<uint32_t>(active_values)},
    };
    c.output_dimensions = output_shape;
    c.output_dtype = dtype;
    c.effective_input_dtypes = {dtype, dtype};
    c.build_output = [dtype, active_values, width] {
        const Expression storage = typedInput("x_storage", dtype);
        const Expression active_count = Expression::input("active_count", DataType::UINT32, DataType::UINT32);
        const std::vector<uint64_t> half_dims{active_values, width};
        const std::vector<uint64_t> full_strides{width * 2, 1};
        const Expression value = storage.stridedView(half_dims, full_strides, 0);
        const Expression gate = storage.stridedView(half_dims, full_strides, width);
        return (value * gate.swish())
            .withRaggedRuntimeExtent(active_count,
                                     128,
                                     active_values,
                                     width,
                                     RaggedRuntimeExtentSource::DEVICE_ACTIVE_COUNT);
    };
    return c;
}

[[nodiscard]] CensusCase makeTakeAlongAxisCase(std::string name,
                                                DataType dtype,
                                                uint64_t rows,
                                                uint64_t width) {
    const std::vector<uint64_t> shape{rows, width};
    CensusCase c;
    c.family = "indexed";
    c.name = std::move(name);
    c.inputs = {
        {"values", dtype, shape, std::nullopt, false, std::nullopt},
        {"indices", DataType::UINT32, shape, std::nullopt, false, std::nullopt},
    };
    c.output_dimensions = shape;
    c.output_dtype = dtype;
    c.effective_input_dtypes = {dtype};
    c.build_output = [dtype] {
        const Expression values = typedInput("values", dtype);
        const Expression indices = Expression::input("indices", DataType::UINT32, DataType::UINT32);
        return values.takeAlongAxis(indices, 1);
    };
    return c;
}

// TAKE_ALONG_AXIS's gradient for source [source_dims], gathered along axis by indices [indices_dims]. The census
// compiles the gradient as autodiff does and times its one TakeAlongAxisBackward stage.
[[nodiscard]] CensusCase makeTakeAlongAxisBackwardCase(
    std::string name,
    DataType dtype,
    DataType index_dtype,
    const std::vector<uint64_t>& source_dims,
    const std::vector<uint64_t>& indices_dims,
    uint64_t axis,
    CensusIndexPattern index_pattern = CensusIndexPattern::Random,
    std::optional<TakeAlongAxisBackwardPath> forced_path = std::nullopt) {
    const uint64_t source_length = source_dims.at(axis);
    CensusCase c;
    c.family = "take_along_axis_backward";
    c.name = std::move(name);
    c.inputs = {
        // The forward's input. The stamped backward binds every forward input, but this gradient reads nothing of it.
        {"source", dtype, source_dims, 0, false, std::nullopt, std::nullopt, false},
        {"indices", index_dtype, indices_dims, std::nullopt, false, std::nullopt, source_length, false},
        {"dy", dtype, indices_dims, std::nullopt, false, std::nullopt, std::nullopt, true},
    };
    c.output_dimensions = source_dims;
    c.output_dtype = dtype;
    c.take_along_axis_backward =
        TakeAlongAxisBackwardCensusShape{indices_dims, axis, source_length, dtype, index_dtype, index_pattern, forced_path};
    c.build_output = [dtype, index_dtype, axis] {
        const Expression source = Expression::input("source", dtype, dtype);
        const Expression indices = Expression::input("indices", index_dtype, index_dtype);
        return source.takeAlongAxis(indices, static_cast<int64_t>(axis));
    };
    return c;
}

// An embedding_forward case. The epilogue, if any:
// - Positions: lookup * scale + positions, positions [S, D] broadcast over the batch of indices [B, S] (a token embedding
//   scaled and given its position embedding).
// - Repeated: lookup + x, the lookup [T, D] repeated over x's leading axis [R, T, D] (an output larger than the lookup).
enum class EmbeddingCensusEpilogue { None, Positions, Repeated };

[[nodiscard]] CensusCase makeEmbeddingForwardCase(std::string name,
                                                  DataType dtype,
                                                  uint64_t vocabulary,
                                                  uint64_t width,
                                                  const std::vector<uint64_t>& index_dims,
                                                  EmbeddingCensusEpilogue epilogue,
                                                  uint64_t repeats = 1) {
    const uint64_t tokens = numElements(index_dims);
    CensusCase c;
    c.family = "embedding_forward";
    c.name = std::move(name);
    c.embedding_forward = true;
    c.inputs = {
        {"indices", DataType::UINT32, index_dims, std::nullopt, false, std::nullopt, vocabulary, false},
        // A lookup reads one row a token, not the table.
        {"table", dtype, {vocabulary, width}, checkedMultiply(tokens, width, "embedding rows read"), false, std::nullopt, std::nullopt, true},
    };
    std::vector<uint64_t> output_dims = index_dims;
    output_dims.push_back(width);
    c.effective_input_dtypes = {dtype};
    if (epilogue == EmbeddingCensusEpilogue::Positions) {
        c.inputs.push_back({"positions", dtype, {index_dims.back(), width}, std::nullopt, false, std::nullopt, std::nullopt, true});
        c.effective_input_dtypes.push_back(dtype);
    } else if (epilogue == EmbeddingCensusEpilogue::Repeated) {
        std::vector<uint64_t> x_dims = {repeats};
        x_dims.insert(x_dims.end(), output_dims.begin(), output_dims.end());
        c.inputs.push_back({"x", dtype, x_dims, std::nullopt, false, std::nullopt, std::nullopt, true});
        c.effective_input_dtypes.push_back(dtype);
        output_dims = x_dims;
    }
    c.output_dimensions = output_dims;
    c.output_dtype = dtype;
    // Inputs in their storage dtype, so the lookup, its epilogue and the table share one dtype and the plan fuses them.
    c.build_output = [dtype, epilogue, width] {
        const Expression lookup =
            Expression::embeddingLookup(Expression::input("indices", DataType::UINT32, DataType::UINT32), Expression::input("table", dtype, dtype));
        switch (epilogue) {
            case EmbeddingCensusEpilogue::None:
                return lookup;
            case EmbeddingCensusEpilogue::Positions:
                return lookup * Expression(std::sqrt(static_cast<double>(width))) + Expression::input("positions", dtype, dtype);
            case EmbeddingCensusEpilogue::Repeated:
                return lookup + Expression::input("x", dtype, dtype);
        }
        throw std::runtime_error("unknown embedding census epilogue");
    };
    return c;
}

[[nodiscard]] CensusCase makeTransposeCase(std::string name,
                                           DataType input_dtype,
                                           DataType output_dtype,
                                           const std::vector<uint64_t>& shape) {
    CensusCase c;
    c.family = "transpose";
    c.name = std::move(name);
    c.inputs = {
        {"x", input_dtype, shape, std::nullopt, false, std::nullopt},
        {"y", input_dtype, shape, std::nullopt, false, std::nullopt},
    };
    c.output_dimensions = {shape[1], shape[0]};
    c.output_dtype = output_dtype;
    c.effective_input_dtypes = {input_dtype, input_dtype};
    c.build_output = [input_dtype, output_dtype] {
        const Expression x = typedInput("x", input_dtype);
        const Expression y = typedInput("y", input_dtype);
        return arithmeticBinary(x, y, output_dtype).transpose();
    };
    return c;
}

[[nodiscard]] CensusCase makeRopeCase(std::string name,
                                      DataType dtype,
                                      const std::vector<uint64_t>& shape,
                                      bool interleaved,
                                      bool with_bias,
                                      int64_t position_offset = 0,
                                      RotaryScalingKind scaling_kind = RotaryScalingKind::None,
                                      double scaling_factor = 1.0,
                                      uint64_t original_max_position_embeddings = 0) {
    CensusCase c;
    c.family = "rope";
    c.name = std::move(name);
    c.inputs = {{"x", dtype, shape, std::nullopt, false, std::nullopt}};
    c.effective_input_dtypes = {dtype};
    if (with_bias) {
        c.inputs.push_back({"b", dtype, {shape.back()}, std::nullopt, false, std::nullopt});
    }
    c.output_dimensions = shape;
    c.output_dtype = dtype;
    c.build_output = [dtype, interleaved, with_bias, position_offset, scaling_kind, scaling_factor, original_max_position_embeddings] {
        Expression x = typedInput("x", dtype);
        if (with_bias) {
            x = x + typedInput("b", dtype);
        }
        RotaryPositionEmbeddingOptions options;
        options.interleaved = interleaved;
        options.position_offset = position_offset;
        options.scaling_kind = scaling_kind;
        options.scaling_factor = scaling_factor;
        options.original_max_position_embeddings = original_max_position_embeddings;
        return x.rope(options).withOutputDType(dtype);
    };
    return c;
}

[[nodiscard]] std::vector<CensusCase> buildCases() {
    constexpr uint64_t DENSE_ROWS = 8192;
    constexpr uint64_t DENSE_COLS = 4096;
    constexpr uint64_t BCAST_ROWS = 4096;
    constexpr uint64_t BCAST_COLS = 4096;
    constexpr uint64_t PRODUCT_T = 128ULL * 819ULL;

    const std::vector<uint64_t> dense_shape{DENSE_ROWS, DENSE_COLS};
    const std::vector<uint64_t> awkward_shape{8193, 4097};
    const std::vector<uint64_t> bcast_output{BCAST_ROWS, BCAST_COLS};

    std::vector<CensusCase> cases;

    for (DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        const std::string d = dataTypeName(dtype);
        cases.push_back(makeDenseUnaryCase("dense_unary_" + d, dtype, dense_shape));
        cases.push_back(makeDenseBinaryCase("dense_binary_" + d, dtype, dtype, dtype, dense_shape, false));
        cases.push_back(makeDenseBinaryCase("dense_deep_" + d, dtype, dtype, dtype, dense_shape, true));
    }
    cases.push_back(makeDenseTranscendentalCase("dense_transcendental_fp16_compute", DataType::FP16, dense_shape));
    cases.push_back(makeDenseTranscendentalCase("dense_transcendental_bf16_compute", DataType::BF16, dense_shape));
    cases.push_back(makeDenseBinaryCase("dense_tail_bf16", DataType::BF16, DataType::BF16, DataType::BF16, awkward_shape, false));
    cases.push_back(makeDenseBinaryCase("dense_tail_fp32", DataType::FP32, DataType::FP32, DataType::FP32, awkward_shape, false));

    cases.push_back(makeDenseBinaryCase("mixed_bf16_bf16_to_fp32", DataType::BF16, DataType::BF16, DataType::FP32, dense_shape, false));
    cases.push_back(makeDenseBinaryCase("mixed_fp32_fp32_to_bf16", DataType::FP32, DataType::FP32, DataType::BF16, dense_shape, false));
    cases.push_back(makeDenseBinaryCase("mixed_bf16_fp32_to_fp32", DataType::BF16, DataType::FP32, DataType::FP32, dense_shape, false));
    cases.push_back(makeDenseBinaryCase("mixed_fp32_bf16_to_bf16", DataType::FP32, DataType::BF16, DataType::BF16, dense_shape, false));

    for (DataType dtype : {DataType::BF16, DataType::FP16, DataType::FP32}) {
        const std::string d = dataTypeName(dtype);
        cases.push_back(makeBroadcastCase("broadcast_row_" + d,
                                          dtype,
                                          dtype,
                                          dtype,
                                          bcast_output,
                                          {1, BCAST_COLS},
                                          bcast_output,
                                          false));
        cases.push_back(makeBroadcastCase("broadcast_column_" + d,
                                          dtype,
                                          dtype,
                                          dtype,
                                          bcast_output,
                                          {BCAST_ROWS, 1},
                                          bcast_output,
                                          false));
        cases.push_back(makeBroadcastCase("broadcast_outer_" + d,
                                          dtype,
                                          dtype,
                                          dtype,
                                          {BCAST_ROWS, 1},
                                          {1, BCAST_COLS},
                                          bcast_output,
                                          false));
        cases.push_back(makeBroadcastCase("broadcast_scalar_tensor_" + d,
                                          dtype,
                                          dtype,
                                          dtype,
                                          bcast_output,
                                          {1, 1},
                                          bcast_output,
                                          false));
    }
    cases.push_back(makeBroadcastCase("mixed_broadcast_row_bf16_to_fp32",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::FP32,
                                      bcast_output,
                                      {1, BCAST_COLS},
                                      bcast_output,
                                      false));
    cases.push_back(makeBroadcastCase("mixed_broadcast_row_bf16_fp32_to_fp32",
                                      DataType::BF16,
                                      DataType::FP32,
                                      DataType::FP32,
                                      bcast_output,
                                      {1, BCAST_COLS},
                                      bcast_output,
                                      false));

    // Product-transformer exact T scale and the channel widths called out in the
    // handoff.  These are packed runtime-extent valuewise kernels, not padded
    // ragged storage.
    for (uint64_t width : {80ULL, 128ULL, 256ULL, 384ULL, 512ULL}) {
        cases.push_back(makeRaggedValuewiseCase(
            "ragged_product_bf16_t104832_w" + std::to_string(width), DataType::BF16, PRODUCT_T, width, false));
    }
    cases.push_back(makeRaggedValuewiseCase("ragged_product_bf16_deep_t104832_w128", DataType::BF16, PRODUCT_T, 128, true));
    cases.push_back(makeRaggedValuewiseCase("ragged_small_bf16_t512_w128", DataType::BF16, 512, 128, false));
    cases.push_back(makeRaggedValuewiseCase("ragged_medium_bf16_t8192_w128", DataType::BF16, 8192, 128, false));
    cases.push_back(makeRaggedValuewiseCase("ragged_awkward_bf16_t16385_w127", DataType::BF16, 16385, 127, false));
    cases.push_back(makeRaggedValuewiseCase("ragged_product_fp16_t104832_w128", DataType::FP16, PRODUCT_T, 128, false));
    cases.push_back(makeRaggedValuewiseCase("ragged_product_fp32_t104832_w128", DataType::FP32, PRODUCT_T, 128, false));
    cases.push_back(makeRaggedValuewiseCase("ragged_medium_fp32_t8192_w96", DataType::FP32, 8192, 96, false));
    cases.push_back(makeRaggedValuewiseCase("ragged_awkward_fp32_t16385_w127", DataType::FP32, 16385, 127, false));
    cases.push_back(makeRaggedMixedValuewiseCase("ragged_mixed_bf16_bf16_to_fp32_t104832_w128",
                                                  DataType::BF16,
                                                  DataType::BF16,
                                                  DataType::FP32,
                                                  PRODUCT_T,
                                                  128));
    cases.push_back(makeRaggedMixedValuewiseCase("ragged_mixed_bf16_fp32_to_fp32_t104832_w128",
                                                  DataType::BF16,
                                                  DataType::FP32,
                                                  DataType::FP32,
                                                  PRODUCT_T,
                                                  128));
    cases.push_back(makeRaggedMixedValuewiseCase("ragged_mixed_bf16_fp32_to_fp32_t8192_w96",
                                                  DataType::BF16,
                                                  DataType::FP32,
                                                  DataType::FP32,
                                                  8192,
                                                  96));
    cases.push_back(makeRaggedMixedValuewiseCase("ragged_mixed_fp32_bf16_to_bf16_t8192_w96",
                                                  DataType::FP32,
                                                  DataType::BF16,
                                                  DataType::BF16,
                                                  8192,
                                                  96));
    cases.push_back(makeRaggedMixedValuewiseCase("ragged_mixed_bf16_fp32_to_fp32_t512_w64",
                                                  DataType::BF16,
                                                  DataType::FP32,
                                                  DataType::FP32,
                                                  512,
                                                  64));
    cases.push_back(makeRaggedMixedValuewiseCase("ragged_mixed_bf16_fp32_to_fp32_t16385_w127",
                                                  DataType::BF16,
                                                  DataType::FP32,
                                                  DataType::FP32,
                                                  16385,
                                                  127));

    // Benchmark the storage-driven packet rule of FP32 compute directly.
    // Low-precision storage on both sides must remain vector8 even though every
    // lane computes in FP32.  Any actual FP32 storage boundary is vector4 so no
    // tensor exceeds one naturally aligned 16-byte transaction per thread on
    // either sm89 or sm120.
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_bf16_to_bf16_t104832_w128", DataType::BF16, DataType::BF16, PRODUCT_T, 128));
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_fp16_to_fp16_t104832_w128", DataType::FP16, DataType::FP16, PRODUCT_T, 128));
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_bf16_to_fp32_t104832_w128", DataType::BF16, DataType::FP32, PRODUCT_T, 128));
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_fp16_to_fp32_t104832_w128", DataType::FP16, DataType::FP32, PRODUCT_T, 128));
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_fp32_to_bf16_t104832_w128", DataType::FP32, DataType::BF16, PRODUCT_T, 128));
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_fp32_to_fp16_t104832_w128", DataType::FP32, DataType::FP16, PRODUCT_T, 128));

    // Product-scale two-input and deeper expressions make sure vector8 remains
    // worthwhile when FP32 arithmetic/register pressure is closer to the real
    // transformer post-op workloads than the unary square probe.
    cases.push_back(makeRaggedFp32ComputeBinaryCase(
        "ragged_fp32_compute_binary_bf16_t104832_w128", DataType::BF16, PRODUCT_T, 128, false));
    cases.push_back(makeRaggedFp32ComputeBinaryCase(
        "ragged_fp32_compute_binary_fp16_t104832_w128", DataType::FP16, PRODUCT_T, 128, false));
    cases.push_back(makeRaggedFp32ComputeBinaryCase(
        "ragged_fp32_compute_deep_bf16_t104832_w128", DataType::BF16, PRODUCT_T, 128, true));
    cases.push_back(makeRaggedFp32ComputeBinaryCase(
        "ragged_fp32_compute_deep_fp16_t104832_w128", DataType::FP16, PRODUCT_T, 128, true));

    // Scale/tail controls cover both sides of the 16-byte storage rule.  The
    // partial case has a flattened active length that is not divisible by either
    // vector8 or vector4, so it exercises the safe final packet.
    for (uint64_t active_values : {8192ULL, 512ULL}) {
        const std::string t = std::to_string(active_values);
        cases.push_back(makeRaggedFp32ComputeValuewiseCase(
            "ragged_fp32_compute_bf16_to_bf16_t" + t + "_w128", DataType::BF16, DataType::BF16, active_values, 128));
        cases.push_back(makeRaggedFp32ComputeValuewiseCase(
            "ragged_fp32_compute_bf16_to_fp32_t" + t + "_w128", DataType::BF16, DataType::FP32, active_values, 128));
        cases.push_back(makeRaggedFp32ComputeValuewiseCase(
            "ragged_fp32_compute_fp32_to_bf16_t" + t + "_w128", DataType::FP32, DataType::BF16, active_values, 128));
    }
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_bf16_to_bf16_t16385_w127_partial", DataType::BF16, DataType::BF16, 16385, 127));
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_bf16_to_fp32_t16385_w127_partial", DataType::BF16, DataType::FP32, 16385, 127));
    cases.push_back(makeRaggedFp32ComputeValuewiseCase(
        "ragged_fp32_compute_fp32_to_bf16_t16385_w127_partial", DataType::FP32, DataType::BF16, 16385, 127));

    // The same storage/compute split also matters for aligned ragged broadcasts:
    // the bias mapping is structural, but packet ownership still follows the
    // physical tensor storage rather than the FP32 arithmetic precision.
    cases.push_back(makeBroadcastCase("ragged_broadcast_fp32_compute_bf16_t104832_w128",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {PRODUCT_T, 128},
                                      {1, 128},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128,
                                      false,
                                      true));
    cases.push_back(makeBroadcastCase("ragged_broadcast_fp32_compute_fp16_t104832_w128",
                                      DataType::FP16,
                                      DataType::FP16,
                                      DataType::FP16,
                                      {PRODUCT_T, 128},
                                      {1, 128},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128,
                                      false,
                                      true));
    cases.push_back(makeBroadcastCase("ragged_broadcast_fp32_compute_bf16_t8192_w128",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {8192, 128},
                                      {1, 128},
                                      {8192, 128},
                                      true,
                                      128,
                                      8192,
                                      128,
                                      false,
                                      true));

    // Ragged channel/scalar broadcasts.  The first operand is the packed value;
    // the second is broadcast over the trailing width.
    for (uint64_t width : {80ULL, 128ULL, 256ULL, 384ULL, 512ULL}) {
        cases.push_back(makeBroadcastCase("ragged_broadcast_product_bf16_t104832_w" + std::to_string(width),
                                          DataType::BF16,
                                          DataType::BF16,
                                          DataType::BF16,
                                          {PRODUCT_T, width},
                                          {1, width},
                                          {PRODUCT_T, width},
                                          true,
                                          128,
                                          PRODUCT_T,
                                          width));
    }

    // Non-transformer ragged-broadcast coverage.  Keep these separate from the
    // product-shape sweep so the census proves that the packet rule generalizes
    // across active-value counts and does not merely fit transformer widths.
    //
    // Medium-T aligned widths exercise every important packet-friendly width,
    // including boundaries around the transformer's W=80 and W=128 cases.
    for (uint64_t width : {8ULL, 24ULL, 64ULL, 80ULL, 96ULL, 128ULL, 192ULL}) {
        cases.push_back(makeBroadcastCase("ragged_broadcast_medium_aligned_bf16_t8192_w" + std::to_string(width),
                                          DataType::BF16,
                                          DataType::BF16,
                                          DataType::BF16,
                                          {8192, width},
                                          {1, width},
                                          {8192, width},
                                          true,
                                          128,
                                          8192,
                                          width));
    }

    // Small-T cases are intentionally latency-sensitive and use a few very
    // different packet-aligned widths.
    for (uint64_t width : {8ULL, 64ULL, 128ULL}) {
        cases.push_back(makeBroadcastCase("ragged_broadcast_small_aligned_bf16_t512_w" + std::to_string(width),
                                          DataType::BF16,
                                          DataType::BF16,
                                          DataType::BF16,
                                          {512, width},
                                          {1, width},
                                          {512, width},
                                          true,
                                          128,
                                          512,
                                          width));
    }

    // An odd active-value count makes sure packet eligibility is independent of
    // T divisibility as long as each ragged value itself is packet aligned.
    for (uint64_t width : {24ULL, 96ULL, 192ULL}) {
        cases.push_back(makeBroadcastCase("ragged_broadcast_odd_t_aligned_bf16_t16385_w" + std::to_string(width),
                                          DataType::BF16,
                                          DataType::BF16,
                                          DataType::BF16,
                                          {16385, width},
                                          {1, width},
                                          {16385, width},
                                          true,
                                          128,
                                          16385,
                                          width));
    }

    // These widths deliberately do not fit an 8-scalar packet.  T=8192 is a
    // multiple of 8, so the *whole tensor* element count is nevertheless
    // divisible by 8.  They prove dispatch rejects packetization because an
    // 8-wide packet can cross a ragged-row/broadcast-cycle boundary, rather
    // than accepting it based on total-numel divisibility.
    for (uint64_t width : {7ULL, 15ULL, 79ULL, 81ULL, 127ULL, 129ULL}) {
        cases.push_back(makeBroadcastCase("ragged_broadcast_total8_row_awkward_bf16_t8192_w" + std::to_string(width),
                                          DataType::BF16,
                                          DataType::BF16,
                                          DataType::BF16,
                                          {8192, width},
                                          {1, width},
                                          {8192, width},
                                          true,
                                          128,
                                          8192,
                                          width));
    }

    // Scalar-broadcast controls at non-transformer scales verify that loading a
    // scalar once per packet remains profitable for small, medium, and odd-T
    // ragged extents.
    cases.push_back(makeBroadcastCase("ragged_broadcast_scalar_bf16_t512_w64",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {512, 64},
                                      {1, 1},
                                      {512, 64},
                                      true,
                                      128,
                                      512,
                                      64));
    cases.push_back(makeBroadcastCase("ragged_broadcast_scalar_bf16_t8192_w96",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {8192, 96},
                                      {1, 1},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_broadcast_scalar_bf16_t16385_w192",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {16385, 192},
                                      {1, 1},
                                      {16385, 192},
                                      true,
                                      128,
                                      16385,
                                      192));

    // Additional broadcast patterns exercise per-row scalar reuse and a pair of
    // broadcast operands, rather than only [T,W] + [1,W] channel broadcast.
    cases.push_back(makeBroadcastCase("ragged_broadcast_column_bf16_t8192_w96",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {8192, 96},
                                      {8192, 1},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_broadcast_outer_bf16_t8192_w96",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {8192, 1},
                                      {1, 96},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));

    // Representative FP16 non-transformer cases make sure the shared
    // half2/bfloat162 wide implementation behaves consistently outside BF16.
    cases.push_back(makeBroadcastCase("ragged_broadcast_medium_aligned_fp16_t8192_w96",
                                      DataType::FP16,
                                      DataType::FP16,
                                      DataType::FP16,
                                      {8192, 96},
                                      {1, 96},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_broadcast_scalar_fp16_t8192_w96",
                                      DataType::FP16,
                                      DataType::FP16,
                                      DataType::FP16,
                                      {8192, 96},
                                      {1, 1},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_broadcast_total8_row_awkward_fp16_t8192_w127",
                                      DataType::FP16,
                                      DataType::FP16,
                                      DataType::FP16,
                                      {8192, 127},
                                      {1, 127},
                                      {8192, 127},
                                      true,
                                      128,
                                      8192,
                                      127));
    cases.push_back(makeBroadcastCase("ragged_broadcast_scalar_bf16_t104832_w128",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {PRODUCT_T, 128},
                                      {1, 1},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128));
    cases.push_back(makeBroadcastCase("ragged_broadcast_deep_bf16_t104832_w128",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {PRODUCT_T, 128},
                                      {1, 128},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128,
                                      true));
    cases.push_back(makeBroadcastCase("ragged_broadcast_product_fp16_t104832_w128",
                                      DataType::FP16,
                                      DataType::FP16,
                                      DataType::FP16,
                                      {PRODUCT_T, 128},
                                      {1, 128},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128));
    cases.push_back(makeBroadcastCase("ragged_broadcast_product_fp32_t104832_w128",
                                      DataType::FP32,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {PRODUCT_T, 128},
                                      {1, 128},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128));
    cases.push_back(makeBroadcastCase("ragged_broadcast_scalar_fp32_t104832_w128",
                                      DataType::FP32,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {PRODUCT_T, 128},
                                      {1, 1},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128));
    cases.push_back(makeBroadcastCase("ragged_broadcast_medium_fp32_t8192_w96",
                                      DataType::FP32,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {8192, 96},
                                      {1, 96},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_broadcast_awkward_fp32_t8192_w127",
                                      DataType::FP32,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {8192, 127},
                                      {1, 127},
                                      {8192, 127},
                                      true,
                                      128,
                                      8192,
                                      127));
    cases.push_back(makeBroadcastCase("ragged_broadcast_awkward_bf16_t16385_w127",
                                      DataType::BF16,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {16385, 127},
                                      {1, 127},
                                      {16385, 127},
                                      true,
                                      128,
                                      16385,
                                      127));
    cases.push_back(makeBroadcastCase("ragged_mixed_broadcast_bf16_fp32_to_fp32_t104832_w128",
                                      DataType::BF16,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {PRODUCT_T, 128},
                                      {1, 128},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128));
    for (uint64_t width : {80ULL, 256ULL}) {
        cases.push_back(makeBroadcastCase("ragged_mixed_broadcast_bf16_fp32_to_fp32_t104832_w" + std::to_string(width),
                                          DataType::BF16,
                                          DataType::FP32,
                                          DataType::FP32,
                                          {PRODUCT_T, width},
                                          {1, width},
                                          {PRODUCT_T, width},
                                          true,
                                          128,
                                          PRODUCT_T,
                                          width));
    }
    cases.push_back(makeBroadcastCase("ragged_mixed_broadcast_fp32_bf16_to_fp32_t104832_w128",
                                      DataType::FP32,
                                      DataType::BF16,
                                      DataType::FP32,
                                      {PRODUCT_T, 128},
                                      {1, 128},
                                      {PRODUCT_T, 128},
                                      true,
                                      128,
                                      PRODUCT_T,
                                      128));
    cases.push_back(makeBroadcastCase("ragged_mixed_broadcast_fp32_bf16_to_bf16_t8192_w96",
                                      DataType::FP32,
                                      DataType::BF16,
                                      DataType::BF16,
                                      {8192, 96},
                                      {1, 96},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_mixed_broadcast_scalar_fp32_t8192_w96",
                                      DataType::BF16,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {8192, 96},
                                      {1, 1},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_mixed_broadcast_medium_bf16_fp32_to_fp32_t8192_w96",
                                      DataType::BF16,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {8192, 96},
                                      {1, 96},
                                      {8192, 96},
                                      true,
                                      128,
                                      8192,
                                      96));
    cases.push_back(makeBroadcastCase("ragged_mixed_broadcast_awkward_bf16_fp32_to_fp32_t8192_w127",
                                      DataType::BF16,
                                      DataType::FP32,
                                      DataType::FP32,
                                      {8192, 127},
                                      {1, 127},
                                      {8192, 127},
                                      true,
                                      128,
                                      8192,
                                      127));

    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_contiguous_bf16_t104832_w80", DataType::BF16, PRODUCT_T, 80, 0));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_contiguous_bf16_t104832_w128", DataType::BF16, PRODUCT_T, 128, 0));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_contiguous_bf16_second_half_t104832_w128", DataType::BF16, PRODUCT_T, 128, 128));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_contiguous_bf16_t104832_w256", DataType::BF16, PRODUCT_T, 256, 0));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_contiguous_fp16_t104832_w128", DataType::FP16, PRODUCT_T, 128, 0));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_contiguous_fp32_t104832_w128", DataType::FP32, PRODUCT_T, 128, 0));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_contiguous_bf16_t8192_w96", DataType::BF16, 8192, 96, 0));

    // Deliberate fallbacks: the packet fast path requires a packet-aligned view
    // origin, a packet-aligned row cycle, and a unit-stride contiguous inner run.
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_misaligned_offset_bf16_t104832_w128", DataType::BF16, PRODUCT_T, 128, 1));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_awkward_width_bf16_t8192_w127", DataType::BF16, 8192, 127, 0));
    cases.push_back(makeIndexedInnerSpanCase("indexed_inner_stride2_bf16_t8192_w64", DataType::BF16, 8192, 64, 0, 128, 2));
    cases.push_back(makeIndexedInnerSpanCase("indexed_outer_stride_misaligned_bf16_t8192_w128", DataType::BF16, 8192, 128, 0, 257, 1));

    // Exact forward-strided-view pattern used by the ragged transformer SwiGLU.
    cases.push_back(makeRaggedIndexedSwiGluCase("indexed_ragged_swiglu_bf16_t104832_w128", DataType::BF16, PRODUCT_T, 128));
    cases.push_back(makeRaggedIndexedSwiGluCase("indexed_ragged_swiglu_fp16_t104832_w128", DataType::FP16, PRODUCT_T, 128));
    cases.push_back(makeRaggedIndexedSwiGluCase("indexed_ragged_swiglu_bf16_t8192_w96", DataType::BF16, 8192, 96));

    // Runtime-data-dependent gather control. This should remain scalar/indexed.
    cases.push_back(makeTakeAlongAxisCase("indexed_take_along_axis_bf16_t8192_w128", DataType::BF16, 8192, 128));

    // TAKE_ALONG_AXIS's gradient: its own stage and kernel, not a fused one. The kernel has three paths
    // (TakeAlongAxisBackwardKernel.h): Compare, where a fiber costs K x J, for short index axes; FiberWalk, where it
    // costs K + J, for long ones; and BlockSums, the walk with a block's fibers summed in its shared memory. The
    // first rows are shapes from models, on the path the kernel chooses; the forced rows time the paths on one
    // shape, to set the bounds of that choice.
    {
        const DataType bf16 = DataType::BF16;
        const DataType fp32 = DataType::FP32;
        const DataType u32 = DataType::UINT32;
        const DataType u64 = DataType::UINT64;
        const CensusIndexPattern random = CensusIndexPattern::Random;
        const CensusIndexPattern distinct = CensusIndexPattern::DistinctPerFiber;
        const CensusIndexPattern shared = CensusIndexPattern::DistinctSharedAcrossInner;
        // A loss picking each token's label logit: J = 1 over a vocabulary (the second an odd one).
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_label_pick_bf16_t4096_v32000", bf16, u32, {4096, 32000}, {4096, 1}, 1));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_label_pick_bf16_t4096_v50257", bf16, u32, {4096, 50257}, {4096, 1}, 1));
        // A mixture-of-experts router gathering its top-k scores, at the product token count.
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_moe_top2_fp32_t104832_e64", fp32, u32, {PRODUCT_T, 64}, {PRODUCT_T, 2}, 1, distinct));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_moe_top8_fp32_t104832_e64", fp32, u32, {PRODUCT_T, 64}, {PRODUCT_T, 8}, 1, distinct));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_moe_top8_fp32_t104832_e64_u64", fp32, u64, {PRODUCT_T, 64}, {PRODUCT_T, 8}, 1, distinct));
        // Along the sequence of [B, S, H] (inner = H): last-token pooling; keeping 64 whole tokens of 819; and the same
        // shape with every element's index drawn independently (the walk's scattered stores, and some repeats).
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_last_token_bf16_b128_s819_h512", bf16, u32, {128, 819, 512}, {128, 1, 512}, 1));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_token_select_bf16_b128_s819_h512_k64", bf16, u32, {128, 819, 512}, {128, 64, 512}, 1, shared));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_token_select_random_bf16_b128_s819_h512_k64", bf16, u32, {128, 819, 512}, {128, 64, 512}, 1, random));
        // Long index axes on the last axis, J = K: a gather by a whole permutation of each row (an argsort), and J
        // independent draws (about a third of the entries repeat an element).
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_permutation_fp32_t8192_w256", fp32, u32, {8192, 256}, {8192, 256}, 1, distinct));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_permutation_fp32_t8192_w1024", fp32, u32, {8192, 1024}, {8192, 1024}, 1, distinct));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_permutation_bf16_t8192_w1024", bf16, u32, {8192, 1024}, {8192, 1024}, 1, distinct));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_random_fp32_t8192_w256", fp32, u32, {8192, 256}, {8192, 256}, 1, random));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_random_fp32_t8192_w1024", fp32, u32, {8192, 1024}, {8192, 1024}, 1, random));
        cases.push_back(makeTakeAlongAxisBackwardCase(
            "take_along_axis_bw_random_bf16_t8192_w1024", bf16, u32, {8192, 1024}, {8192, 1024}, 1, random));

        // The paths on one shape. [T, K] gathered by J indices on the last axis, and [B, K, 512] along the middle
        // axis: around the choice's bounds (J 4, K 64, K x J 512, 2^16 to 2^20 result elements) and well inside them,
        // with distinct indices; [8192, 1024] by 64, 256 and 1024, whose differences are the cost of a step; fibers of
        // 2048 and 4096 elements, where a BlockSums block owns 6 and 3, on results of 2^22 and 2^23 elements and one
        // of 2^25; then a BF16 result's repeats, which the walk sums in its scratch: independent draws, every entry
        // naming one element, and more indices than source elements.
        // The middle-axis shapes: each fiber its own indices, and the same shape with every inner position of an
        // outer position sharing them (whole tokens selected: the walk's best case); fibers of 256, a line of which
        // fits a block whole, on a result of 2^20 elements, one inside the device's cache and one past it; fibers
        // of 819, in 3 tiles for a BF16 result and 2 for an FP32 one; fibers of 2048 and 4096, in 6 and 11 tiles,
        // by 64 indices and by 1024, where a launch in tiles walks every entry once a tile; fibers of 8192, in 22
        // tiles, and of 12288, in 32, by 64 indices and by 256 and 1024; and an inner shorter than a line of BF16:
        // 16, 8, 4 and 2 by fibers of 256, and 24 by 819, whose blocks split it 8 fibers a block.
        // And on the last axis, fibers past 4096: 6144 (2 a block), 8192 and 12288 (1 a block), by 64 indices and by
        // 1024, which the kernel does not choose BlockSums for at one fiber a block; [4096, 12288] has four times
        // the fibers, which a launch of one-fiber blocks pays for and the walk does not. And [8160, 1024] by 1024:
        // [8192, 1024] less 32 fibers, 680 blocks where that is 683 (see FusedKernelCensus.md).
        struct Calibration {
            const char* name;
            DataType dtype;
            std::vector<uint64_t> source_dims;
            uint64_t index_count;
            CensusIndexPattern pattern;
        };
        const std::vector<Calibration> calibrations = {
            {"fp32_t104832_k64_j8", fp32, {PRODUCT_T, 64}, 8, distinct},
            {"fp32_t65536_k64_j32", fp32, {65536, 64}, 32, distinct},
            {"fp32_t32768_k128_j4", fp32, {32768, 128}, 4, distinct},
            {"fp32_t32768_k128_j8", fp32, {32768, 128}, 8, distinct},
            {"fp32_t32768_k128_j32", fp32, {32768, 128}, 32, distinct},
            {"fp32_t8192_k512_j8", fp32, {8192, 512}, 8, distinct},
            {"fp32_t8192_k512_j32", fp32, {8192, 512}, 32, distinct},
            {"fp32_t1024_k4096_j8", fp32, {1024, 4096}, 8, distinct},
            {"fp32_t256_k256_j64", fp32, {256, 256}, 64, distinct},
            {"fp32_t1024_k256_j64", fp32, {1024, 256}, 64, distinct},
            {"fp32_t4096_k256_j64", fp32, {4096, 256}, 64, distinct},
            {"fp32_t16384_k64_j8", fp32, {16384, 64}, 8, distinct},
            {"fp32_t4096_k64_j8", fp32, {4096, 64}, 8, distinct},
            {"fp32_t1024_k64_j8", fp32, {1024, 64}, 8, distinct},
            {"fp32_t512_k128_j4", fp32, {512, 128}, 4, distinct},
            {"fp32_t8192_k1024_j64", fp32, {8192, 1024}, 64, distinct},
            {"fp32_t8192_k1024_j256", fp32, {8192, 1024}, 256, distinct},
            {"fp32_t8192_k1024_j1024", fp32, {8192, 1024}, 1024, distinct},
            {"fp32_t16384_k2048_j256", fp32, {16384, 2048}, 256, distinct},
            {"fp32_t4096_k2048_j512", fp32, {4096, 2048}, 512, distinct},
            {"fp32_t2048_k4096_j512", fp32, {2048, 4096}, 512, distinct},
            {"fp32_t2048_k6144_j64", fp32, {2048, 6144}, 64, distinct},
            {"fp32_t2048_k6144_j1024", fp32, {2048, 6144}, 1024, distinct},
            {"fp32_t1024_k8192_j64", fp32, {1024, 8192}, 64, distinct},
            {"fp32_t1024_k12288_j64", fp32, {1024, 12288}, 64, distinct},
            {"fp32_t1024_k8192_j1024", fp32, {1024, 8192}, 1024, distinct},
            {"fp32_t1024_k12288_j1024", fp32, {1024, 12288}, 1024, distinct},
            {"fp32_t4096_k12288_j1024", fp32, {4096, 12288}, 1024, distinct},
            {"fp32_t8160_k1024_j1024", fp32, {8160, 1024}, 1024, distinct},
            {"bf16_b64_k256_h512_j8", bf16, {64, 256, 512}, 8, distinct},
            {"bf16_b64_k256_h512_j32", bf16, {64, 256, 512}, 32, distinct},
            {"bf16_b64_k256_h512_j32_shared", bf16, {64, 256, 512}, 32, shared},
            {"bf16_b8_k256_h512_j32", bf16, {8, 256, 512}, 32, distinct},
            {"bf16_b512_k256_h512_j32", bf16, {512, 256, 512}, 32, distinct},
            {"bf16_b128_k819_h512_j64", bf16, {128, 819, 512}, 64, distinct},
            {"bf16_b128_k819_h512_j64_shared", bf16, {128, 819, 512}, 64, shared},
            {"fp32_b64_k819_h512_j64", fp32, {64, 819, 512}, 64, distinct},
            {"bf16_b32_k2048_h512_j64", bf16, {32, 2048, 512}, 64, distinct},
            {"bf16_b32_k2048_h512_j64_shared", bf16, {32, 2048, 512}, 64, shared},
            {"bf16_b16_k4096_h512_j64", bf16, {16, 4096, 512}, 64, distinct},
            {"bf16_b32_k2048_h512_j1024", bf16, {32, 2048, 512}, 1024, distinct},
            {"bf16_b32_k2048_h512_j1024_shared", bf16, {32, 2048, 512}, 1024, shared},
            {"bf16_b16_k4096_h512_j1024", bf16, {16, 4096, 512}, 1024, distinct},
            {"bf16_b16_k4096_h512_j1024_shared", bf16, {16, 4096, 512}, 1024, shared},
            {"bf16_b8_k8192_h512_j64", bf16, {8, 8192, 512}, 64, distinct},
            {"bf16_b4_k12288_h512_j64", bf16, {4, 12288, 512}, 64, distinct},
            {"bf16_b8_k8192_h512_j256", bf16, {8, 8192, 512}, 256, distinct},
            {"bf16_b8_k8192_h512_j1024", bf16, {8, 8192, 512}, 1024, distinct},
            {"bf16_b8_k8192_h512_j1024_shared", bf16, {8, 8192, 512}, 1024, shared},
            {"bf16_b4_k12288_h512_j1024_shared", bf16, {4, 12288, 512}, 1024, shared},
            {"bf16_b2048_k256_h16_j32", bf16, {2048, 256, 16}, 32, distinct},
            {"bf16_b4096_k256_h8_j32", bf16, {4096, 256, 8}, 32, distinct},
            {"bf16_b1024_k819_h24_j64", bf16, {1024, 819, 24}, 64, distinct},
            {"bf16_b8192_k256_h4_j32", bf16, {8192, 256, 4}, 32, distinct},
            {"bf16_b16384_k256_h2_j32", bf16, {16384, 256, 2}, 32, distinct},
            {"bf16_t8192_k1024_j1024_random", bf16, {8192, 1024}, 1024, random},
            {"bf16_t8192_k1024_j1024_one_element", bf16, {8192, 1024}, 1024, CensusIndexPattern::OneElement},
            {"bf16_t8192_k256_j256_one_element", bf16, {8192, 256}, 256, CensusIndexPattern::OneElement},
            {"bf16_t8192_k256_j1024_random", bf16, {8192, 256}, 1024, random},
        };
        for (const Calibration& calibration : calibrations) {
            std::vector<uint64_t> indices_dims = calibration.source_dims;
            indices_dims[1] = calibration.index_count;
            const std::string base = std::string("take_along_axis_bw_both_") + calibration.name;
            cases.push_back(makeTakeAlongAxisBackwardCase(base + "_compare", calibration.dtype, u32, calibration.source_dims,
                                                          indices_dims, 1, calibration.pattern, TakeAlongAxisBackwardPath::Compare));
            cases.push_back(makeTakeAlongAxisBackwardCase(base + "_walk", calibration.dtype, u32, calibration.source_dims,
                                                          indices_dims, 1, calibration.pattern, TakeAlongAxisBackwardPath::FiberWalk));
            cases.push_back(makeTakeAlongAxisBackwardCase(base + "_block", calibration.dtype, u32, calibration.source_dims,
                                                          indices_dims, 1, calibration.pattern, TakeAlongAxisBackwardPath::BlockSums));
        }
    }

    cases.push_back(makeTransposeCase("transpose_dense_bf16", DataType::BF16, DataType::BF16, dense_shape));
    cases.push_back(makeTransposeCase("transpose_dense_fp32", DataType::FP32, DataType::FP32, dense_shape));
    cases.push_back(makeTransposeCase("transpose_mixed_bf16_to_fp32", DataType::BF16, DataType::FP32, dense_shape));

    // RoPE ([B, H, S, D] = [4, 32, 2048, 128]): index-aware broadcast launch, transcendental-heavy.
    {
        const std::vector<uint64_t> rope_shape{4, 32, 2048, 128};
        cases.push_back(makeRopeCase("rope_half_bf16_b4_h32_s2048_d128", DataType::BF16, rope_shape, false, false));
        cases.push_back(makeRopeCase("rope_interleaved_bf16_b4_h32_s2048_d128", DataType::BF16, rope_shape, true, false));
        cases.push_back(makeRopeCase("rope_half_bias_bf16_b4_h32_s2048_d128", DataType::BF16, rope_shape, false, true));
        cases.push_back(makeRopeCase("rope_half_fp32_b4_h32_s2048_d128", DataType::FP32, rope_shape, false, false));
        // Long-context positions (offset + [0, 2048)): the highest-frequency pairs have angles
        // past ~1e5 rad, where an accurate sincosf of the raw angle leaves its fast path.
        cases.push_back(makeRopeCase("rope_half_bf16_b4_h32_s2048_d128_pos128k", DataType::BF16, rope_shape, false, false, 129024));
        cases.push_back(makeRopeCase("rope_half_bf16_b4_h32_s2048_d128_pos1m", DataType::BF16, rope_shape, false, false, 1046528));
        cases.push_back(makeRopeCase("rope_half_fp32_b4_h32_s2048_d128_pos128k", DataType::FP32, rope_shape, false, false, 129024));
        // DynamicNTK: here the sequence length is static, so the scaled base is folded into an
        // emit-time frequency table like the other kinds. (Kernels with a runtime effective length
        // build the frequency in float-float instead; that path measured 1.54 vs 1.60 TB/s bf16.)
        cases.push_back(makeRopeCase("rope_half_ntk_bf16_b4_h32_s2048_d128_pos128k",
                                     DataType::BF16,
                                     rope_shape,
                                     false,
                                     false,
                                     129024,
                                     RotaryScalingKind::DynamicNTK,
                                     2.0,
                                     4096));
        cases.push_back(makeRopeCase("rope_half_ntk_fp32_b4_h32_s2048_d128_pos128k",
                                     DataType::FP32,
                                     rope_shape,
                                     false,
                                     false,
                                     129024,
                                     RotaryScalingKind::DynamicNTK,
                                     2.0,
                                     4096));
    }

    // FP8 storage (default FP32 compute). Kept in their own family so the
    // existing family baselines stay comparable.
    {
        std::vector<CensusCase> fp8_cases;
        for (DataType dtype : {DataType::FP8_E4M3, DataType::FP8_E5M2}) {
            const std::string d = dataTypeName(dtype);
            fp8_cases.push_back(makeDenseUnaryCase("dense_unary_" + d, dtype, dense_shape));
            fp8_cases.push_back(makeDenseBinaryCase("dense_binary_" + d, dtype, dtype, dtype, dense_shape, false));
        }
        const DataType e4m3 = DataType::FP8_E4M3;
        fp8_cases.push_back(makeDenseBinaryCase("dense_deep_fp8_e4m3", e4m3, e4m3, e4m3, dense_shape, true));
        fp8_cases.push_back(makeDenseBinaryCase("dense_tail_fp8_e4m3", e4m3, e4m3, e4m3, awkward_shape, false));
        fp8_cases.push_back(
            makeBroadcastCase("broadcast_row_fp8_e4m3", e4m3, e4m3, e4m3, bcast_output, {1, BCAST_COLS}, bcast_output, false));
        fp8_cases.push_back(
            makeBroadcastCase("broadcast_scalar_tensor_fp8_e4m3", e4m3, e4m3, e4m3, bcast_output, {1, 1}, bcast_output, false));
        fp8_cases.push_back(makeRaggedValuewiseCase("ragged_product_fp8_e4m3_t104832_w128", e4m3, PRODUCT_T, 128, false));
        fp8_cases.push_back(makeTransposeCase("transpose_dense_fp8_e4m3", e4m3, e4m3, dense_shape));
        for (CensusCase& c : fp8_cases) {
            c.family = "fp8";
            cases.push_back(std::move(c));
        }
    }

    {
        // Embedding lookups: alone (tiny, exact and row-packets widths) and with an epilogue in each row kernel, as
        // token embeddings scaled and given positions, and as a lookup repeated over a larger output.
        const DataType bf16 = DataType::BF16;
        const DataType fp16 = DataType::FP16;
        const DataType fp32 = DataType::FP32;
        using E = EmbeddingCensusEpilogue;
        cases.push_back(makeEmbeddingForwardCase("embedding_fp32_t65536_v1000_d16", fp32, 1000, 16, {65536}, E::None));
        cases.push_back(makeEmbeddingForwardCase("embedding_bf16_t4096_v32000_d768", bf16, 32000, 768, {4096}, E::None));
        cases.push_back(makeEmbeddingForwardCase("embedding_bf16_t4096_v32000_d1000", bf16, 32000, 1000, {4096}, E::None));
        cases.push_back(makeEmbeddingForwardCase("embedding_fp32_t4096_v32000_d1000", fp32, 32000, 1000, {4096}, E::None));
        cases.push_back(makeEmbeddingForwardCase("embedding_positions_fp32_b64_s512_v1000_d16", fp32, 1000, 16, {64, 512}, E::Positions));
        for (const auto& [dtype, tag] : {std::pair{bf16, "bf16"}, std::pair{fp16, "fp16"}, std::pair{fp32, "fp32"}}) {
            for (const uint64_t width : {768ULL, 1000ULL}) {
                cases.push_back(makeEmbeddingForwardCase(std::string("embedding_positions_") + tag + "_b8_s512_v32000_d" + std::to_string(width),
                                                         dtype, 32000, width, {8, 512}, E::Positions));
            }
        }
        for (const uint64_t width : {768ULL, 1000ULL}) {
            cases.push_back(makeEmbeddingForwardCase("embedding_repeated_bf16_r8_t512_v32000_d" + std::to_string(width),
                                                     bf16, 32000, width, {512}, E::Repeated, 8));
        }
    }

    return cases;
}

[[nodiscard]] uint64_t compulsoryBytesPerLaunch(const CensusCase& c) {
    uint64_t bytes = checkedMultiply(numElements(c.output_dimensions), dataTypeBytes(c.output_dtype), "output compulsory bytes");
    for (const InputSpec& input : c.inputs) {
        const uint64_t elements = input.compulsory_elements.value_or(numElements(input.dimensions));
        bytes = checkedAdd(bytes,
                           checkedMultiply(elements, dataTypeBytes(input.dtype), "input compulsory bytes"),
                           "compulsory bytes");
    }
    return bytes;
}

[[nodiscard]] uint64_t allocationBytesPerSlot(const CensusCase& c) {
    uint64_t bytes = checkedMultiply(numElements(c.output_dimensions), dataTypeBytes(c.output_dtype), "output allocation bytes");
    for (const InputSpec& input : c.inputs) {
        bytes = checkedAdd(bytes,
                           checkedMultiply(numElements(input.dimensions), dataTypeBytes(input.dtype), "input allocation bytes"),
                           "allocation bytes");
    }
    return bytes;
}

[[nodiscard]] uint64_t effectiveBytesPerLaunch(const CensusCase& c) {
    const uint64_t output_elements = numElements(c.output_dimensions);
    if (c.take_along_axis_backward.has_value()) {
        // Each result element compares the J indices of its fiber, and each gradient element is added where its
        // index points: J index reads per result element, the gradient once, the result write. effective_gb_s then
        // tracks the K x J compare work, which compulsory_gb_s (each tensor once) does not show.
        const TakeAlongAxisBackwardCensusShape& shape = c.take_along_axis_backward.value();
        const uint64_t index_count = shape.indices_dims.at(shape.axis);
        const uint64_t per_output = checkedAdd(
            dataTypeBytes(c.output_dtype),
            checkedMultiply(index_count, dataTypeBytes(shape.index_dtype), "take_along_axis_backward index reads"),
            "take_along_axis_backward effective bytes per output");
        return checkedAdd(checkedMultiply(output_elements, per_output, "take_along_axis_backward effective bytes"),
                          checkedMultiply(numElements(shape.indices_dims), dataTypeBytes(shape.grad_dtype), "gradient bytes"),
                          "take_along_axis_backward effective bytes per launch");
    }
    uint64_t bytes_per_output = dataTypeBytes(c.output_dtype);
    for (DataType dtype : c.effective_input_dtypes) {
        bytes_per_output = checkedAdd(bytes_per_output, dataTypeBytes(dtype), "effective bytes per output");
    }
    return checkedMultiply(output_elements, bytes_per_output, "effective bytes per launch");
}

// Pseudo-random indices in [0, spec.index_bound), as spec.dtype's bytes. The same for every slot of a case.
[[nodiscard]] std::vector<uint8_t> pseudoRandomIndexBytes(const InputSpec& spec) {
    if (spec.dtype != DataType::UINT32 && spec.dtype != DataType::UINT64) {
        throw std::runtime_error("index_bound requires a UINT32 or UINT64 input");
    }
    const uint64_t bound = spec.index_bound.value();
    if (bound == 0 || (spec.dtype == DataType::UINT32 && bound - 1 > std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("index_bound must be non-zero and fit the index dtype");
    }
    const uint64_t count = numElements(spec.dimensions);
    const uint64_t width = dataTypeBytes(spec.dtype);
    std::vector<uint8_t> bytes(checkedMultiply(count, width, "index bytes"));
    uint64_t state = 0x243F6A8885A308D3ULL;
    for (uint64_t n = 0; n < count; ++n) {
        // splitmix64
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        const uint64_t value = z % bound;
        if (width == sizeof(uint32_t)) {
            const uint32_t narrow = static_cast<uint32_t>(value);
            std::memcpy(bytes.data() + n * width, &narrow, sizeof(narrow));
        } else {
            std::memcpy(bytes.data() + n * width, &value, sizeof(value));
        }
    }
    return bytes;
}

// A take_along_axis_backward case's indices with no repeats within a fiber (CensusIndexPattern), as the index dtype's
// bytes: each draw is the first J of a pseudo-random permutation of the K source elements. The same for every slot.
[[nodiscard]] std::vector<uint8_t> distinctIndexBytes(const TakeAlongAxisBackwardCensusShape& shape) {
    const TakeAlongAxisBackwardGeometry geometry =
        takeAlongAxisBackwardGeometry(shape.indices_dims, shape.axis, shape.source_length);
    const uint64_t source_length = geometry.source_length;
    const uint64_t index_count = geometry.index_count;
    if (index_count > source_length || source_length > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("distinct census indices need index_count <= source_length < 2^32");
    }
    if (shape.index_dtype != DataType::UINT32 && shape.index_dtype != DataType::UINT64) {
        throw std::runtime_error("census indices must be UINT32 or UINT64");
    }
    const uint64_t width = dataTypeBytes(shape.index_dtype);
    std::vector<uint8_t> bytes(checkedMultiply(numElements(shape.indices_dims), width, "index bytes"));
    uint64_t state = 0x13198A2E03707344ULL;
    std::vector<uint32_t> order(source_length);
    const auto draw = [&] {
        for (uint64_t k = 0; k < source_length; ++k) {
            order[k] = static_cast<uint32_t>(k);
        }
        for (uint64_t j = 0; j < index_count; ++j) {
            // splitmix64
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= z >> 31;
            std::swap(order[j], order[j + z % (source_length - j)]);
        }
    };
    const auto put = [&](uint64_t o, uint64_t j, uint64_t i) {
        const uint64_t entry = (o * index_count + j) * geometry.inner + i;
        if (width == sizeof(uint32_t)) {
            std::memcpy(bytes.data() + entry * width, &order[j], sizeof(uint32_t));
        } else {
            const uint64_t wide = order[j];
            std::memcpy(bytes.data() + entry * width, &wide, sizeof(wide));
        }
    };
    for (uint64_t o = 0; o < geometry.outer; ++o) {
        if (shape.index_pattern == CensusIndexPattern::DistinctSharedAcrossInner) {
            draw();
        }
        for (uint64_t i = 0; i < geometry.inner; ++i) {
            if (shape.index_pattern == CensusIndexPattern::DistinctPerFiber) {
                draw();
            }
            for (uint64_t j = 0; j < index_count; ++j) {
                put(o, j, i);
            }
        }
    }
    return bytes;
}

// host_values: the bytes of each input that has them (index inputs), by name; zeros otherwise.
void initializeInput(const InputSpec& spec,
                     Tensor& tensor,
                     Stream& stream,
                     const std::unordered_map<std::string, std::vector<uint8_t>>& host_values) {
    if (const auto it = host_values.find(spec.name); it != host_values.end()) {
        if (it->second.size() != tensor.getArraySizeInBytes()) {
            throw std::runtime_error("census host values do not match input '" + spec.name + "'");
        }
        checkCuda(cudaMemcpy(tensor.getMemPtr<void>(), it->second.data(), it->second.size(), cudaMemcpyHostToDevice),
                  "cudaMemcpy(census index input)");
        return;
    }
    if (spec.scalar_u32_value.has_value()) {
        if (spec.dtype != DataType::UINT32 || numElements(spec.dimensions) != 1) {
            throw std::runtime_error("scalar_u32_value requires a one-element UINT32 tensor");
        }
        const uint32_t value = spec.scalar_u32_value.value();
        // The source is a stack scalar, so use the synchronous copy here rather
        // than depending on pageable-host cudaMemcpyAsync staging lifetime.
        checkCuda(cudaMemcpy(tensor.getMemPtr<void>(), &value, sizeof(value), cudaMemcpyHostToDevice),
                  "cudaMemcpy(census scalar u32)");
        return;
    }
    if (spec.random_values) {
        tensor.fillRandom(-1.0, 1.0, stream);
        return;
    }
    checkCuda(cudaMemsetAsync(tensor.getMemPtr<void>(), 0, tensor.getArraySizeInBytes(), stream.getStream()),
              "cudaMemsetAsync(census input)");
}

[[nodiscard]] std::unordered_map<std::string, Tensor> allocateInputs(
    const CensusCase& c,
    const TensorPlacement& placement,
    Stream& stream,
    const std::unordered_map<std::string, std::vector<uint8_t>>& host_values) {
    std::unordered_map<std::string, Tensor> inputs;
    inputs.reserve(c.inputs.size());
    for (const InputSpec& spec : c.inputs) {
        Tensor tensor(placement, TensorDescriptor(spec.dtype, spec.dimensions));
        initializeInput(spec, tensor, stream, host_values);
        inputs.emplace(spec.name, std::move(tensor));
    }
    return inputs;
}

[[nodiscard]] const CompiledEquation& requireSingleStampedFusedKernel(const StampedExecutionPlan& plan,
                                                                      const CensusCase& c) {
    const std::vector<std::string> stage_names = plan.stageKindNames();
    if (stage_names.size() != 1 || stage_names.front() != "FusedKernel") {
        throw std::runtime_error(c.name + " stamped plan is not exactly one FusedKernel stage");
    }
    const std::vector<std::shared_ptr<CompiledEquation>> fused =
        plan.fusedKernelCompiledEquationsForDiagnostics();
    if (fused.size() != 1 || !fused.front()) {
        throw std::runtime_error(c.name + " stamped plan did not expose exactly one compiled fused kernel");
    }
    return *fused.front();
}

// The row for a case's one production fused kernel.
[[nodiscard]] KernelRow fusedKernelRow(const CensusCase& c, const StampedExecutionPlan& plan) {
    // Runtime shape specialization (broadcast/indexed layouts in particular)
    // can bind a different CompiledEquation into the stamped plan than the
    // stage's cached flat fallback. Report the kernel that is actually timed.
    const CompiledEquation& compiled = requireSingleStampedFusedKernel(plan, c);
    KernelRow row;
    row.kernel_name = compiled.kernel_name;
    row.launch_kind = launchKindName(compiled.launch_kind);
    row.selected_path = selectedPathName(c, compiled);
    row.elements_per_thread = compiled.elements_per_thread;
    row.packet_scalars = packetScalars(compiled);
    row.input_packet_bytes = nominalInputPacketBytes(c, compiled);
    row.output_packet_bytes = outputPacketBytes(c, compiled);
    row.max_packet_bytes = maxNominalPacketBytes(c, compiled);
    const LaunchGeometry geometry = launchGeometry(c, compiled);
    row.grid_x = geometry.grid_x;
    row.grid_y = geometry.grid_y;
    row.grid_z = geometry.grid_z;
    row.block_x = geometry.block_x;
    row.block_y = geometry.block_y;
    row.block_z = geometry.block_z;
    row.registers_per_thread =
        functionAttribute(compiled.kernel, CU_FUNC_ATTRIBUTE_NUM_REGS, "cuFuncGetAttribute(NUM_REGS)");
    row.local_bytes_per_thread =
        functionAttribute(compiled.kernel, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "cuFuncGetAttribute(LOCAL_SIZE_BYTES)");
    row.static_shared_bytes =
        functionAttribute(compiled.kernel, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, "cuFuncGetAttribute(SHARED_SIZE_BYTES)");
    row.device_runtime_extent = compiled.uses_device_runtime_extent;
    if (compiled.uses_device_runtime_extent) {
        row.runtime_extent_source = runtimeExtentSourceName(compiled.device_runtime_extent_source);
        row.runtime_extent_occupancy_grid_blocks = compiled.device_runtime_extent_occupancy_grid_blocks;
    }
    return row;
}

// The row for a take_along_axis_backward case: its plan must be the one TakeAlongAxisBackward stage, whose launch the
// kernel describes (describeTakeAlongAxisBackwardLaunch) for the stamped result.
[[nodiscard]] KernelRow takeAlongAxisBackwardRow(const CensusCase& c, const StampedExecutionPlan& plan) {
    const std::vector<std::string> stage_names = plan.stageKindNames();
    if (stage_names.size() != 1 || stage_names.front() != "TakeAlongAxisBackward") {
        throw std::runtime_error(c.name + " stamped plan is not exactly one TakeAlongAxisBackward stage");
    }
    const TakeAlongAxisBackwardCensusShape& shape = c.take_along_axis_backward.value();
    const TakeAlongAxisBackwardGeometry geometry =
        takeAlongAxisBackwardGeometry(shape.indices_dims, shape.axis, shape.source_length);
    const Tensor result = plan.output("source_grad");
    const TakeAlongAxisBackwardLaunchReport report = describeTakeAlongAxisBackwardLaunch(
        shape.grad_dtype, shape.index_dtype, result.getMemPtr<void>(), c.output_dtype, geometry);

    const bool walk = report.path == TakeAlongAxisBackwardPath::FiberWalk;
    const bool block = report.path == TakeAlongAxisBackwardPath::BlockSums;
    KernelRow row;
    row.kernel_name = std::string(block  ? (geometry.inner == 1 ? "take_along_axis_backward_block_sums<"
                                                                : "take_along_axis_backward_block_sums_rows<")
                                  : walk ? "take_along_axis_backward_fiber_walk<"
                                         : "take_along_axis_backward<") +
                      dataTypeName(shape.grad_dtype) + "," + dataTypeName(c.output_dtype) + "," + dataTypeName(shape.index_dtype) + ">";
    row.launch_kind = "take_along_axis_backward";
    // Compare, inner == 1: a thread's elements are consecutive k sharing each index; otherwise consecutive i.
    // FiberWalk: a zeroing launch (its stores are the ones described), then one thread a fiber; the grid is the walk's,
    // and _entry_packets says its threads read four entries a load.
    // BlockSums: one launch of blocks that each own _f<n> fibers (n x K x 4 bytes of dynamic shared memory, which the
    // static_shared_bytes column does not count), _sm<m> of them on a multiprocessor at once by the occupancy
    // calculation; no position width. Along an axis that is not the last (inner_runs) the n fibers are consecutive
    // inner positions; _r<rows>_t<tiles> is a launch in tiles of that many of the K elements (grid_y is the tiles),
    // whose blocks' shared memory is n x rows x 4 bytes.
    row.selected_path = std::string(block ? "block_sums_" : walk ? "fiber_walk_" : "") +
                        (geometry.inner == 1 ? "last_axis" : "inner_runs") +
                        (block ? "_f" + std::to_string(report.block_fibers) +
                                     (report.tiles > 1 ? "_r" + std::to_string(report.block_rows) + "_t" + std::to_string(report.tiles)
                                                        : std::string()) +
                                     "_sm" + std::to_string(report.blocks_per_multiprocessor)
                               : std::string()) +
                        (report.packet_entries ? "_entry_packets" : "") +
                        (report.packet_stores ? "_packet_store" : "_element_store") +
                        (block || report.narrow_positions ? "" : "_wide_positions");
    row.elements_per_thread = report.elements_per_thread;
    row.packet_scalars = report.elements_per_thread;
    // Nominal, as for the fused rows: the source is never read; the indices and gradient are read once per j.
    std::ostringstream input_packet_bytes;
    bool first = true;
    for (const InputSpec& input : c.inputs) {
        if (!first) input_packet_bytes << '|';
        first = false;
        const bool unread = input.compulsory_elements.has_value() && input.compulsory_elements.value() == 0;
        const uint64_t bytes = unread ? 0 : checkedMultiply(report.elements_per_thread, dataTypeBytes(input.dtype), "packet bytes");
        input_packet_bytes << bytes;
        row.max_packet_bytes = std::max(row.max_packet_bytes, bytes);
    }
    row.input_packet_bytes = input_packet_bytes.str();
    row.output_packet_bytes = checkedMultiply(report.elements_per_thread, dataTypeBytes(c.output_dtype), "output packet bytes");
    row.max_packet_bytes = std::max(row.max_packet_bytes, row.output_packet_bytes);
    row.grid_x = report.grid_x;
    row.grid_y = report.tiles;
    row.block_x = report.block_x;
    row.registers_per_thread = report.registers_per_thread;
    row.local_bytes_per_thread = report.local_bytes_per_thread;
    row.static_shared_bytes = report.static_shared_bytes;
    return row;
}

// The row for an embedding_forward case: its plan must be the one EmbeddingLookup stage, whose prepared launch the
// stage describes (describePreparedEmbeddingForward).
[[nodiscard]] KernelRow embeddingForwardRow(const CensusCase& c, const StampedExecutionPlan& plan) {
    const std::vector<std::string> stage_names = plan.stageKindNames();
    if (stage_names.size() != 1 || stage_names.front() != "EmbeddingLookup") {
        throw std::runtime_error(c.name + " stamped plan is not exactly one EmbeddingLookup stage");
    }
    const std::vector<EmbeddingForwardLaunchReport> reports = plan.embeddingLookupLaunchReportsForDiagnostics();
    if (reports.size() != 1) {
        throw std::runtime_error(c.name + " has no embedding launch report");
    }
    const EmbeddingForwardLaunchReport& report = reports.front();
    KernelRow row;
    row.kernel_name = std::string("embedding_lookup<") + dataTypeName(c.output_dtype) + ">" + (report.epilogue ? "_epilogue" : "");
    row.launch_kind = "embedding_lookup";
    row.selected_path = report.path;
    row.elements_per_thread = report.elements_per_lane;
    row.packet_scalars = report.elements_per_lane;
    row.output_packet_bytes = report.packet_bytes != 0 ? report.packet_bytes
                                                       : checkedMultiply(report.elements_per_lane, dataTypeBytes(c.output_dtype), "packet bytes");
    row.max_packet_bytes = row.output_packet_bytes;
    row.grid_x = report.grid_x;
    row.block_x = report.block_x;
    row.registers_per_thread = report.registers_per_thread;
    row.local_bytes_per_thread = report.local_bytes_per_thread;
    row.static_shared_bytes = report.static_shared_bytes;
    return row;
}

[[nodiscard]] TimingSummary timePool(const std::vector<PoolSlot>& pool,
                                     Stream& stream,
                                     L2Evictor& evictor,
                                     bool needs_explicit_eviction,
                                     int warmup_rounds,
                                     int timing_samples) {
    if (pool.empty()) {
        throw std::invalid_argument("Fused census timing pool must not be empty");
    }

    for (int round = 0; round < warmup_rounds; ++round) {
        for (const PoolSlot& slot : pool) {
            slot.plan->runOn(stream);
        }
    }
    stream.synchronize();

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    checkCuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    checkCuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    std::vector<double> sample_ms;
    sample_ms.reserve(static_cast<size_t>(timing_samples));
    size_t slot_index = 0;
    for (int sample = 0; sample < timing_samples; ++sample) {
        if (needs_explicit_eviction) {
            evictor.evict(stream);
            stream.synchronize();
        }

        // Time exactly one production fused-kernel launch. Rotating the slot
        // between samples keeps the reuse distance cache-controlled without
        // folding host submission gaps from a long launch train into one CUDA
        // event interval.
        checkCuda(cudaEventRecord(start, stream.getStream()), "cudaEventRecord(start)");
        pool[slot_index].plan->runOn(stream);
        checkCuda(cudaEventRecord(stop, stream.getStream()), "cudaEventRecord(stop)");
        checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");

        float elapsed_ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
        sample_ms.push_back(static_cast<double>(elapsed_ms));
        slot_index = (slot_index + 1) % pool.size();
    }

    checkCuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    checkCuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");

    std::sort(sample_ms.begin(), sample_ms.end());
    return TimingSummary{sample_ms.front(), sample_ms[sample_ms.size() / 2], sample_ms.back()};
}

[[nodiscard]] BenchmarkOptions parseOptions(int argc, char** argv) {
    BenchmarkOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto valueAfter = [&](std::string_view prefix) -> std::optional<std::string> {
            if (arg.rfind(prefix, 0) == 0) return arg.substr(prefix.size());
            return std::nullopt;
        };

        if (arg == "--help" || arg == "-h") {
            std::cout
                << "Thor fused-kernel census\n\n"
                << "Options:\n"
                << "  --device=N                 CUDA device (default 0)\n"
                << "  --family=NAME              run one family (dense, mixed, broadcast, mixed_broadcast, ragged, ragged_mixed, ragged_fp32_compute, ragged_broadcast, indexed, take_along_axis_backward, embedding_forward, transpose, rope, fp8)\n"
                << "  --case=SUBSTRING           run cases whose names contain SUBSTRING\n"
                << "  --l2-multiple=N            rotating touched working set target / L2 (default 8)\n"
                << "  --max-rotation-slots=N     cap stamped allocation rotation (default 64); smaller cases use untimed L2 eviction\n"
                << "  --warmup-rounds=N          full untimed pool rounds (default 2)\n"
                << "  --samples=N                timed pool rounds (default 7)\n"
                << "  --list-cases                list census cases and exit\n\n"
                << "The timed interval contains only production fused-kernel launches.  The benchmark rotates\n"
                << "independent input/output allocations until their touched working set reaches the requested\n"
                << "multiple of L2.  If the slot cap is reached first, an untimed >L2 read pass is performed\n"
                << "before each timed sample.\n";
            std::exit(EXIT_SUCCESS);
        } else if (arg == "--list-cases") {
            options.list_cases = true;
        } else if (const auto value = valueAfter("--device=")) {
            options.device = std::stoi(*value);
        } else if (const auto value = valueAfter("--family=")) {
            options.family_filter = *value;
        } else if (const auto value = valueAfter("--case=")) {
            options.case_filter = *value;
        } else if (const auto value = valueAfter("--l2-multiple=")) {
            options.l2_working_set_multiple = std::stoull(*value);
        } else if (const auto value = valueAfter("--max-rotation-slots=")) {
            options.max_rotation_slots = static_cast<uint32_t>(std::stoul(*value));
        } else if (const auto value = valueAfter("--warmup-rounds=")) {
            options.warmup_rounds = std::stoi(*value);
        } else if (const auto value = valueAfter("--samples=")) {
            options.timing_samples = std::stoi(*value);
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }

    if (options.l2_working_set_multiple < 2) {
        throw std::invalid_argument("--l2-multiple must be >= 2");
    }
    if (options.max_rotation_slots == 0) {
        throw std::invalid_argument("--max-rotation-slots must be >= 1");
    }
    if (options.warmup_rounds < 0 || options.timing_samples <= 0) {
        throw std::invalid_argument("warmup rounds must be >= 0 and timing samples must be > 0");
    }
    return options;
}

[[nodiscard]] bool selected(const CensusCase& c, const BenchmarkOptions& options) {
    if (options.family_filter.has_value() && c.family != options.family_filter.value()) return false;
    if (options.case_filter.has_value() && c.name.find(options.case_filter.value()) == std::string::npos) return false;
    return true;
}

void runCase(const CensusCase& c,
             const BenchmarkOptions& options,
             uint64_t l2_bytes,
             Stream& stream,
             const TensorPlacement& placement) {
    const uint64_t compulsory_bytes = compulsoryBytesPerLaunch(c);
    const uint64_t allocation_bytes = allocationBytesPerSlot(c);
    const uint64_t effective_bytes = effectiveBytesPerLaunch(c);
    const uint64_t rotation_target_bytes = checkedMultiply(l2_bytes, options.l2_working_set_multiple, "L2 rotation target");
    // Reuse distance excludes the slot that is about to run: before slot N is
    // reused, only the other slots have intervened. Allocate one extra slot so
    // that the intervening touched bytes, not merely total pool size, reach the
    // requested multiple of L2.
    const uint64_t required_slots = checkedAdd(
        1, std::max<uint64_t>(1, ceilDiv(rotation_target_bytes, compulsory_bytes)), "census required rotation slots");
    const uint32_t pool_slots = static_cast<uint32_t>(
        std::min<uint64_t>(required_slots, static_cast<uint64_t>(options.max_rotation_slots)));
    const uint64_t pool_allocation_bytes = checkedMultiply(allocation_bytes, pool_slots, "census pool allocation bytes");
    const uint64_t pool_touched_bytes = checkedMultiply(compulsory_bytes, pool_slots, "census pool touched bytes");
    const uint64_t reuse_distance_bytes = checkedMultiply(
        compulsory_bytes, pool_slots > 0 ? static_cast<uint64_t>(pool_slots - 1) : 0ULL, "census reuse distance bytes");
    const bool needs_explicit_eviction = reuse_distance_bytes < rotation_target_bytes;

    uint64_t evict_bytes = 0;
    if (needs_explicit_eviction) {
        // The read pass itself should cover the full requested working-set target,
        // not merely one L2. Keep it separate from target allocations and outside timing.
        evict_bytes = rotation_target_bytes;
    }
    const uint64_t requested_bytes = checkedAdd(pool_allocation_bytes, evict_bytes, "census requested bytes");
    size_t current_free_bytes = 0;
    size_t current_total_bytes = 0;
    checkCuda(cudaMemGetInfo(&current_free_bytes, &current_total_bytes), "cudaMemGetInfo(case)");
    if (requested_bytes > static_cast<uint64_t>(current_free_bytes) * 3ULL / 4ULL) {
        std::ostringstream message;
        message << c.name << " requires approximately " << requested_bytes / MIB
                << " MiB for its cache-controlled pool/evictor, more than 75% of currently free GPU memory ("
                << current_free_bytes / MIB << " MiB). Reduce --l2-multiple or --max-rotation-slots.";
        throw std::runtime_error(message.str());
    }

    const PhysicalOutputs forward_outputs = Expression::outputs({{"out", c.build_output()}}).physicalOutputs();
    // A take_along_axis_backward case times the gradient autodiff builds for the forward's source.
    const FusedEquation equation =
        c.take_along_axis_backward.has_value()
            ? FusedEquation::compile(forward_outputs, options.device).compileBackward({"source"}, "dy")
            : FusedEquation::compile(forward_outputs, options.device);

    std::unordered_map<std::string, std::vector<uint8_t>> host_values;
    for (const InputSpec& spec : c.inputs) {
        if (spec.index_bound.has_value()) {
            const CensusIndexPattern pattern =
                c.take_along_axis_backward.has_value() ? c.take_along_axis_backward->index_pattern : CensusIndexPattern::Random;
            if (pattern == CensusIndexPattern::Random) {
                host_values.emplace(spec.name, pseudoRandomIndexBytes(spec));
            } else if (pattern != CensusIndexPattern::OneElement) {  // OneElement: the zeros an input starts as
                host_values.emplace(spec.name, distinctIndexBytes(*c.take_along_axis_backward));
            }
        }
    }
    // A forced-path row: the kernel takes that path from here to the end of the row's timing.
    std::optional<ThorImplementation::detail::ScopedTakeAlongAxisBackwardPath> forced_path;
    if (c.take_along_axis_backward.has_value() && c.take_along_axis_backward->forced_path.has_value()) {
        forced_path.emplace(c.take_along_axis_backward->forced_path.value());
    }
    std::vector<PoolSlot> pool;
    pool.reserve(pool_slots);
    for (uint32_t slot_index = 0; slot_index < pool_slots; ++slot_index) {
        std::unordered_map<std::string, Tensor> inputs = allocateInputs(c, placement, stream, host_values);
        StampedExecutionPlan stamped = equation.stamp(inputs, stream);
        pool.push_back(PoolSlot{std::move(inputs), std::make_shared<StampedExecutionPlan>(std::move(stamped))});
    }
    stream.synchronize();

    const KernelRow row = c.take_along_axis_backward.has_value() ? takeAlongAxisBackwardRow(c, *pool.front().plan)
                          : c.embedding_forward                  ? embeddingForwardRow(c, *pool.front().plan)
                                                                 : fusedKernelRow(c, *pool.front().plan);
    if (c.expected_elements_per_thread.has_value() && row.elements_per_thread != c.expected_elements_per_thread.value()) {
        std::ostringstream message;
        message << c.name << " expected " << c.expected_elements_per_thread.value()
                << " elements/thread but production dispatch selected " << row.elements_per_thread;
        throw std::runtime_error(message.str());
    }

    const uint64_t model_logical_bytes = pool.front().plan->logicalByteCount();
    L2Evictor evictor(evict_bytes, options.device);
    evictor.prime(stream);

    const TimingSummary timing = timePool(
        pool, stream, evictor, needs_explicit_eviction, options.warmup_rounds, options.timing_samples);

    const double effective_gb_s = static_cast<double>(effective_bytes) / (timing.median_ms * 1.0e6);
    const double compulsory_gb_s = static_cast<double>(compulsory_bytes) / (timing.median_ms * 1.0e6);
    const double pool_over_l2 = static_cast<double>(pool_touched_bytes) / static_cast<double>(l2_bytes);
    const double reuse_distance_over_l2 = static_cast<double>(reuse_distance_bytes) / static_cast<double>(l2_bytes);

    std::cout << c.family << ',' << c.name << ',' << inputDTypesString(c) << ',' << dataTypeName(c.output_dtype) << ','
              << explicitComputeDTypeName(c) << ',' << expectedElementsPerThreadName(c) << ','
              << inputShapesString(c) << ',' << dimensionsString(c.output_dimensions) << ',' << row.kernel_name << ','
              << row.launch_kind << ',' << row.selected_path << ','
              << row.elements_per_thread << ',' << row.packet_scalars << ','
              << row.input_packet_bytes << ',' << row.output_packet_bytes << ','
              << row.max_packet_bytes << ','
              << row.grid_x << ',' << row.grid_y << ',' << row.grid_z << ','
              << row.block_x << ',' << row.block_y << ',' << row.block_z << ','
              << row.registers_per_thread << ',' << row.local_bytes_per_thread << ',' << row.static_shared_bytes << ','
              << (row.device_runtime_extent ? 1 : 0) << ','
              << row.runtime_extent_source << ','
              << row.runtime_extent_occupancy_grid_blocks << ','
              << pool_slots << ',' << pool_touched_bytes << ',' << std::fixed << std::setprecision(2) << pool_over_l2 << ','
              << reuse_distance_bytes << ',' << reuse_distance_over_l2 << ','
              << (needs_explicit_eviction ? "rotation_plus_eviction" : "rotation") << ',' << effective_bytes << ','
              << compulsory_bytes << ',' << model_logical_bytes << ',' << std::setprecision(4) << timing.median_ms << ','
              << timing.best_ms << ',' << timing.worst_ms << ',' << std::setprecision(2) << effective_gb_s << ','
              << compulsory_gb_s << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const BenchmarkOptions options = parseOptions(argc, argv);
        const std::vector<CensusCase> cases = buildCases();

        if (options.list_cases) {
            for (const CensusCase& c : cases) {
                std::cout << c.family << ',' << c.name << '\n';
            }
            return EXIT_SUCCESS;
        }

        int device_count = 0;
        checkCuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count <= 0) {
            throw std::runtime_error("FusedKernelCensus requires a CUDA GPU");
        }
        if (options.device < 0 || options.device >= device_count) {
            throw std::invalid_argument("Requested CUDA device is out of range");
        }

        ScopedGpu scoped_gpu(options.device);
        int l2_cache_bytes = 0;
        checkCuda(cudaDeviceGetAttribute(&l2_cache_bytes, cudaDevAttrL2CacheSize, options.device),
                  "cudaDeviceGetAttribute(cudaDevAttrL2CacheSize)");
        if (l2_cache_bytes <= 0) {
            throw std::runtime_error("CUDA reported a non-positive L2 size; cache-controlled census cannot run");
        }

        size_t free_bytes = 0;
        size_t total_bytes = 0;
        checkCuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        cudaDeviceProp properties{};
        checkCuda(cudaGetDeviceProperties(&properties, options.device), "cudaGetDeviceProperties");

        const TensorPlacement placement(TensorPlacement::MemDevices::GPU, options.device);
        Stream stream(options.device);

        std::cout << "# Thor fused-kernel census\n"
                  << "# device=" << properties.name << " device_index=" << options.device
                  << " l2_bytes=" << l2_cache_bytes << " free_bytes=" << free_bytes << " total_bytes=" << total_bytes << '\n'
                  << "# l2_working_set_multiple=" << options.l2_working_set_multiple
                  << " max_rotation_slots=" << options.max_rotation_slots
                  << " warmup_rounds=" << options.warmup_rounds << " timing_samples=" << options.timing_samples << '\n'
                  << "# effective_bytes charges one root payload read per output element plus the output write; for broadcasts this is intentionally a logical/effective metric.\n"
                  << "# compulsory_bytes counts unique target tensor bytes touched once per launch, including structural metadata actually read and the output write.\n"
                  << "# explicit_compute_dtype reports only a benchmark-requested arithmetic override; resolved means no explicit root override is recorded.\n"
                  << "# expected_elements_per_thread is populated for ordained targeted cases and is validated before timing.\n"
                  << "# input_packet_bytes are nominal contiguous value spans implied by packet_scalars; broadcast/indexed operands can legitimately load/reuse less or use indexed scalar traffic.\n"
                  << "# max_packet_bytes is the largest nominal per-thread value packet among materialized inputs/output; the portable sm89/sm120 fused target is <=16 B.\n"
                  << "# cache_control=rotation means the intervening reuse distance itself is >= requested L2 multiple; rotation_plus_eviction adds an untimed device-read eviction pass before each timed sample.\n"
                  << "# runtime_extent_occupancy_grid_blocks is the device-wide resident-block ceiling stamped from the exact compiled kernel at 256 threads/block.\n"
                  << "# each timing sample contains exactly one production fused-kernel launch (take_along_axis_backward: its own kernel, one launch on the Compare and BlockSums paths; on the FiberWalk path two, zero then walk, and a third that stores the sums of a result narrower than FP32); slot rotation/cache eviction occurs outside that event interval.\n"
                  << "# take_along_axis_backward effective_bytes charges J index reads per result element plus the gradient and the result once: the Compare path's K x J work, kept for both paths so their rows compare; compulsory_gb_s is the rate against memory.\n"
                  << "# embedding_forward rows: one EmbeddingLookup stage; selected_path is its kernel (tiny_g<n>, exact_e<n>, row_packets, row_packets_epilogue_p<bytes>, elementwise_epilogue; _epilogue when it carries one); the table's compulsory bytes are the rows read, one a token.\n"
                  << "# take_along_axis_backward rows fill dy with random values; rows named _compare / _walk / _block force that path on a shape (a forced path that cannot run there falls back: kernel_name says what ran), the rest take the kernel's choice (kernel_name and selected_path say which).\n";
        std::cout << "family,case,input_dtypes,output_dtype,explicit_compute_dtype,expected_elements_per_thread,input_shapes,output_shape,kernel_name,launch_kind,selected_path,elements_per_thread,packet_scalars,input_packet_bytes,output_packet_bytes,max_packet_bytes,grid_x,grid_y,grid_z,block_x,block_y,block_z,registers_per_thread,local_bytes_per_thread,static_shared_bytes,device_runtime_extent,runtime_extent_source,runtime_extent_occupancy_grid_blocks,pool_slots,pool_touched_bytes,pool_over_l2,reuse_distance_bytes,reuse_distance_over_l2,cache_control,effective_bytes,compulsory_bytes,model_logical_bytes,median_ms,best_ms,worst_ms,effective_gb_s,compulsory_gb_s\n";

        size_t selected_count = 0;
        for (const CensusCase& c : cases) {
            if (!selected(c, options)) continue;
            ++selected_count;
            runCase(c, options, static_cast<uint64_t>(l2_cache_bytes), stream, placement);
        }
        if (selected_count == 0) {
            throw std::runtime_error("No fused census cases matched the requested filters");
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "FusedKernelCensus failed: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
