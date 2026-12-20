#include "Utilities/TensorOperations/Embedding/EmbeddingKernels.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/CudaDriver/LoadedCudaModule.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/TensorOperations/Embedding/EmbeddingForwardCudaCompile.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifndef THOR_CUDA_INCLUDE_DIR
#define THOR_CUDA_INCLUDE_DIR ""
#endif

#ifndef THOR_CUDA_CCCL_INCLUDE_DIR
#define THOR_CUDA_CCCL_INCLUDE_DIR ""
#endif

namespace ThorImplementation {

struct GeneratedEmbeddingKernel {
    std::string cache_key;
    LoadedCudaModule module;
    CUfunction kernel = nullptr;
    int device_num = 0;

    GeneratedEmbeddingKernel() = default;
    GeneratedEmbeddingKernel(const GeneratedEmbeddingKernel&) = delete;
    GeneratedEmbeddingKernel& operator=(const GeneratedEmbeddingKernel&) = delete;
};

struct PreparedEmbeddingForward {
    using LaunchFn = void (*)(const PreparedEmbeddingForward&, const Tensor&, const Tensor&, Tensor&, Stream, const std::vector<Tensor>&);

    LaunchFn launch = nullptr;
    std::shared_ptr<GeneratedEmbeddingKernel> generated_kernel;
    uint64_t num_indices = 0;
    uint64_t vocabulary_size = 0;
    uint64_t embedding_dim = 0;
    uint64_t padding_index = 0;
    bool has_padding_index = false;
    uint32_t elements_per_lane = 0;
    uint32_t grid_blocks = 1;
    int device_num = 0;
    DataType index_dtype = DataType::UINT32;
    DataType weights_dtype = DataType::FP32;
    EmbeddingForwardEpilogue epilogue;
    std::optional<RaggedRuntimeExtent> ragged_runtime_extent;
    // The kernel's name for diagnostics (describePreparedEmbeddingForward), and, for a generated row-packets kernel,
    // the packet both the table and the output must be aligned to (checked at each launch).
    std::string path;
    uint32_t packet_bytes = 0;
    uint32_t lanes_log2 = 0;
};

namespace {


constexpr uint32_t WARP_SIZE_EMBEDDING = 32;
constexpr uint32_t WARPS_PER_BLOCK = 8;
constexpr uint32_t THREADS_PER_BLOCK = WARP_SIZE_EMBEDDING * WARPS_PER_BLOCK;
constexpr uint32_t MAX_GRID_BLOCKS = 131072;
// A lane could hold substantially more in registers, but using a wide per-lane
// struct makes each warp instruction touch sparse memory sectors for wide rows.
// Keep each lane copy to one 16-byte vector so every substep is a contiguous
// 512-byte warp transaction: lane 0 copies bytes 0..15, lane 1 copies 16..31,
// etc. Wider embedding rows iterate over additional coalesced warp substeps.
//
// Tensor allocations include padding at the end, but embedding rows are packed
// back-to-back. The exact fast path therefore only removes tail logic when the
// row width is an exact multiple of the warp chunk; otherwise it uses the packet
// copy below, which never writes past a row boundary.
constexpr uint32_t MAX_COALESCED_BYTES_PER_LANE = 16;

static_assert(THREADS_PER_BLOCK == 256);
static_assert(MAX_COALESCED_BYTES_PER_LANE == 16);

constexpr bool PRINT_GENERATED_EMBEDDING_KERNELS = false;

template <typename T, uint32_t Elements>
struct alignas((Elements * sizeof(T) >= MAX_COALESCED_BYTES_PER_LANE) ? MAX_COALESCED_BYTES_PER_LANE : Elements * sizeof(T)) LaneVector {
    T value[Elements];
};

// Rows wider than a warp's lanes whose width is not a whole number of the generated kernel's warp chunks (48, 100, 300,
// 1000 elements, ...). A row is copied as packets of PacketT: the largest power of two up to 16 bytes that divides the
// row's bytes and both base addresses (embeddingRowPacketBytes), so every row of the table and of the output starts on
// a packet boundary and holds a whole number of packets, and nothing past a row is read or written. FP32 rows of a
// multiple of 4 elements and 16-bit rows of a multiple of 8 move 16-byte packets; an odd 16-bit width moves elements.
// The copy does not look at the values, so one kernel serves every value dtype.
//
// A token is given 1 << lanesLog2 consecutive threads (the row's packets rounded up to a power of two, at most a
// warp), lane l copying packets l, l + lanes, ...: a pass of a token's lanes is contiguous. Tokens are taken in a
// grid-stride loop. A row at or past the vocabulary, or the padding row, is written as zeros.
template <typename IndexT, typename PacketT>
__device__ __forceinline__ void copyEmbeddingRowPackets(const IndexT* __restrict__ indices,
                                                        const PacketT* __restrict__ weights,
                                                        PacketT* __restrict__ output,
                                                        uint64_t numIndices,
                                                        uint64_t vocabularySize,
                                                        uint64_t packetsPerRow,
                                                        uint64_t paddingIndex,
                                                        bool hasPaddingIndex,
                                                        uint32_t lanesLog2) {
    const uint64_t thread = static_cast<uint64_t>(blockIdx.x) * THREADS_PER_BLOCK + threadIdx.x;
    const uint64_t lanes = 1ULL << lanesLog2;
    const uint64_t lane = thread & (lanes - 1ULL);
    const uint64_t tokenStride = (static_cast<uint64_t>(gridDim.x) * THREADS_PER_BLOCK) >> lanesLog2;

    for (uint64_t token = thread >> lanesLog2; token < numIndices; token += tokenStride) {
        const uint64_t row = static_cast<uint64_t>(indices[token]);
        PacketT* __restrict__ outBase = output + token * packetsPerRow;
        const bool zeroRow = row >= vocabularySize || (hasPaddingIndex && row == paddingIndex);

        if (zeroRow) {
            for (uint64_t packet = lane; packet < packetsPerRow; packet += lanes) {
                outBase[packet] = PacketT{};
            }
        } else {
            const PacketT* __restrict__ rowBase = weights + row * packetsPerRow;
            for (uint64_t packet = lane; packet < packetsPerRow; packet += lanes) {
                outBase[packet] = rowBase[packet];
            }
        }
    }
}

template <typename IndexT, typename PacketT>
__global__ void __launch_bounds__(THREADS_PER_BLOCK) embeddingForwardRowPacketsKernel(const IndexT* __restrict__ indices,
                                                                                      const PacketT* __restrict__ weights,
                                                                                      PacketT* __restrict__ output,
                                                                                      uint64_t numIndices,
                                                                                      uint64_t vocabularySize,
                                                                                      uint64_t packetsPerRow,
                                                                                      uint64_t paddingIndex,
                                                                                      bool hasPaddingIndex,
                                                                                      uint32_t lanesLog2) {
    static_assert(!std::is_signed_v<IndexT>, "Embedding indices are unsigned-only.");
    copyEmbeddingRowPackets<IndexT, PacketT>(
        indices, weights, output, numIndices, vocabularySize, packetsPerRow, paddingIndex, hasPaddingIndex, lanesLog2);
}

template <typename IndexT, typename PacketT, typename ActiveCountT>
__global__ void __launch_bounds__(THREADS_PER_BLOCK) embeddingForwardRowPacketsRaggedKernel(const IndexT* __restrict__ indices,
                                                                                            const PacketT* __restrict__ weights,
                                                                                            PacketT* __restrict__ output,
                                                                                            const ActiveCountT* __restrict__ activeValueCount,
                                                                                            uint64_t maxNumIndices,
                                                                                            uint64_t elementsPerValue,
                                                                                            uint64_t vocabularySize,
                                                                                            uint64_t packetsPerRow,
                                                                                            uint64_t paddingIndex,
                                                                                            bool hasPaddingIndex,
                                                                                            uint32_t lanesLog2) {
    static_assert(!std::is_signed_v<IndexT>, "Embedding indices are unsigned-only.");
    static_assert(!std::is_signed_v<ActiveCountT>, "Ragged active-value counts are unsigned-only.");

    // Inactive packed capacity is neither read nor written.
    const uint64_t activeValues = static_cast<uint64_t>(*activeValueCount);
    const uint64_t numIndices = activeValues <= maxNumIndices / elementsPerValue ? activeValues * elementsPerValue : maxNumIndices;
    copyEmbeddingRowPackets<IndexT, PacketT>(
        indices, weights, output, numIndices, vocabularySize, packetsPerRow, paddingIndex, hasPaddingIndex, lanesLog2);
}

// The packet of a row copy: the largest power of two up to 16 bytes that divides the row's bytes and both addresses.
// At least the element size (rows and tensors are whole elements).
uint32_t embeddingRowPacketBytes(uint64_t rowBytes, const void* weights, const void* output) {
    const uint64_t bits = rowBytes | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(weights)) |
                          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(output)) | 16ULL;
    return static_cast<uint32_t>(bits & (~bits + 1ULL));  // the lowest set bit
}

// The lanes a token is given: its row's packets rounded up to a power of two, at most a warp.
uint32_t embeddingRowLanesLog2(uint64_t packetsPerRow) {
    uint32_t lanesLog2 = 0;
    while (lanesLog2 < 5 && (1ULL << lanesLog2) < packetsPerRow) ++lanesLog2;
    return lanesLog2;
}

uint32_t gridForRowPackets(uint64_t tokens, uint32_t lanesLog2) {
    const uint64_t tokensPerBlock = THREADS_PER_BLOCK >> lanesLog2;
    const uint64_t blocks = (tokens + tokensPerBlock - 1) / tokensPerBlock;
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(blocks, 1), MAX_GRID_BLOCKS));
}

uint32_t gridForWarps(uint64_t tokens) {
    const uint64_t blocks = (tokens + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(blocks, 1), MAX_GRID_BLOCKS));
}

uint32_t gridForTinyEmbedding(uint64_t tokens, uint32_t groupSize) {
    if (groupSize == 0 || groupSize > WARP_SIZE_EMBEDDING || (WARP_SIZE_EMBEDDING % groupSize) != 0) {
        throw std::invalid_argument("Tiny EmbeddingLookup group size must divide the warp size.");
    }
    const uint32_t groupsPerWarp = WARP_SIZE_EMBEDDING / groupSize;
    const uint64_t groupsPerBlock = static_cast<uint64_t>(WARPS_PER_BLOCK) * groupsPerWarp;
    const uint64_t blocks = (tokens + groupsPerBlock - 1) / groupsPerBlock;
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(blocks, 1), MAX_GRID_BLOCKS));
}

// Ragged lookup kernels learn the active prefix from a device-resident scalar.
// Making launch geometry proportional to that scalar would require a host sync,
// so keep a fixed grid sized to fully occupy the GPU and let the existing
// grid-stride loops cover whatever active extent is present this execution.
uint32_t gridForDeviceOccupancy(int deviceNum, int activeBlocksPerMultiprocessor) {
    if (activeBlocksPerMultiprocessor <= 0) {
        throw std::runtime_error("EmbeddingLookup occupancy query returned no active blocks per multiprocessor.");
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceNum));
    const uint64_t blocks =
        static_cast<uint64_t>(prop.multiProcessorCount) * static_cast<uint64_t>(activeBlocksPerMultiprocessor);
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(blocks, 1), MAX_GRID_BLOCKS));
}

// The ragged row-packets grid: the 16-byte kernel's occupancy (the narrower packets' kernels differ only in the width of
// their loads and stores, and any grid is correct: the kernels stride over the tokens).
template <typename IndexT>
uint32_t gridForRaggedRowPacketsOccupancy(int deviceNum, DataType activeCountDtype) {
    ScopedGpu scopedGpu(deviceNum);
    int activeBlocksPerMultiprocessor = 0;
    switch (activeCountDtype) {
        case DataType::UINT32:
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &activeBlocksPerMultiprocessor, embeddingForwardRowPacketsRaggedKernel<IndexT, uint4, uint32_t>, THREADS_PER_BLOCK, 0));
            break;
        case DataType::UINT64:
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &activeBlocksPerMultiprocessor, embeddingForwardRowPacketsRaggedKernel<IndexT, uint4, uint64_t>, THREADS_PER_BLOCK, 0));
            break;
        default:
            THOR_UNREACHABLE();
    }
    return gridForDeviceOccupancy(deviceNum, activeBlocksPerMultiprocessor);
}

bool isSupportedEmbeddingIndexDtype(DataType dtype) {
    switch (dtype) {
        case DataType::UINT8:
        case DataType::UINT16:
        case DataType::UINT32:
        case DataType::UINT64:
            return true;
        default:
            return false;
    }
}

bool isSupportedEmbeddingValueDtype(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

std::string dataTypeName(DataType dtype) { return TensorDescriptor::getElementTypeName(dtype); }

void validateDenseContiguous(const Tensor& tensor, const std::string& name) {
    if (!tensor.isDenseContiguous()) {
        throw std::invalid_argument("Embedding " + name + " tensor must be dense contiguous in this backend slice.");
    }
}

const char* generatedEmbeddingIndexTypeName(DataType dtype) {
    switch (dtype) {
        case DataType::UINT8:
            return "unsigned char";
        case DataType::UINT16:
            return "unsigned short";
        case DataType::UINT32:
            return "unsigned int";
        case DataType::UINT64:
            return "unsigned long long";
        default:
            throw std::runtime_error("Generated EmbeddingLookup kernel received unsupported index dtype: " + dataTypeName(dtype));
    }
}

const char* generatedEmbeddingValueTypeName(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "__half";
        case DataType::BF16:
            return "__nv_bfloat16";
        case DataType::FP32:
            return "float";
        default:
            throw std::runtime_error("Generated EmbeddingLookup kernel received unsupported value dtype: " + dataTypeName(dtype));
    }
}

std::string generatedEmbeddingValueIncludes(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return "#include <cuda_fp16.h>\n";
        case DataType::BF16:
            return "#include <cuda_bf16.h>\n";
        case DataType::FP32:
            return "";
        default:
            throw std::runtime_error("Generated EmbeddingLookup kernel received unsupported value dtype: " + dataTypeName(dtype));
    }
}

std::string generatedEmbeddingExtraArgs(const EmbeddingForwardEpilogue& epilogue, DataType valueDtype) {
    (void)valueDtype;
    std::ostringstream src;
    for (size_t i = 0; i < epilogue.extra_input_dtypes.size(); ++i) {
        src << ",\n    const " << generatedEmbeddingValueTypeName(epilogue.extra_input_dtypes[i]) << "* __restrict__ arg" << i;
    }
    return src.str();
}

// Operand element for output element `linear`, an operand broadcast to the output numpy-style (right-aligned; an axis
// of size 1 repeats). The dims are constants of the generated source, so the divisions fold.
std::string embeddingBroadcastIndexExpression(const std::vector<uint64_t>& outputDims,
                                              std::vector<uint64_t> operandDims,
                                              const std::string& what,
                                              const std::string& linear = "linear") {
    while (operandDims.size() > outputDims.size() && operandDims.front() == 1) {
        operandDims.erase(operandDims.begin());
    }
    if (operandDims.size() > outputDims.size()) {
        throw std::invalid_argument("Embedding epilogue " + what + " has more axes than the output.");
    }
    const size_t rank = outputDims.size();
    std::vector<uint64_t> aligned(rank, 1);
    std::copy(operandDims.begin(), operandDims.end(), aligned.begin() + static_cast<std::ptrdiff_t>(rank - operandDims.size()));
    for (size_t k = 0; k < rank; ++k) {
        if (aligned[k] != outputDims[k] && aligned[k] != 1) {
            throw std::invalid_argument("Embedding epilogue " + what + " does not broadcast to the output dimensions.");
        }
    }
    if (aligned == outputDims) {
        return "(" + linear + ")";
    }
    // Repeated along leading axes only: the operand is the output's trailing block.
    size_t first_kept = rank;
    while (first_kept > 0 && aligned[first_kept - 1] == outputDims[first_kept - 1]) {
        --first_kept;
    }
    if (std::all_of(aligned.begin(), aligned.begin() + static_cast<std::ptrdiff_t>(first_kept), [](uint64_t d) { return d == 1; })) {
        uint64_t block = 1;
        for (size_t k = first_kept; k < rank; ++k) {
            block *= outputDims[k];
        }
        return block == 1 ? std::string("0ull") : "(" + linear + " % " + std::to_string(block) + "ull)";
    }
    std::ostringstream index;
    index << "(0ull";
    uint64_t output_stride = 1;
    uint64_t operand_stride = 1;
    for (size_t k = rank; k-- > 0;) {
        if (aligned[k] != 1) {
            index << " + ((" << linear << " / " << output_stride << "ull) % " << outputDims[k] << "ull) * " << operand_stride << "ull";
            operand_stride *= aligned[k];
        }
        output_stride *= outputDims[k];
    }
    index << ")";
    return index.str();
}

// Each extra input's THOR_EMBEDDING_ARG<i>_INDEX for this output (prepareEmbeddingForwardImpl).
std::string embeddingArgumentIndexDefinitions(const EmbeddingForwardEpilogue& epilogue, const std::vector<uint64_t>& outputDims) {
    std::ostringstream src;
    for (size_t i = 0; i < epilogue.extra_input_dtypes.size(); ++i) {
        const std::vector<uint64_t>& dims = i < epilogue.extra_input_dims.size() && !epilogue.extra_input_dims[i].empty()
                                                ? epilogue.extra_input_dims[i]
                                                : outputDims;
        src << "#define THOR_EMBEDDING_ARG" << i << "_INDEX "
            << embeddingBroadcastIndexExpression(outputDims, dims, "input " + std::to_string(i)) << "\n";
    }
    return src.str();
}

// The include for each value dtype the kernel names, and the epilogue's argument index definitions.
std::string generatedEmbeddingPrologue(DataType valueDtype, const EmbeddingForwardEpilogue& epilogue) {
    std::ostringstream src;
    std::vector<DataType> dtypes = {valueDtype};
    for (DataType dtype : epilogue.extra_input_dtypes) {
        if (std::find(dtypes.begin(), dtypes.end(), dtype) == dtypes.end()) {
            dtypes.push_back(dtype);
        }
    }
    for (DataType dtype : dtypes) {
        src << generatedEmbeddingValueIncludes(dtype);
    }
    src << epilogue.argument_index_definitions;
    // The lookup's token for output token `token`: itself unless the output repeats the lookup (prepare defines it).
    src << "#ifndef THOR_EMBEDDING_LOOKUP_TOKEN\n#define THOR_EMBEDDING_LOOKUP_TOKEN (token)\n#endif\n";
    return src.str();
}

std::string generatedEmbeddingActiveExtentArg(const std::optional<RaggedRuntimeExtent>& runtimeExtent) {
    if (!runtimeExtent.has_value())
        return "";
    const DataType dtype = runtimeExtent->activeValueCount.getDataType();
    if (dtype == DataType::UINT32)
        return ",\n    const unsigned int* __restrict__ active_value_count";
    if (dtype == DataType::UINT64)
        return ",\n    const unsigned long long* __restrict__ active_value_count";
    throw std::invalid_argument("Ragged Embedding active-value count must use uint32 or uint64 storage.");
}

std::string generatedEmbeddingNumIndicesDeclaration(uint64_t maxNumIndices,
                                                    const std::optional<RaggedRuntimeExtent>& runtimeExtent) {
    std::ostringstream src;
    if (!runtimeExtent.has_value()) {
        src << "    constexpr unsigned long long NUM_INDICES = " << maxNumIndices << "ull;\n";
        return src.str();
    }

    if (runtimeExtent->elementsPerValue == 0) {
        throw std::invalid_argument("Ragged Embedding elements_per_value must be non-zero.");
    }
    src << "    constexpr unsigned long long MAX_NUM_INDICES = " << maxNumIndices << "ull;\n";
    src << "    constexpr unsigned long long ELEMENTS_PER_VALUE = " << runtimeExtent->elementsPerValue << "ull;\n";
    src << R"cuda(    const unsigned long long active_values = static_cast<unsigned long long>(*active_value_count);
    const unsigned long long active_indices =
        active_values <= MAX_NUM_INDICES / ELEMENTS_PER_VALUE ? active_values * ELEMENTS_PER_VALUE : MAX_NUM_INDICES;
    const unsigned long long NUM_INDICES = active_indices < MAX_NUM_INDICES ? active_indices : MAX_NUM_INDICES;
)cuda";
    return src.str();
}

std::string generatedEmbeddingEpilogueValue(const EmbeddingForwardEpilogue& epilogue) {
    return epilogue.enabled() ? epilogue.expression : std::string("v");
}

std::string generatedEmbeddingExactCommonPrefix(DataType indexDtype,
                                                DataType valueDtype,
                                                uint32_t elementsPerLane,
                                                uint64_t numIndices,
                                                uint64_t embeddingDim,
                                                uint64_t elementsPerWarpIteration,
                                                const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                const EmbeddingForwardEpilogue& epilogue) {
    std::ostringstream src;
    src << generatedEmbeddingPrologue(valueDtype, epilogue);
    src << R"cuda(
extern "C" __global__ void embedding_lookup(
    const )cuda"
        << generatedEmbeddingIndexTypeName(indexDtype) << R"cuda(* __restrict__ indices,
    const )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ weights,
    )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ output)cuda"
        << generatedEmbeddingActiveExtentArg(runtimeExtent)
        << generatedEmbeddingExtraArgs(epilogue, valueDtype) << R"cuda() {
    using ValueT = )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(;
    constexpr unsigned int WARP_SIZE_EMBEDDING = 32u;
    constexpr unsigned int WARPS_PER_BLOCK = 8u;
    constexpr unsigned int ELEMENTS_PER_LANE = )cuda"
        << elementsPerLane << R"cuda(u;
)cuda"
        << generatedEmbeddingNumIndicesDeclaration(numIndices, runtimeExtent) << R"cuda(
    constexpr unsigned long long EMBEDDING_DIM = )cuda"
        << embeddingDim << R"cuda(ull;
    constexpr unsigned long long ELEMENTS_PER_WARP_ITERATION = )cuda"
        << elementsPerWarpIteration << R"cuda(ull;

    struct alignas((ELEMENTS_PER_LANE * sizeof(ValueT) >= 16u) ? 16u : ELEMENTS_PER_LANE * sizeof(ValueT)) LaneVector {
        ValueT value[ELEMENTS_PER_LANE];
    };

    const unsigned int lane = threadIdx.x & (WARP_SIZE_EMBEDDING - 1u);
    const unsigned int warpInBlock = threadIdx.x >> 5;
    const unsigned long long globalWarp = static_cast<unsigned long long>(blockIdx.x) * WARPS_PER_BLOCK + warpInBlock;
    const unsigned long long totalWarps = static_cast<unsigned long long>(gridDim.x) * WARPS_PER_BLOCK;
)cuda";
    return src.str();
}

std::string generatedEmbeddingExactUncheckedNoPaddingSource(DataType indexDtype,
                                                            DataType valueDtype,
                                                            uint32_t elementsPerLane,
                                                            uint64_t numIndices,
                                                            uint64_t embeddingDim,
                                                            const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                            const EmbeddingForwardEpilogue& epilogue) {
    const uint64_t elementsPerWarpIteration = static_cast<uint64_t>(elementsPerLane) * WARP_SIZE_EMBEDDING;
    if (embeddingDim % elementsPerWarpIteration != 0) {
        throw std::runtime_error(
            "Generated EmbeddingLookup exact kernel requires embedding_dim to be a multiple of the warp iteration width.");
    }

    std::ostringstream src;
    src << generatedEmbeddingExactCommonPrefix(
        indexDtype, valueDtype, elementsPerLane, numIndices, embeddingDim, elementsPerWarpIteration, runtimeExtent, epilogue);
    if (!epilogue.enabled()) {
        src << R"cuda(
    for (unsigned long long token = globalWarp; token < NUM_INDICES; token += totalWarps) {
        const unsigned long long row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        const ValueT* __restrict__ rowBase = weights + row * EMBEDDING_DIM;
        ValueT* __restrict__ outBase = output + token * EMBEDDING_DIM;

        for (unsigned long long dimBase = 0; dimBase < EMBEDDING_DIM; dimBase += ELEMENTS_PER_WARP_ITERATION) {
            const unsigned long long laneBase = dimBase + static_cast<unsigned long long>(lane) * ELEMENTS_PER_LANE;
            const ValueT* __restrict__ srcPtr = rowBase + laneBase;
            ValueT* __restrict__ outPtr = outBase + laneBase;
            const LaneVector tmp = *reinterpret_cast<const LaneVector*>(srcPtr);
            *reinterpret_cast<LaneVector*>(outPtr) = tmp;
        }
    }
}
)cuda";
    } else {
        src << R"cuda(
    for (unsigned long long token = globalWarp; token < NUM_INDICES; token += totalWarps) {
        const unsigned long long row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        const ValueT* __restrict__ rowBase = weights + row * EMBEDDING_DIM;
        ValueT* __restrict__ outBase = output + token * EMBEDDING_DIM;

        for (unsigned long long dimBase = 0; dimBase < EMBEDDING_DIM; dimBase += ELEMENTS_PER_WARP_ITERATION) {
            const unsigned long long laneBase = dimBase + static_cast<unsigned long long>(lane) * ELEMENTS_PER_LANE;
            const unsigned long long linearBase = token * EMBEDDING_DIM + laneBase;
            const LaneVector tmp = *reinterpret_cast<const LaneVector*>(rowBase + laneBase);
            LaneVector out{};
            #pragma unroll
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long linear = linearBase + i;
                const float v = static_cast<float>(tmp.value[i]);
                out.value[i] = static_cast<ValueT>()cuda"
            << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
            }
            *reinterpret_cast<LaneVector*>(outBase + laneBase) = out;
        }
    }
}
)cuda";
    }
    return src.str();
}

std::string generatedEmbeddingExactPaddingSource(DataType indexDtype,
                                                 DataType valueDtype,
                                                 uint32_t elementsPerLane,
                                                 uint64_t numIndices,
                                                 uint64_t vocabularySize,
                                                 uint64_t embeddingDim,
                                                 uint64_t paddingIndex,
                                                 const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                 const EmbeddingForwardEpilogue& epilogue) {
    const uint64_t elementsPerWarpIteration = static_cast<uint64_t>(elementsPerLane) * WARP_SIZE_EMBEDDING;
    if (embeddingDim % elementsPerWarpIteration != 0) {
        throw std::runtime_error(
            "Generated EmbeddingLookup exact kernel requires embedding_dim to be a multiple of the warp iteration width.");
    }

    std::ostringstream src;
    src << generatedEmbeddingExactCommonPrefix(
        indexDtype, valueDtype, elementsPerLane, numIndices, embeddingDim, elementsPerWarpIteration, runtimeExtent, epilogue);
    src << R"cuda(
    constexpr unsigned long long VOCABULARY_SIZE = )cuda"
        << vocabularySize << R"cuda(ull;
    constexpr unsigned long long PADDING_INDEX = )cuda"
        << paddingIndex << R"cuda(ull;
)cuda";
    if (!epilogue.enabled()) {
        src << R"cuda(
    for (unsigned long long token = globalWarp; token < NUM_INDICES; token += totalWarps) {
        const unsigned long long row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        ValueT* __restrict__ outBase = output + token * EMBEDDING_DIM;

        if (row == PADDING_INDEX || row >= VOCABULARY_SIZE) {
            const LaneVector zero{};
            for (unsigned long long dimBase = 0; dimBase < EMBEDDING_DIM; dimBase += ELEMENTS_PER_WARP_ITERATION) {
                ValueT* __restrict__ outPtr = outBase + dimBase + static_cast<unsigned long long>(lane) * ELEMENTS_PER_LANE;
                *reinterpret_cast<LaneVector*>(outPtr) = zero;
            }
            continue;
        }

        const ValueT* __restrict__ rowBase = weights + row * EMBEDDING_DIM;
        for (unsigned long long dimBase = 0; dimBase < EMBEDDING_DIM; dimBase += ELEMENTS_PER_WARP_ITERATION) {
            const unsigned long long laneBase = dimBase + static_cast<unsigned long long>(lane) * ELEMENTS_PER_LANE;
            const ValueT* __restrict__ srcPtr = rowBase + laneBase;
            ValueT* __restrict__ outPtr = outBase + laneBase;
            const LaneVector tmp = *reinterpret_cast<const LaneVector*>(srcPtr);
            *reinterpret_cast<LaneVector*>(outPtr) = tmp;
        }
    }
}
)cuda";
    } else {
        src << R"cuda(
    for (unsigned long long token = globalWarp; token < NUM_INDICES; token += totalWarps) {
        const unsigned long long row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        const bool zeroRow = (row == PADDING_INDEX || row >= VOCABULARY_SIZE);
        ValueT* __restrict__ outBase = output + token * EMBEDDING_DIM;

        for (unsigned long long dimBase = 0; dimBase < EMBEDDING_DIM; dimBase += ELEMENTS_PER_WARP_ITERATION) {
            const unsigned long long laneBase = dimBase + static_cast<unsigned long long>(lane) * ELEMENTS_PER_LANE;
            const unsigned long long linearBase = token * EMBEDDING_DIM + laneBase;
            LaneVector out{};
            #pragma unroll
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long linear = linearBase + i;
                const float v = zeroRow ? 0.0f : static_cast<float>(weights[row * EMBEDDING_DIM + laneBase + i]);
                out.value[i] = static_cast<ValueT>()cuda"
            << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
            }
            *reinterpret_cast<LaneVector*>(outBase + laneBase) = out;
        }
    }
}
)cuda";
    }
    return src.str();
}

std::string generatedEmbeddingExactSource(DataType indexDtype,
                                          DataType valueDtype,
                                          uint32_t elementsPerLane,
                                          bool hasPaddingIndex,
                                          uint64_t numIndices,
                                          uint64_t vocabularySize,
                                          uint64_t embeddingDim,
                                          uint64_t paddingIndex,
                                          const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                          const EmbeddingForwardEpilogue& epilogue) {
    if (!hasPaddingIndex) {
        return generatedEmbeddingExactUncheckedNoPaddingSource(
            indexDtype, valueDtype, elementsPerLane, numIndices, embeddingDim, runtimeExtent, epilogue);
    }
    return generatedEmbeddingExactPaddingSource(
        indexDtype, valueDtype, elementsPerLane, numIndices, vocabularySize, embeddingDim, paddingIndex, runtimeExtent, epilogue);
}

uint32_t tinyEmbeddingGroupSize(uint64_t embeddingDim) {
    if (embeddingDim <= 1)
        return 1;
    if (embeddingDim <= 2)
        return 2;
    if (embeddingDim <= 4)
        return 4;
    if (embeddingDim <= 8)
        return 8;
    // For 16- and 32-wide rows, keep the tiny-D path packed by letting each
    // participating lane copy two contiguous elements.  This doubles the number
    // of independent rows handled by each physical warp compared with the
    // scalar-per-lane variant while preserving contiguous per-row memory access.
    if (embeddingDim <= 16)
        return 8;
    if (embeddingDim <= 32)
        return 16;
    return 0;
}

uint32_t tinyEmbeddingElementsPerLane(uint64_t embeddingDim, uint32_t groupSize) {
    if (groupSize == 0) {
        return 0;
    }
    const uint64_t elementsPerLane = (embeddingDim + groupSize - 1) / groupSize;
    if (elementsPerLane == 0 || elementsPerLane > 2) {
        return 0;
    }
    return static_cast<uint32_t>(elementsPerLane);
}

std::string generatedEmbeddingTinyCommonPrefix(DataType indexDtype,
                                               DataType valueDtype,
                                               uint64_t numIndices,
                                               uint64_t embeddingDim,
                                               uint32_t groupSize,
                                               uint32_t elementsPerLane,
                                               const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                               const EmbeddingForwardEpilogue& epilogue) {
    if (groupSize == 0 || groupSize > WARP_SIZE_EMBEDDING || (WARP_SIZE_EMBEDDING % groupSize) != 0) {
        throw std::runtime_error("Generated tiny EmbeddingLookup kernel requires a power-of-two group size that divides warp size.");
    }
    if (elementsPerLane == 0 || elementsPerLane > 2) {
        throw std::runtime_error("Generated tiny EmbeddingLookup kernel requires one or two elements per lane.");
    }
    if (embeddingDim == 0 || embeddingDim > static_cast<uint64_t>(groupSize) * elementsPerLane) {
        throw std::runtime_error("Generated tiny EmbeddingLookup kernel requires 0 < embedding_dim <= group_size * elements_per_lane.");
    }

    std::ostringstream src;
    src << generatedEmbeddingPrologue(valueDtype, epilogue);
    src << R"cuda(
extern "C" __global__ void embedding_lookup(
    const )cuda"
        << generatedEmbeddingIndexTypeName(indexDtype) << R"cuda(* __restrict__ indices,
    const )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ weights,
    )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ output)cuda"
        << generatedEmbeddingActiveExtentArg(runtimeExtent)
        << generatedEmbeddingExtraArgs(epilogue, valueDtype) << R"cuda() {
    using ValueT = )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(;
    constexpr unsigned int WARP_SIZE_EMBEDDING = 32u;
    constexpr unsigned int WARPS_PER_BLOCK = 8u;
    constexpr unsigned int GROUP_SIZE = )cuda"
        << groupSize << R"cuda(u;
    constexpr unsigned int GROUPS_PER_WARP = WARP_SIZE_EMBEDDING / GROUP_SIZE;
    constexpr unsigned int ELEMENTS_PER_LANE = )cuda"
        << elementsPerLane << R"cuda(u;
)cuda"
        << generatedEmbeddingNumIndicesDeclaration(numIndices, runtimeExtent) << R"cuda(
    constexpr unsigned long long EMBEDDING_DIM = )cuda"
        << embeddingDim << R"cuda(ull;

    struct alignas((ELEMENTS_PER_LANE * sizeof(ValueT) >= 16u) ? 16u : ELEMENTS_PER_LANE * sizeof(ValueT)) LaneVector {
        ValueT value[ELEMENTS_PER_LANE];
    };

    const unsigned int lane = threadIdx.x & (WARP_SIZE_EMBEDDING - 1u);
    const unsigned int warpInBlock = threadIdx.x >> 5;
    const unsigned int logicalLane = lane % GROUP_SIZE;
    const unsigned int groupInWarp = lane / GROUP_SIZE;
    const unsigned long long globalGroup = static_cast<unsigned long long>(blockIdx.x) * WARPS_PER_BLOCK * GROUPS_PER_WARP +
                                           static_cast<unsigned long long>(warpInBlock) * GROUPS_PER_WARP + groupInWarp;
    const unsigned long long totalGroups = static_cast<unsigned long long>(gridDim.x) * WARPS_PER_BLOCK * GROUPS_PER_WARP;
)cuda";
    if (groupSize == WARP_SIZE_EMBEDDING) {
        src << R"cuda(    const unsigned int groupMask = 0xffffffffu;
)cuda";
    } else {
        src << R"cuda(    const unsigned int groupMask = ((1u << GROUP_SIZE) - 1u) << (groupInWarp * GROUP_SIZE);
)cuda";
    }
    return src.str();
}

std::string generatedEmbeddingTinyUncheckedNoPaddingSource(
    DataType indexDtype,
    DataType valueDtype,
    uint64_t numIndices,
    uint64_t embeddingDim,
    const std::optional<RaggedRuntimeExtent>& runtimeExtent,
    const EmbeddingForwardEpilogue& epilogue) {
    const uint32_t groupSize = tinyEmbeddingGroupSize(embeddingDim);
    const uint32_t elementsPerLane = tinyEmbeddingElementsPerLane(embeddingDim, groupSize);
    if (groupSize == 0 || elementsPerLane == 0) {
        throw std::runtime_error("Generated tiny EmbeddingLookup kernel requires embedding_dim <= 32.");
    }

    std::ostringstream src;
    src << generatedEmbeddingTinyCommonPrefix(
        indexDtype, valueDtype, numIndices, embeddingDim, groupSize, elementsPerLane, runtimeExtent, epilogue);
    if (!epilogue.enabled()) {
        src << R"cuda(
    for (unsigned long long token = globalGroup; token < NUM_INDICES; token += totalGroups) {
        unsigned long long row = 0ull;
        if (logicalLane == 0u) {
            row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        }
        row = __shfl_sync(groupMask, row, groupInWarp * GROUP_SIZE);

        const unsigned long long laneBase = static_cast<unsigned long long>(logicalLane) * ELEMENTS_PER_LANE;
        if constexpr (EMBEDDING_DIM == static_cast<unsigned long long>(GROUP_SIZE) * ELEMENTS_PER_LANE) {
            const LaneVector tmp = *reinterpret_cast<const LaneVector*>(weights + row * EMBEDDING_DIM + laneBase);
            *reinterpret_cast<LaneVector*>(output + token * EMBEDDING_DIM + laneBase) = tmp;
        } else {
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long dim = laneBase + i;
                if (dim < EMBEDDING_DIM) {
                    output[token * EMBEDDING_DIM + dim] = weights[row * EMBEDDING_DIM + dim];
                }
            }
        }
    }
}
)cuda";
    } else {
        src << R"cuda(
    for (unsigned long long token = globalGroup; token < NUM_INDICES; token += totalGroups) {
        unsigned long long row = 0ull;
        if (logicalLane == 0u) {
            row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        }
        row = __shfl_sync(groupMask, row, groupInWarp * GROUP_SIZE);

        const unsigned long long laneBase = static_cast<unsigned long long>(logicalLane) * ELEMENTS_PER_LANE;
        const unsigned long long linearBase = token * EMBEDDING_DIM + laneBase;
        if constexpr (EMBEDDING_DIM == static_cast<unsigned long long>(GROUP_SIZE) * ELEMENTS_PER_LANE) {
            const LaneVector tmp = *reinterpret_cast<const LaneVector*>(weights + row * EMBEDDING_DIM + laneBase);
            LaneVector out{};
            #pragma unroll
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long linear = linearBase + i;
                const float v = static_cast<float>(tmp.value[i]);
                out.value[i] = static_cast<ValueT>()cuda"
            << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
            }
            *reinterpret_cast<LaneVector*>(output + token * EMBEDDING_DIM + laneBase) = out;
        } else {
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long dim = laneBase + i;
                if (dim < EMBEDDING_DIM) {
                    const unsigned long long linear = token * EMBEDDING_DIM + dim;
                    const float v = static_cast<float>(weights[row * EMBEDDING_DIM + dim]);
                    output[linear] = static_cast<ValueT>()cuda"
            << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
                }
            }
        }
    }
}
)cuda";
    }
    return src.str();
}

std::string generatedEmbeddingTinyPaddingSource(DataType indexDtype,
                                                DataType valueDtype,
                                                uint64_t numIndices,
                                                uint64_t vocabularySize,
                                                uint64_t embeddingDim,
                                                uint64_t paddingIndex,
                                                const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                const EmbeddingForwardEpilogue& epilogue) {
    const uint32_t groupSize = tinyEmbeddingGroupSize(embeddingDim);
    const uint32_t elementsPerLane = tinyEmbeddingElementsPerLane(embeddingDim, groupSize);
    if (groupSize == 0 || elementsPerLane == 0) {
        throw std::runtime_error("Generated tiny EmbeddingLookup kernel requires embedding_dim <= 32.");
    }

    std::ostringstream src;
    src << generatedEmbeddingTinyCommonPrefix(
        indexDtype, valueDtype, numIndices, embeddingDim, groupSize, elementsPerLane, runtimeExtent, epilogue);
    src << R"cuda(
    constexpr unsigned long long VOCABULARY_SIZE = )cuda"
        << vocabularySize << R"cuda(ull;
    constexpr unsigned long long PADDING_INDEX = )cuda"
        << paddingIndex << R"cuda(ull;
)cuda";
    if (!epilogue.enabled()) {
        src << R"cuda(
    for (unsigned long long token = globalGroup; token < NUM_INDICES; token += totalGroups) {
        unsigned long long row = 0ull;
        if (logicalLane == 0u) {
            row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        }
        row = __shfl_sync(groupMask, row, groupInWarp * GROUP_SIZE);

        const unsigned long long laneBase = static_cast<unsigned long long>(logicalLane) * ELEMENTS_PER_LANE;
        ValueT* __restrict__ outBase = output + token * EMBEDDING_DIM;
        if (row == PADDING_INDEX || row >= VOCABULARY_SIZE) {
            const LaneVector zero{};
            if constexpr (EMBEDDING_DIM == static_cast<unsigned long long>(GROUP_SIZE) * ELEMENTS_PER_LANE) {
                *reinterpret_cast<LaneVector*>(outBase + laneBase) = zero;
            } else {
                for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                    const unsigned long long dim = laneBase + i;
                    if (dim < EMBEDDING_DIM) {
                        outBase[dim] = ValueT{};
                    }
                }
            }
        } else if constexpr (EMBEDDING_DIM == static_cast<unsigned long long>(GROUP_SIZE) * ELEMENTS_PER_LANE) {
            const LaneVector tmp = *reinterpret_cast<const LaneVector*>(weights + row * EMBEDDING_DIM + laneBase);
            *reinterpret_cast<LaneVector*>(outBase + laneBase) = tmp;
        } else {
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long dim = laneBase + i;
                if (dim < EMBEDDING_DIM) {
                    outBase[dim] = weights[row * EMBEDDING_DIM + dim];
                }
            }
        }
    }
}
)cuda";
    } else {
        src << R"cuda(
    for (unsigned long long token = globalGroup; token < NUM_INDICES; token += totalGroups) {
        unsigned long long row = 0ull;
        if (logicalLane == 0u) {
            row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
        }
        row = __shfl_sync(groupMask, row, groupInWarp * GROUP_SIZE);

        const bool zeroRow = (row == PADDING_INDEX || row >= VOCABULARY_SIZE);
        const unsigned long long laneBase = static_cast<unsigned long long>(logicalLane) * ELEMENTS_PER_LANE;
        const unsigned long long linearBase = token * EMBEDDING_DIM + laneBase;
        ValueT* __restrict__ outBase = output + token * EMBEDDING_DIM;
        if constexpr (EMBEDDING_DIM == static_cast<unsigned long long>(GROUP_SIZE) * ELEMENTS_PER_LANE) {
            LaneVector out{};
            #pragma unroll
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long linear = linearBase + i;
                const float v = zeroRow ? 0.0f : static_cast<float>(weights[row * EMBEDDING_DIM + laneBase + i]);
                out.value[i] = static_cast<ValueT>()cuda"
            << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
            }
            *reinterpret_cast<LaneVector*>(outBase + laneBase) = out;
        } else {
            for (unsigned int i = 0; i < ELEMENTS_PER_LANE; ++i) {
                const unsigned long long dim = laneBase + i;
                if (dim < EMBEDDING_DIM) {
                    const unsigned long long linear = token * EMBEDDING_DIM + dim;
                    const float v = zeroRow ? 0.0f : static_cast<float>(weights[row * EMBEDDING_DIM + dim]);
                    outBase[dim] = static_cast<ValueT>()cuda"
            << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
                }
            }
        }
    }
}
)cuda";
    }
    return src.str();
}

std::string generatedEmbeddingTinySource(DataType indexDtype,
                                         DataType valueDtype,
                                         bool hasPaddingIndex,
                                         uint64_t numIndices,
                                         uint64_t vocabularySize,
                                         uint64_t embeddingDim,
                                         uint64_t paddingIndex,
                                         const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                         const EmbeddingForwardEpilogue& epilogue) {
    if (!hasPaddingIndex) {
        return generatedEmbeddingTinyUncheckedNoPaddingSource(indexDtype, valueDtype, numIndices, embeddingDim, runtimeExtent, epilogue);
    }
    return generatedEmbeddingTinyPaddingSource(
        indexDtype, valueDtype, numIndices, vocabularySize, embeddingDim, paddingIndex, runtimeExtent, epilogue);
}

void ensureCudaContextCurrentForGeneratedEmbedding(int deviceNum) {
    CU_CHECK(cuInit(0));

    CUdevice device;
    CU_CHECK(cuDeviceGet(&device, deviceNum));

    CUcontext ctx = nullptr;
    CU_CHECK(cuCtxGetCurrent(&ctx));

    if (ctx == nullptr) {
        CUcontext primary;
        CU_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
        CU_CHECK(cuCtxSetCurrent(primary));
        ScopedGpu::noteCurrentDevice(deviceNum);
        return;
    }

    CUdevice currentDevice;
    CU_CHECK(cuCtxGetDevice(&currentDevice));
    if (static_cast<int>(currentDevice) != deviceNum) {
        CUcontext primary;
        CU_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
        CU_CHECK(cuCtxSetCurrent(primary));
        ScopedGpu::noteCurrentDevice(deviceNum);
    }
}

uint32_t gridForGeneratedRaggedEmbeddingOccupancy(const GeneratedEmbeddingKernel& kernel) {
    ScopedGpu scopedGpu(kernel.device_num);
    ensureCudaContextCurrentForGeneratedEmbedding(kernel.device_num);

    int activeBlocksPerMultiprocessor = 0;
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
        &activeBlocksPerMultiprocessor, kernel.kernel, THREADS_PER_BLOCK, 0));
    return gridForDeviceOccupancy(kernel.device_num, activeBlocksPerMultiprocessor);
}

std::vector<char> compileGeneratedEmbeddingSourceToCubin(const std::string& source,
                                                         const std::string& kernelName,
                                                         int deviceNum,
                                                         uint32_t numKernelInputs) {
    if constexpr (PRINT_GENERATED_EMBEDDING_KERNELS) {
        std::fprintf(
            stdout,
            "\n===== Generated EmbeddingLookup CUDA source begin =====\n%s\n===== Generated EmbeddingLookup CUDA source end =====\n",
            source.c_str());
        std::fflush(stdout);
    }

    return compileEmbeddingForwardCudaKernelToCubin(source, kernelName, deviceNum, numKernelInputs);
}

std::mutex generated_embedding_kernel_cache_mutex;
std::unordered_map<std::string, std::shared_ptr<GeneratedEmbeddingKernel>> generated_embedding_kernel_cache;

std::shared_ptr<GeneratedEmbeddingKernel> lookupGeneratedEmbeddingKernel(const std::string& key) {
    std::lock_guard<std::mutex> lock(generated_embedding_kernel_cache_mutex);
    auto it = generated_embedding_kernel_cache.find(key);
    if (it == generated_embedding_kernel_cache.end()) {
        return nullptr;
    }
    return it->second;
}

void insertGeneratedEmbeddingKernel(const std::string& key, const std::shared_ptr<GeneratedEmbeddingKernel>& compiled) {
    std::lock_guard<std::mutex> lock(generated_embedding_kernel_cache_mutex);
    generated_embedding_kernel_cache[key] = compiled;
}

// One generated lookup kernel, compiled once per (source, device): the source holds every shape and dtype it uses.
std::shared_ptr<GeneratedEmbeddingKernel> compileGeneratedEmbeddingKernel(const std::string& source,
                                                                          const char* family,
                                                                          int deviceNum,
                                                                          const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                          const EmbeddingForwardEpilogue& epilogue) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceNum));

    std::ostringstream key;
    key << "embedding_lookup_generated_" << family << ":v7\n";
    key << "sm=" << prop.major << prop.minor << "\n";
    key << "device=" << deviceNum << "\n";
    key << source;

    const std::string cacheKey = key.str();
    if (auto hit = lookupGeneratedEmbeddingKernel(cacheKey)) {
        return hit;
    }

    ScopedGpu scopedGpu(deviceNum);
    ensureCudaContextCurrentForGeneratedEmbedding(deviceNum);

    std::vector<char> cubin = compileGeneratedEmbeddingSourceToCubin(
        source,
        "embedding_lookup",
        deviceNum,
        static_cast<uint32_t>(3 + (runtimeExtent.has_value() ? 1 : 0) + epilogue.extra_input_dtypes.size()));

    auto compiled = std::make_shared<GeneratedEmbeddingKernel>();
    compiled->cache_key = cacheKey;
    compiled->device_num = deviceNum;
    {
        // Lazy loading allocates at cuModuleGetFunction, so the census measures both.
        ThorImplementation::ScopedGpuModuleLoadMeasurement moduleLoadMeasurement;
        compiled->module = LoadedCudaModule::load(cubin, deviceNum);
        compiled->kernel = compiled->module.function("embedding_lookup");
    }

    insertGeneratedEmbeddingKernel(cacheKey, compiled);
    return compiled;
}

std::shared_ptr<GeneratedEmbeddingKernel> compileGeneratedEmbeddingExactKernel(DataType indexDtype,
                                                                               DataType valueDtype,
                                                                               uint32_t elementsPerLane,
                                                                               bool hasPaddingIndex,
                                                                               uint64_t numIndices,
                                                                               uint64_t vocabularySize,
                                                                               uint64_t embeddingDim,
                                                                               uint64_t paddingIndex,
                                                                               int deviceNum,
                                                                               const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                               const EmbeddingForwardEpilogue& epilogue) {
    const std::string source = generatedEmbeddingExactSource(indexDtype,
                                                             valueDtype,
                                                             elementsPerLane,
                                                             hasPaddingIndex,
                                                             numIndices,
                                                             vocabularySize,
                                                             embeddingDim,
                                                             paddingIndex,
                                                             runtimeExtent,
                                                             epilogue);
    return compileGeneratedEmbeddingKernel(source, "exact", deviceNum, runtimeExtent, epilogue);
}

std::shared_ptr<GeneratedEmbeddingKernel> compileGeneratedEmbeddingTinyKernel(DataType indexDtype,
                                                                              DataType valueDtype,
                                                                              bool hasPaddingIndex,
                                                                              uint64_t numIndices,
                                                                              uint64_t vocabularySize,
                                                                              uint64_t embeddingDim,
                                                                              uint64_t paddingIndex,
                                                                              int deviceNum,
                                                                              const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                              const EmbeddingForwardEpilogue& epilogue) {
    const std::string source = generatedEmbeddingTinySource(
        indexDtype, valueDtype, hasPaddingIndex, numIndices, vocabularySize, embeddingDim, paddingIndex, runtimeExtent, epilogue);
    return compileGeneratedEmbeddingKernel(source, "tiny", deviceNum, runtimeExtent, epilogue);
}

// A lookup with an epilogue on a row whose width is not a whole number of warp chunks (over 32 elements: 48, 100, 300,
// 1000, ...): the row-packets copy (copyEmbeddingRowPackets) generated with the epilogue. A token gets 1 << LANES_LOG2
// lanes; lane l takes packets l, l + lanes, ... of the row, each PACKET_BYTES (the largest power of two up to 16 that
// divides the row's bytes and both base addresses), and applies the epilogue to its elements in registers. A row at
// or past the vocabulary, or the padding row, reads as zeros. Output tokens map to the lookup's through
// THOR_EMBEDDING_LOOKUP_TOKEN.
std::string generatedEmbeddingRowPacketsEpilogueSource(DataType indexDtype,
                                                       DataType valueDtype,
                                                       bool hasPaddingIndex,
                                                       uint64_t numTokens,
                                                       uint64_t vocabularySize,
                                                       uint64_t embeddingDim,
                                                       uint64_t paddingIndex,
                                                       uint32_t packetBytes,
                                                       uint32_t lanesLog2,
                                                       const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                       const EmbeddingForwardEpilogue& epilogue) {
    std::ostringstream src;
    src << generatedEmbeddingPrologue(valueDtype, epilogue);
    src << R"cuda(
extern "C" __global__ void embedding_lookup(
    const )cuda"
        << generatedEmbeddingIndexTypeName(indexDtype) << R"cuda(* __restrict__ indices,
    const )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ weights,
    )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ output)cuda"
        << generatedEmbeddingActiveExtentArg(runtimeExtent) << generatedEmbeddingExtraArgs(epilogue, valueDtype) << R"cuda() {
    using ValueT = )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(;
    constexpr unsigned int THREADS_PER_BLOCK = 256u;
    constexpr unsigned int PACKET_BYTES = )cuda"
        << packetBytes << R"cuda(u;
    constexpr unsigned int PACKET_ELEMENTS = PACKET_BYTES / sizeof(ValueT);
    constexpr unsigned int LANES_LOG2 = )cuda"
        << lanesLog2 << R"cuda(u;
    constexpr unsigned long long EMBEDDING_DIM = )cuda"
        << embeddingDim << R"cuda(ull;
    constexpr unsigned long long PACKETS_PER_ROW = EMBEDDING_DIM / PACKET_ELEMENTS;
    constexpr unsigned long long VOCABULARY_SIZE = )cuda"
        << vocabularySize << R"cuda(ull;
    constexpr unsigned long long PADDING_INDEX = )cuda"
        << paddingIndex << R"cuda(ull;
    (void)PADDING_INDEX;
)cuda"
        << generatedEmbeddingNumIndicesDeclaration(numTokens, runtimeExtent) << R"cuda(
    struct alignas(PACKET_BYTES) Packet {
        ValueT value[PACKET_ELEMENTS];
    };

    const unsigned long long thread = static_cast<unsigned long long>(blockIdx.x) * THREADS_PER_BLOCK + threadIdx.x;
    const unsigned long long lanes = 1ull << LANES_LOG2;
    const unsigned long long lane = thread & (lanes - 1ull);
    const unsigned long long tokenStride = (static_cast<unsigned long long>(gridDim.x) * THREADS_PER_BLOCK) >> LANES_LOG2;
    for (unsigned long long token = thread >> LANES_LOG2; token < NUM_INDICES; token += tokenStride) {
        const unsigned long long row = static_cast<unsigned long long>(indices[THOR_EMBEDDING_LOOKUP_TOKEN]);
)cuda";
    src << (hasPaddingIndex ? "        const bool zeroRow = row >= VOCABULARY_SIZE || row == PADDING_INDEX;\n"
                            : "        const bool zeroRow = row >= VOCABULARY_SIZE;\n");
    src << R"cuda(        const Packet* __restrict__ rowBase = reinterpret_cast<const Packet*>(weights + (zeroRow ? 0ull : row) * EMBEDDING_DIM);
        Packet* __restrict__ outBase = reinterpret_cast<Packet*>(output + token * EMBEDDING_DIM);
        for (unsigned long long packet = lane; packet < PACKETS_PER_ROW; packet += lanes) {
            const Packet tmp = zeroRow ? Packet{} : rowBase[packet];
            Packet out;
            #pragma unroll
            for (unsigned int i = 0; i < PACKET_ELEMENTS; ++i) {
                const unsigned long long linear = token * EMBEDDING_DIM + packet * PACKET_ELEMENTS + i;
                const float v = static_cast<float>(tmp.value[i]);
                out.value[i] = static_cast<ValueT>()cuda"
        << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
            }
            outBase[packet] = out;
        }
    }
}
)cuda";
    return src.str();
}

// A lookup with an epilogue that the row-shaped kernels do not cover: a row width that is not a whole number of warp
// chunks (over 32), or an output larger than the lookup (an epilogue input with an axis the lookup repeats along). One
// thread per output element: the lookup element is the output element broadcast back (THOR_EMBEDDING_LOOKUP_INDEX).
std::string generatedEmbeddingElementwiseEpilogueSource(DataType indexDtype,
                                                        DataType valueDtype,
                                                        bool hasPaddingIndex,
                                                        uint64_t vocabularySize,
                                                        uint64_t embeddingDim,
                                                        uint64_t paddingIndex,
                                                        const std::vector<uint64_t>& lookupDims,
                                                        const std::vector<uint64_t>& outputDims,
                                                        const EmbeddingForwardEpilogue& epilogue) {
    uint64_t outputElements = 1;
    for (uint64_t d : outputDims) {
        outputElements *= d;
    }
    std::ostringstream src;
    src << generatedEmbeddingPrologue(valueDtype, epilogue);
    src << "#define THOR_EMBEDDING_LOOKUP_INDEX " << embeddingBroadcastIndexExpression(outputDims, lookupDims, "lookup") << "\n";
    src << R"cuda(
extern "C" __global__ void embedding_lookup(
    const )cuda"
        << generatedEmbeddingIndexTypeName(indexDtype) << R"cuda(* __restrict__ indices,
    const )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ weights,
    )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(* __restrict__ output)cuda"
        << generatedEmbeddingExtraArgs(epilogue, valueDtype) << R"cuda() {
    using ValueT = )cuda"
        << generatedEmbeddingValueTypeName(valueDtype) << R"cuda(;
    constexpr unsigned long long EMBEDDING_DIM = )cuda"
        << embeddingDim << R"cuda(ull;
    constexpr unsigned long long VOCABULARY_SIZE = )cuda"
        << vocabularySize << R"cuda(ull;
    constexpr unsigned long long PADDING_INDEX = )cuda"
        << paddingIndex << R"cuda(ull;
    constexpr unsigned long long OUTPUT_ELEMENTS = )cuda"
        << outputElements << R"cuda(ull;
    (void)VOCABULARY_SIZE;
    (void)PADDING_INDEX;
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long linear = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; linear < OUTPUT_ELEMENTS;
         linear += stride) {
        const unsigned long long element = THOR_EMBEDDING_LOOKUP_INDEX;
        const unsigned long long token = element / EMBEDDING_DIM;
        const unsigned long long row = static_cast<unsigned long long>(indices[token]);
        const unsigned long long dim = element - token * EMBEDDING_DIM;
)cuda";
    if (hasPaddingIndex) {
        src << R"cuda(        const bool zeroRow = row == PADDING_INDEX || row >= VOCABULARY_SIZE;
        const float v = zeroRow ? 0.0f : static_cast<float>(weights[row * EMBEDDING_DIM + dim]);
)cuda";
    } else {
        src << R"cuda(        const float v = static_cast<float>(weights[row * EMBEDDING_DIM + dim]);
)cuda";
    }
    src << "        output[linear] = static_cast<ValueT>(" << generatedEmbeddingEpilogueValue(epilogue) << R"cuda();
    }
}
)cuda";
    return src.str();
}

void launchPreparedGeneratedEmbeddingForward(const PreparedEmbeddingForward& prepared,
                                             const Tensor& indices,
                                             const Tensor& weights,
                                             Tensor& output,
                                             Stream stream,
                                             const std::vector<Tensor>& epilogue_inputs) {
    if (epilogue_inputs.size() != prepared.epilogue.extra_input_dtypes.size()) {
        throw std::runtime_error("Prepared EmbeddingLookup epilogue received the wrong number of tensor inputs.");
    }
    if (epilogue_inputs.size() > 16) {
        throw std::runtime_error("Prepared EmbeddingLookup epilogue supports at most 16 extra tensor inputs.");
    }
    void* indicesPtr = const_cast<void*>(indices.getMemPtr<void>());
    void* weightsPtr = const_cast<void*>(weights.getMemPtr<void>());
    void* outputPtr = output.getMemPtr<void>();
    if (prepared.packet_bytes != 0 && ((reinterpret_cast<uintptr_t>(weightsPtr) | reinterpret_cast<uintptr_t>(outputPtr)) %
                                       prepared.packet_bytes) != 0) {
        throw std::runtime_error("EmbeddingLookup row-packets kernel launched on tensors not aligned to its packets.");
    }
    void* activeValueCountPtr = nullptr;
    std::array<void*, 16> epiloguePtrs{};
    std::array<void*, 20> kernelArgs{};
    kernelArgs[0] = &indicesPtr;
    kernelArgs[1] = &weightsPtr;
    kernelArgs[2] = &outputPtr;
    size_t nextArg = 3;
    if (prepared.ragged_runtime_extent.has_value()) {
        activeValueCountPtr = const_cast<void*>(prepared.ragged_runtime_extent->activeValueCount.address());
        kernelArgs[nextArg++] = &activeValueCountPtr;
    }
    for (size_t i = 0; i < epilogue_inputs.size(); ++i) {
        epiloguePtrs[i] = const_cast<void*>(epilogue_inputs[i].getMemPtr<void>());
        kernelArgs[nextArg + i] = &epiloguePtrs[i];
    }

    ScopedGpu scopedGpu(prepared.device_num);
    CU_CHECK(cuLaunchKernel(prepared.generated_kernel->kernel,
                            prepared.grid_blocks,
                            1,
                            1,
                            THREADS_PER_BLOCK,
                            1,
                            1,
                            0,
                            reinterpret_cast<CUstream>(stream.getStream()),
                            kernelArgs.data(),
                            nullptr));
}

// The row-packets launch of a prepared lookup: the packet is chosen from the launch's own tensors.
struct EmbeddingRowPacketsLaunch {
    uint32_t packetBytes = 0;
    uint64_t packetsPerRow = 0;
    uint32_t lanesLog2 = 0;
};

template <typename ValueT>
EmbeddingRowPacketsLaunch embeddingRowPacketsLaunchFor(const PreparedEmbeddingForward& prepared, const Tensor& weights, const Tensor& output) {
    THOR_THROW_IF_FALSE(prepared.embedding_dim <= std::numeric_limits<uint64_t>::max() / sizeof(ValueT));
    const uint64_t rowBytes = prepared.embedding_dim * sizeof(ValueT);
    EmbeddingRowPacketsLaunch launch;
    launch.packetBytes = embeddingRowPacketBytes(rowBytes, weights.getMemPtr(), output.getMemPtr());
    THOR_THROW_IF_FALSE(launch.packetBytes >= sizeof(ValueT));
    launch.packetsPerRow = rowBytes / launch.packetBytes;
    launch.lanesLog2 = embeddingRowLanesLog2(launch.packetsPerRow);
    return launch;
}

template <typename IndexT, typename PacketT, typename ActiveCountT>
void launchEmbeddingRowPacketsRagged(const PreparedEmbeddingForward& prepared,
                                     const EmbeddingRowPacketsLaunch& launch,
                                     const Tensor& indices,
                                     const Tensor& weights,
                                     Tensor& output,
                                     Stream stream) {
    const RaggedRuntimeExtent& extent = prepared.ragged_runtime_extent.value();
    embeddingForwardRowPacketsRaggedKernel<IndexT, PacketT, ActiveCountT>
        <<<prepared.grid_blocks, THREADS_PER_BLOCK, 0, stream.getStream()>>>(indices.getMemPtr<IndexT>(),
                                                                             static_cast<const PacketT*>(weights.getMemPtr()),
                                                                             static_cast<PacketT*>(output.getMemPtr()),
                                                                             extent.activeValueCount.pointer<ActiveCountT>(),
                                                                             prepared.num_indices,
                                                                             extent.elementsPerValue,
                                                                             prepared.vocabulary_size,
                                                                             launch.packetsPerRow,
                                                                             prepared.padding_index,
                                                                             prepared.has_padding_index,
                                                                             launch.lanesLog2);
    CUDA_CHECK(cudaPeekAtLastError());
}

template <typename IndexT, typename PacketT>
void launchEmbeddingRowPacketsRaggedByCount(const PreparedEmbeddingForward& prepared,
                                            const EmbeddingRowPacketsLaunch& launch,
                                            const Tensor& indices,
                                            const Tensor& weights,
                                            Tensor& output,
                                            Stream stream) {
    switch (prepared.ragged_runtime_extent->activeValueCount.getDataType()) {
        case DataType::UINT32:
            launchEmbeddingRowPacketsRagged<IndexT, PacketT, uint32_t>(prepared, launch, indices, weights, output, stream);
            return;
        case DataType::UINT64:
            launchEmbeddingRowPacketsRagged<IndexT, PacketT, uint64_t>(prepared, launch, indices, weights, output, stream);
            return;
        default:
            THOR_UNREACHABLE();
    }
}

template <typename IndexT, typename ValueT>
void launchPreparedRowPacketsEmbeddingForwardRagged(const PreparedEmbeddingForward& prepared,
                                                    const Tensor& indices,
                                                    const Tensor& weights,
                                                    Tensor& output,
                                                    Stream stream,
                                                    const std::vector<Tensor>&) {
    THOR_THROW_IF_FALSE(prepared.ragged_runtime_extent.has_value());
    const EmbeddingRowPacketsLaunch launch = embeddingRowPacketsLaunchFor<ValueT>(prepared, weights, output);
    switch (launch.packetBytes) {
        case 16:
            launchEmbeddingRowPacketsRaggedByCount<IndexT, uint4>(prepared, launch, indices, weights, output, stream);
            return;
        case 8:
            launchEmbeddingRowPacketsRaggedByCount<IndexT, uint64_t>(prepared, launch, indices, weights, output, stream);
            return;
        case 4:
            launchEmbeddingRowPacketsRaggedByCount<IndexT, uint32_t>(prepared, launch, indices, weights, output, stream);
            return;
        case 2:
            launchEmbeddingRowPacketsRaggedByCount<IndexT, uint16_t>(prepared, launch, indices, weights, output, stream);
            return;
        default:
            THOR_UNREACHABLE();
    }
}

template <typename IndexT, typename PacketT>
void launchEmbeddingRowPackets(const PreparedEmbeddingForward& prepared,
                               const EmbeddingRowPacketsLaunch& launch,
                               const Tensor& indices,
                               const Tensor& weights,
                               Tensor& output,
                               Stream stream) {
    embeddingForwardRowPacketsKernel<IndexT, PacketT>
        <<<gridForRowPackets(prepared.num_indices, launch.lanesLog2), THREADS_PER_BLOCK, 0, stream.getStream()>>>(
            indices.getMemPtr<IndexT>(),
            static_cast<const PacketT*>(weights.getMemPtr()),
            static_cast<PacketT*>(output.getMemPtr()),
            prepared.num_indices,
            prepared.vocabulary_size,
            launch.packetsPerRow,
            prepared.padding_index,
            prepared.has_padding_index,
            launch.lanesLog2);
    CUDA_CHECK(cudaPeekAtLastError());
}

template <typename IndexT, typename ValueT>
void launchPreparedRowPacketsEmbeddingForward(const PreparedEmbeddingForward& prepared,
                                              const Tensor& indices,
                                              const Tensor& weights,
                                              Tensor& output,
                                              Stream stream,
                                              const std::vector<Tensor>&) {
    const EmbeddingRowPacketsLaunch launch = embeddingRowPacketsLaunchFor<ValueT>(prepared, weights, output);
    switch (launch.packetBytes) {
        case 16:
            launchEmbeddingRowPackets<IndexT, uint4>(prepared, launch, indices, weights, output, stream);
            return;
        case 8:
            launchEmbeddingRowPackets<IndexT, uint64_t>(prepared, launch, indices, weights, output, stream);
            return;
        case 4:
            launchEmbeddingRowPackets<IndexT, uint32_t>(prepared, launch, indices, weights, output, stream);
            return;
        case 2:
            launchEmbeddingRowPackets<IndexT, uint16_t>(prepared, launch, indices, weights, output, stream);
            return;
        default:
            THOR_UNREACHABLE();
    }
}

template <typename IndexT, typename ValueT, bool HasPaddingIndex>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardTinyTyped(const Tensor& indices,
                                                                           const Tensor& weights,
                                                                           const Tensor& output,
                                                                           std::optional<uint64_t> paddingIndex,
                                                                           const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                           const EmbeddingForwardEpilogue& epilogue) {
    const uint64_t numIndices = indices.getTotalNumElements();
    const std::vector<uint64_t> weightDims = weights.getDimensions();
    const uint64_t vocabularySize = weightDims[0];
    const uint64_t embeddingDim = weightDims[1];
    const uint32_t groupSize = tinyEmbeddingGroupSize(embeddingDim);
    if (groupSize == 0) {
        throw std::invalid_argument("Tiny EmbeddingLookup generated path requires embedding_dim <= 32.");
    }

    static_assert(!std::is_signed_v<IndexT>, "Embedding indices are unsigned-only.");

    auto prepared = std::make_shared<PreparedEmbeddingForward>();
    prepared->launch = &launchPreparedGeneratedEmbeddingForward;
    prepared->num_indices = numIndices;
    prepared->vocabulary_size = vocabularySize;
    prepared->embedding_dim = embeddingDim;
    prepared->padding_index = paddingIndex.value_or(0);
    prepared->has_padding_index = HasPaddingIndex;
    prepared->elements_per_lane = 0;
    prepared->path = "tiny_g" + std::to_string(groupSize) + (epilogue.enabled() ? "_epilogue" : "");
    // Output tokens: the lookup's, or more where an epilogue input repeats the lookup (THOR_EMBEDDING_LOOKUP_TOKEN).
    const uint64_t numTokens = output.getTotalNumElements() / embeddingDim;
    prepared->grid_blocks = gridForTinyEmbedding(numTokens, groupSize);
    prepared->device_num = output.getPlacement().getDeviceNum();
    prepared->index_dtype = indices.getDataType();
    prepared->weights_dtype = weights.getDataType();
    prepared->epilogue = epilogue;
    prepared->ragged_runtime_extent = runtimeExtent;

    if (numIndices != 0) {
        prepared->generated_kernel = compileGeneratedEmbeddingTinyKernel(indices.getDataType(),
                                                                         weights.getDataType(),
                                                                         HasPaddingIndex,
                                                                         numTokens,
                                                                         vocabularySize,
                                                                         embeddingDim,
                                                                         prepared->padding_index,
                                                                         prepared->device_num,
                                                                         runtimeExtent,
                                                                         epilogue);
        if (runtimeExtent.has_value()) {
            prepared->grid_blocks = gridForGeneratedRaggedEmbeddingOccupancy(*prepared->generated_kernel);
        }
    }
    return prepared;
}

template <typename IndexT, typename ValueT, uint32_t ElementsPerLane, bool HasPaddingIndex>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardWarpExactTyped(const Tensor& indices,
                                                                                const Tensor& weights,
                                                                                const Tensor& output,
                                                                                std::optional<uint64_t> paddingIndex,
                                                                                const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                                const EmbeddingForwardEpilogue& epilogue) {
    const uint64_t numIndices = indices.getTotalNumElements();
    const std::vector<uint64_t> weightDims = weights.getDimensions();
    const uint64_t vocabularySize = weightDims[0];
    const uint64_t embeddingDim = weightDims[1];

    static_assert(!std::is_signed_v<IndexT>, "Embedding indices are unsigned-only.");
    static_assert(ElementsPerLane > 0, "ElementsPerLane must be non-zero.");
    static_assert(ElementsPerLane * sizeof(ValueT) <= MAX_COALESCED_BYTES_PER_LANE,
                  "Embedding lane load must fit in one coalesced 16-byte vector step.");

    auto prepared = std::make_shared<PreparedEmbeddingForward>();
    prepared->launch = &launchPreparedGeneratedEmbeddingForward;
    prepared->num_indices = numIndices;
    prepared->vocabulary_size = vocabularySize;
    prepared->embedding_dim = embeddingDim;
    prepared->padding_index = paddingIndex.value_or(0);
    prepared->has_padding_index = HasPaddingIndex;
    prepared->elements_per_lane = ElementsPerLane;
    prepared->path = "exact_e" + std::to_string(ElementsPerLane) + (epilogue.enabled() ? "_epilogue" : "");
    const uint64_t numTokens = output.getTotalNumElements() / embeddingDim;
    prepared->grid_blocks = gridForWarps(numTokens);
    prepared->device_num = output.getPlacement().getDeviceNum();
    prepared->index_dtype = indices.getDataType();
    prepared->weights_dtype = weights.getDataType();
    prepared->epilogue = epilogue;
    prepared->ragged_runtime_extent = runtimeExtent;

    if (numIndices != 0) {
        prepared->generated_kernel = compileGeneratedEmbeddingExactKernel(indices.getDataType(),
                                                                          weights.getDataType(),
                                                                          ElementsPerLane,
                                                                          HasPaddingIndex,
                                                                          numTokens,
                                                                          vocabularySize,
                                                                          embeddingDim,
                                                                          prepared->padding_index,
                                                                          prepared->device_num,
                                                                          runtimeExtent,
                                                                          epilogue);
        if (runtimeExtent.has_value()) {
            prepared->grid_blocks = gridForGeneratedRaggedEmbeddingOccupancy(*prepared->generated_kernel);
        }
    }
    return prepared;
}

template <typename IndexT, typename ValueT, bool HasPaddingIndex>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardRowPacketsTyped(const Tensor& indices,
                                                                                 const Tensor& weights,
                                                                                 const Tensor& output,
                                                                                 std::optional<uint64_t> paddingIndex,
                                                                                 const std::optional<RaggedRuntimeExtent>& runtimeExtent) {
    const uint64_t numIndices = indices.getTotalNumElements();
    const std::vector<uint64_t> weightDims = weights.getDimensions();

    auto prepared = std::make_shared<PreparedEmbeddingForward>();
    prepared->launch = runtimeExtent.has_value() ? &launchPreparedRowPacketsEmbeddingForwardRagged<IndexT, ValueT>
                                                 : &launchPreparedRowPacketsEmbeddingForward<IndexT, ValueT>;
    prepared->num_indices = numIndices;
    prepared->vocabulary_size = weightDims[0];
    prepared->embedding_dim = weightDims[1];
    prepared->padding_index = paddingIndex.value_or(0);
    prepared->has_padding_index = HasPaddingIndex;
    prepared->elements_per_lane = 0;
    prepared->device_num = output.getPlacement().getDeviceNum();
    // Dense launches size their grid from the launch's packet (launchEmbeddingRowPackets); ragged ones fill the GPU.
    prepared->grid_blocks = runtimeExtent.has_value()
                                ? gridForRaggedRowPacketsOccupancy<IndexT>(prepared->device_num,
                                                                           runtimeExtent->activeValueCount.getDataType())
                                : 1;
    prepared->index_dtype = indices.getDataType();
    prepared->weights_dtype = weights.getDataType();
    prepared->ragged_runtime_extent = runtimeExtent;
    prepared->path = "row_packets";
    return prepared;
}

uint32_t selectExactElementsPerLane(uint64_t embeddingDim, uint32_t maxElementsPerLane) {
    if (maxElementsPerLane >= 8 && embeddingDim % (8u * WARP_SIZE_EMBEDDING) == 0)
        return 8;
    if (maxElementsPerLane >= 4 && embeddingDim % (4u * WARP_SIZE_EMBEDDING) == 0)
        return 4;
    if (maxElementsPerLane >= 2 && embeddingDim % (2u * WARP_SIZE_EMBEDDING) == 0)
        return 2;
    if (embeddingDim % WARP_SIZE_EMBEDDING == 0)
        return 1;
    return 0;
}

template <typename IndexT, typename ValueT, bool HasPaddingIndex>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardRowPacketsEpilogueTyped(
    const Tensor& indices,
    const Tensor& weights,
    const Tensor& output,
    std::optional<uint64_t> paddingIndex,
    const std::optional<RaggedRuntimeExtent>& runtimeExtent,
    const EmbeddingForwardEpilogue& epilogue) {
    static_assert(!std::is_signed_v<IndexT>, "Embedding indices are unsigned-only.");
    const std::vector<uint64_t> weightDims = weights.getDimensions();
    const uint64_t embeddingDim = weightDims[1];
    const uint64_t numTokens = output.getTotalNumElements() / embeddingDim;

    auto prepared = std::make_shared<PreparedEmbeddingForward>();
    prepared->launch = &launchPreparedGeneratedEmbeddingForward;
    prepared->num_indices = indices.getTotalNumElements();
    prepared->vocabulary_size = weightDims[0];
    prepared->embedding_dim = embeddingDim;
    prepared->padding_index = paddingIndex.value_or(0);
    prepared->has_padding_index = HasPaddingIndex;
    prepared->packet_bytes = embeddingRowPacketBytes(embeddingDim * sizeof(ValueT), weights.getMemPtr(), output.getMemPtr());
    prepared->elements_per_lane = prepared->packet_bytes / static_cast<uint32_t>(sizeof(ValueT));
    prepared->lanes_log2 = embeddingRowLanesLog2(embeddingDim / prepared->elements_per_lane);
    prepared->grid_blocks = gridForRowPackets(numTokens, prepared->lanes_log2);
    prepared->device_num = output.getPlacement().getDeviceNum();
    prepared->index_dtype = indices.getDataType();
    prepared->weights_dtype = weights.getDataType();
    prepared->epilogue = epilogue;
    prepared->ragged_runtime_extent = runtimeExtent;
    prepared->path = "row_packets_epilogue_p" + std::to_string(prepared->packet_bytes);

    if (prepared->num_indices != 0) {
        const std::string source = generatedEmbeddingRowPacketsEpilogueSource(indices.getDataType(),
                                                                              weights.getDataType(),
                                                                              HasPaddingIndex,
                                                                              numTokens,
                                                                              weightDims[0],
                                                                              embeddingDim,
                                                                              prepared->padding_index,
                                                                              prepared->packet_bytes,
                                                                              prepared->lanes_log2,
                                                                              runtimeExtent,
                                                                              epilogue);
        prepared->generated_kernel =
            compileGeneratedEmbeddingKernel(source, "row_packets_epilogue", prepared->device_num, runtimeExtent, epilogue);
        if (runtimeExtent.has_value()) {
            prepared->grid_blocks = gridForGeneratedRaggedEmbeddingOccupancy(*prepared->generated_kernel);
        }
    }
    return prepared;
}

template <typename IndexT, typename ValueT, bool HasPaddingIndex>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardElementwiseEpilogueTyped(const Tensor& indices,
                                                                                         const Tensor& weights,
                                                                                         const Tensor& output,
                                                                                         std::optional<uint64_t> paddingIndex,
                                                                                         const EmbeddingForwardEpilogue& epilogue) {
    static_assert(!std::is_signed_v<IndexT>, "Embedding indices are unsigned-only.");
    const uint64_t numIndices = indices.getTotalNumElements();
    const std::vector<uint64_t> weightDims = weights.getDimensions();
    std::vector<uint64_t> lookupDims = indices.getDimensions();
    lookupDims.push_back(weightDims[1]);
    const uint64_t outputElements = output.getTotalNumElements();

    auto prepared = std::make_shared<PreparedEmbeddingForward>();
    prepared->launch = &launchPreparedGeneratedEmbeddingForward;
    prepared->num_indices = numIndices;
    prepared->vocabulary_size = weightDims[0];
    prepared->embedding_dim = weightDims[1];
    prepared->padding_index = paddingIndex.value_or(0);
    prepared->has_padding_index = HasPaddingIndex;
    prepared->elements_per_lane = 1;
    prepared->grid_blocks = static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>((outputElements + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, 1), MAX_GRID_BLOCKS));
    prepared->device_num = output.getPlacement().getDeviceNum();
    prepared->index_dtype = indices.getDataType();
    prepared->weights_dtype = weights.getDataType();
    prepared->epilogue = epilogue;
    prepared->path = "elementwise_epilogue";

    if (numIndices != 0) {
        const std::string source = generatedEmbeddingElementwiseEpilogueSource(indices.getDataType(),
                                                                               weights.getDataType(),
                                                                               HasPaddingIndex,
                                                                               weightDims[0],
                                                                               weightDims[1],
                                                                               prepared->padding_index,
                                                                               lookupDims,
                                                                               output.getDimensions(),
                                                                               epilogue);
        prepared->generated_kernel =
            compileGeneratedEmbeddingKernel(source, "elementwise_epilogue", prepared->device_num, std::nullopt, epilogue);
    }
    return prepared;
}

template <typename IndexT, typename ValueT, bool HasPaddingIndex>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardTypedWithPaddingMode(const Tensor& indices,
                                                                                      const Tensor& weights,
                                                                                      const Tensor& output,
                                                                                      std::optional<uint64_t> paddingIndex,
                                                                                      const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                                      const EmbeddingForwardEpilogue& epilogue) {
    const uint64_t embeddingDim = weights.getDimensions()[1];
    constexpr uint32_t maxElementsPerLane = MAX_COALESCED_BYTES_PER_LANE / sizeof(ValueT);
    static_assert(maxElementsPerLane >= 1, "Embedding value dtype is too wide for the coalesced lane copy size.");
    static_assert(maxElementsPerLane <= 8, "Embedding forward intentionally caps lane copies to 16 bytes.");

    // An epilogue runs in the row kernels whenever every output row is a whole lookup row (the output's last axis is
    // the row's; leading axes may repeat the lookup, THOR_EMBEDDING_LOOKUP_TOKEN): tiny and exact widths below, any
    // other width in the generated row-packets kernel. Only an output that repeats the lookup within a row (a width-1
    // table broadcast along the last axis) runs one thread per output element.
    if (epilogue.enabled()) {
        std::vector<uint64_t> lookupDims = indices.getDimensions();
        lookupDims.push_back(embeddingDim);
        const std::vector<uint64_t> outputDims = output.getDimensions();
        const bool rowsAreLookupRows = !outputDims.empty() && outputDims.back() == embeddingDim;
        if (runtimeExtent.has_value() && outputDims != lookupDims) {
            throw std::runtime_error("A ragged EmbeddingLookup epilogue requires the lookup's own output dimensions.");
        }
        if (!rowsAreLookupRows) {
            return prepareEmbeddingForwardElementwiseEpilogueTyped<IndexT, ValueT, HasPaddingIndex>(
                indices, weights, output, paddingIndex, epilogue);
        }
        if (embeddingDim > WARP_SIZE_EMBEDDING && selectExactElementsPerLane(embeddingDim, maxElementsPerLane) == 0) {
            return prepareEmbeddingForwardRowPacketsEpilogueTyped<IndexT, ValueT, HasPaddingIndex>(
                indices, weights, output, paddingIndex, runtimeExtent, epilogue);
        }
    }

    if (embeddingDim <= WARP_SIZE_EMBEDDING) {
        return prepareEmbeddingForwardTinyTyped<IndexT, ValueT, HasPaddingIndex>(
            indices, weights, output, paddingIndex, runtimeExtent, epilogue);
    }

    switch (selectExactElementsPerLane(embeddingDim, maxElementsPerLane)) {
        case 8:
            if constexpr (maxElementsPerLane >= 8) {
                return prepareEmbeddingForwardWarpExactTyped<IndexT, ValueT, 8, HasPaddingIndex>(
                    indices, weights, output, paddingIndex, runtimeExtent, epilogue);
            } else {
                THOR_UNREACHABLE();
            }
        case 4:
            if constexpr (maxElementsPerLane >= 4) {
                return prepareEmbeddingForwardWarpExactTyped<IndexT, ValueT, 4, HasPaddingIndex>(
                    indices, weights, output, paddingIndex, runtimeExtent, epilogue);
            } else {
                THOR_UNREACHABLE();
            }
        case 2:
            if constexpr (maxElementsPerLane >= 2) {
                return prepareEmbeddingForwardWarpExactTyped<IndexT, ValueT, 2, HasPaddingIndex>(
                    indices, weights, output, paddingIndex, runtimeExtent, epilogue);
            } else {
                THOR_UNREACHABLE();
            }
        case 1:
            return prepareEmbeddingForwardWarpExactTyped<IndexT, ValueT, 1, HasPaddingIndex>(
                indices, weights, output, paddingIndex, runtimeExtent, epilogue);
        case 0:
            return prepareEmbeddingForwardRowPacketsTyped<IndexT, ValueT, HasPaddingIndex>(
                indices, weights, output, paddingIndex, runtimeExtent);
        default:
            THOR_UNREACHABLE();
    }
}

template <typename IndexT, typename ValueT>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardTyped(const Tensor& indices,
                                                                       const Tensor& weights,
                                                                       const Tensor& output,
                                                                       std::optional<uint64_t> paddingIndex,
                                                                       const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                       const EmbeddingForwardEpilogue& epilogue) {
    if (paddingIndex.has_value()) {
        return prepareEmbeddingForwardTypedWithPaddingMode<IndexT, ValueT, true>(
            indices, weights, output, paddingIndex, runtimeExtent, epilogue);
    }
    return prepareEmbeddingForwardTypedWithPaddingMode<IndexT, ValueT, false>(
        indices, weights, output, paddingIndex, runtimeExtent, epilogue);
}

template <typename IndexT>
std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardValueDtype(const Tensor& indices,
                                                                            const Tensor& weights,
                                                                            const Tensor& output,
                                                                            std::optional<uint64_t> paddingIndex,
                                                                            const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                            const EmbeddingForwardEpilogue& epilogue) {
    switch (weights.getDataType()) {
        case DataType::FP16:
            return prepareEmbeddingForwardTyped<IndexT, __half>(indices, weights, output, paddingIndex, runtimeExtent, epilogue);
        case DataType::BF16:
            return prepareEmbeddingForwardTyped<IndexT, __nv_bfloat16>(indices, weights, output, paddingIndex, runtimeExtent, epilogue);
        case DataType::FP32:
            return prepareEmbeddingForwardTyped<IndexT, float>(indices, weights, output, paddingIndex, runtimeExtent, epilogue);
        default:
            throw std::invalid_argument("Embedding forward weights dtype must be fp16, bf16, or fp32. Got " +
                                        dataTypeName(weights.getDataType()) + ".");
    }
}

void validateEmbeddingForwardInputs(const Tensor& indices, const Tensor& weights, const Tensor& output, const EmbeddingForwardEpilogue& epilogue) {
    if (indices.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
        weights.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
        output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument("Embedding forward tensors must all live on GPU.");
    }
    if (indices.getPlacement() != weights.getPlacement() || indices.getPlacement() != output.getPlacement()) {
        throw std::invalid_argument("Embedding forward tensors must be on the same GPU placement.");
    }
    if (!isSupportedEmbeddingIndexDtype(indices.getDataType())) {
        throw std::invalid_argument("Embedding indices dtype must be uint8, uint16, uint32, or uint64. Got " + dataTypeName(indices.getDataType()) + ".");
    }
    if (!isSupportedEmbeddingValueDtype(weights.getDataType())) {
        throw std::invalid_argument("Embedding weights dtype must be fp16, bf16, or fp32. Got " + dataTypeName(weights.getDataType()) +
                                    ".");
    }
    if (output.getDataType() != weights.getDataType()) {
        throw std::invalid_argument("Embedding output dtype must match weights dtype in this backend slice.");
    }
    const std::vector<uint64_t> weightDims = weights.getDimensions();
    if (weightDims.size() != 2 || weightDims[0] == 0 || weightDims[1] == 0) {
        throw std::invalid_argument("Embedding weights tensor must have shape [vocabulary_size, embedding_dim].");
    }
    std::vector<uint64_t> expectedOutputDims = indices.getDimensions();
    expectedOutputDims.push_back(weightDims[1]);
    if (output.getDimensions() != expectedOutputDims) {
        if (!epilogue.enabled()) {
            throw std::invalid_argument("Embedding output dimensions must equal indices dimensions with embedding_dim appended.");
        }
        // With an epilogue the output is the lookup broadcast with the epilogue's inputs.
        (void)embeddingBroadcastIndexExpression(output.getDimensions(), expectedOutputDims, "lookup");
    }
    validateDenseContiguous(indices, "indices");
    validateDenseContiguous(weights, "weights");
    validateDenseContiguous(output, "output");
}

void validateEmbeddingForwardEpilogue(const EmbeddingForwardEpilogue& epilogue, const Tensor& output) {
    if (!epilogue.enabled()) {
        if (!epilogue.extra_input_dtypes.empty()) {
            throw std::invalid_argument("Embedding epilogue input dtype list must be empty when no epilogue expression is provided.");
        }
        return;
    }
    if (epilogue.extra_input_dtypes.size() > 16) {
        throw std::invalid_argument("Embedding epilogue supports at most 16 extra tensor inputs.");
    }
    for (DataType dtype : epilogue.extra_input_dtypes) {
        if (!isSupportedEmbeddingValueDtype(dtype)) {
            throw std::invalid_argument("Embedding epilogue tensor inputs must be fp16, bf16, or fp32. Got " + dataTypeName(dtype) + ".");
        }
    }
    if (!epilogue.extra_input_dims.empty() && epilogue.extra_input_dims.size() != epilogue.extra_input_dtypes.size()) {
        throw std::invalid_argument("Embedding epilogue input dims must name every extra input or none.");
    }
    (void)output;
}

void validateEmbeddingRaggedRuntimeExtent(const Tensor& indices, const RaggedRuntimeExtent& runtimeExtent) {
    if (!runtimeExtent.isInitialized()) {
        throw std::invalid_argument("Ragged Embedding runtime extent is not initialized.");
    }
    if (runtimeExtent.activeValueCount.getPlacement() != indices.getPlacement()) {
        throw std::invalid_argument("Ragged Embedding active-value count must use the same GPU placement as indices.");
    }
    if (runtimeExtent.activeValueCount.getDataType() != DataType::UINT32 &&
        runtimeExtent.activeValueCount.getDataType() != DataType::UINT64) {
        throw std::invalid_argument("Ragged Embedding active-value count must use uint32 or uint64 storage.");
    }
    runtimeExtent.activeValueCount.validate("Ragged Embedding active-value count");
    if (runtimeExtent.maxActiveValues == 0 || runtimeExtent.elementsPerValue == 0) {
        throw std::invalid_argument("Ragged Embedding runtime extent must have non-zero placement-time capacity metadata.");
    }
    if (runtimeExtent.maxActiveValues > std::numeric_limits<uint64_t>::max() / runtimeExtent.elementsPerValue ||
        runtimeExtent.maxActiveValues * runtimeExtent.elementsPerValue != indices.getTotalNumElements()) {
        throw std::invalid_argument(
            "Ragged Embedding runtime extent capacity must match the physical indices tensor element count.");
    }
}

std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardImpl(const Tensor& indices,
                                                                      const Tensor& weights,
                                                                      const Tensor& output,
                                                                      std::optional<uint64_t> paddingIndex,
                                                                      const std::optional<RaggedRuntimeExtent>& runtimeExtent,
                                                                      const EmbeddingForwardEpilogue& epilogue) {
    validateEmbeddingForwardEpilogue(epilogue, output);
    validateEmbeddingForwardInputs(indices, weights, output, epilogue);
    if (runtimeExtent.has_value()) {
        validateEmbeddingRaggedRuntimeExtent(indices, runtimeExtent.value());
    }
    EmbeddingForwardEpilogue prepared_epilogue = epilogue;
    prepared_epilogue.argument_index_definitions = embeddingArgumentIndexDefinitions(epilogue, output.getDimensions());
    {
        // An output larger than the lookup (an epilogue input repeats it along leading axes): output token `token` reads
        // the lookup's token broadcast back to the indices' dims.
        const std::vector<uint64_t>& outputDims = output.getDimensions();
        const uint64_t embeddingDim = weights.getDimensions().at(1);
        if (epilogue.enabled() && !outputDims.empty() && outputDims.back() == embeddingDim) {
            const std::vector<uint64_t> outputTokenDims(outputDims.begin(), outputDims.end() - 1);
            prepared_epilogue.argument_index_definitions += "#define THOR_EMBEDDING_LOOKUP_TOKEN " +
                                                            embeddingBroadcastIndexExpression(outputTokenDims, indices.getDimensions(), "lookup", "token") +
                                                            "\n";
        }
    }

    switch (indices.getDataType()) {
        case DataType::UINT8:
            return prepareEmbeddingForwardValueDtype<uint8_t>(indices, weights, output, paddingIndex, runtimeExtent, prepared_epilogue);
        case DataType::UINT16:
            return prepareEmbeddingForwardValueDtype<uint16_t>(indices, weights, output, paddingIndex, runtimeExtent, prepared_epilogue);
        case DataType::UINT32:
            return prepareEmbeddingForwardValueDtype<uint32_t>(indices, weights, output, paddingIndex, runtimeExtent, prepared_epilogue);
        case DataType::UINT64:
            return prepareEmbeddingForwardValueDtype<uint64_t>(indices, weights, output, paddingIndex, runtimeExtent, prepared_epilogue);
        default:
            THOR_UNREACHABLE();
    }
}

}  // namespace

std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForward(const Tensor& indices,
                                                                  const Tensor& weights,
                                                                  const Tensor& output,
                                                                  std::optional<uint64_t> paddingIndex,
                                                                  const EmbeddingForwardEpilogue& epilogue) {
    return prepareEmbeddingForwardImpl(indices, weights, output, paddingIndex, std::nullopt, epilogue);
}

std::shared_ptr<PreparedEmbeddingForward> prepareEmbeddingForwardRagged(const Tensor& indices,
                                                                        const Tensor& weights,
                                                                        const Tensor& output,
                                                                        std::optional<uint64_t> paddingIndex,
                                                                        const RaggedRuntimeExtent& runtimeExtent,
                                                                        const EmbeddingForwardEpilogue& epilogue) {
    return prepareEmbeddingForwardImpl(indices, weights, output, paddingIndex, runtimeExtent, epilogue);
}

EmbeddingForwardLaunchReport describePreparedEmbeddingForward(const PreparedEmbeddingForward& prepared) {
    EmbeddingForwardLaunchReport report;
    report.path = prepared.path;
    report.grid_x = prepared.grid_blocks;
    report.block_x = THREADS_PER_BLOCK;
    report.elements_per_lane = prepared.elements_per_lane;
    report.packet_bytes = prepared.packet_bytes;
    report.generated = prepared.generated_kernel != nullptr;
    report.epilogue = prepared.epilogue.enabled();
    if (prepared.generated_kernel != nullptr) {
        ScopedGpu scopedGpu(prepared.device_num);
        CU_CHECK(cuFuncGetAttribute(&report.registers_per_thread, CU_FUNC_ATTRIBUTE_NUM_REGS, prepared.generated_kernel->kernel));
        CU_CHECK(cuFuncGetAttribute(&report.local_bytes_per_thread, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, prepared.generated_kernel->kernel));
        CU_CHECK(cuFuncGetAttribute(&report.static_shared_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, prepared.generated_kernel->kernel));
    }
    return report;
}

void launchPreparedEmbeddingForward(const PreparedEmbeddingForward& prepared,
                                    const Tensor& indices,
                                    const Tensor& weights,
                                    Tensor& output,
                                    Stream stream,
                                    const std::vector<Tensor>& epilogue_inputs) {
    if (prepared.num_indices == 0) {
        return;
    }
    if (prepared.launch == nullptr) {
        throw std::runtime_error("PreparedEmbeddingForward is missing its launch function.");
    }
    prepared.launch(prepared, indices, weights, output, stream, epilogue_inputs);
}

void launchEmbeddingForward(
    const Tensor& indices, const Tensor& weights, Tensor& output, std::optional<uint64_t> paddingIndex, Stream stream) {
    std::shared_ptr<PreparedEmbeddingForward> prepared = prepareEmbeddingForward(indices, weights, output, paddingIndex);
    launchPreparedEmbeddingForward(*prepared, indices, weights, output, stream);
}

}  // namespace ThorImplementation
