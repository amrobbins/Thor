#pragma once

#include "DeepLearning/Implementation/ThorError.h"

#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"
#include "DeepLearning/Implementation/Tensor/TensorPlacement.h"
#include "Utilities/Common/GpuTailPageAllocation.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/TensorOperations/DataTypeConversions/TypeConverter.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <compare>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <assert.h>
#include <stdexcept>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <omp.h>

namespace ThorImplementation {

class RowPartitionRuntime;

/**
 * A multidimensional array allocated in either CPU or device memory.
 *
 * Tensor handles use std::shared_ptr-backed allocation ownership. Distinct
 * Tensor handle objects may be copied, assigned, reset, and destroyed
 * concurrently while sharing one allocation. Concurrent mutation of the same
 * Tensor handle object requires external synchronization, matching the
 * SharedOwnership.h contract. The descriptor belongs to each Tensor handle
 * while BackingMemory owns the allocation.
 *
 * A Tensor is always dense: it starts at its allocation's first element and its
 * strides are the dense row-major strides of its dimensions. There are no Tensor
 * views. Part of a tensor is addressed as a TensorSpan (consecutive elements) or a
 * StridedSpan (dimensions with strides, or bytes read as another dtype).
 */

// One block-scaled FP8 copy of a matrix (Tensor::getFp8BlockCopy): its blocks of 32 elements run along its rows (32
// columns of a row share a scale) or down its columns (32 rows of a column), in an FP8 element dtype.
// {along_rows = true, FP16} names the matrix's tensor-scaled FP16 copy (Fp16TensorScale.h): one scale for the tensor, so no
// direction; it is kept as the copy along rows.
struct Fp8BlockCopyKey {
    bool along_rows = true;
    DataType element_dtype = DataType::FP8_E4M3;
    auto operator<=>(const Fp8BlockCopyKey&) const = default;
};

// The [rows, columns] matrix a tensor of these dimensions is quantized as, by the block: its last dimension is the
// columns and the others together the rows (a [batch, tokens, features] tensor is [batch * tokens, features]). The
// same elements in the same order, so its copies have these dimensions. Throws std::invalid_argument below rank 2.
[[nodiscard]] inline std::vector<uint64_t> fp8BlockMatrixDimensions(const std::vector<uint64_t>& dims) {
    if (dims.size() < 2) {
        throw std::invalid_argument("A block-scaled FP8 copy is of a tensor of rank 2 or more ([..., columns]).");
    }
    uint64_t rows = 1;
    for (size_t axis = 0; axis + 1 < dims.size(); ++axis) rows *= dims[axis];
    return {rows, dims.back()};
}

class Tensor {
    friend class TypeConverter;
    friend class RowPartitionRuntime;

   public:
    Tensor() = default;
    Tensor(TensorPlacement placement, TensorDescriptor descriptor, uint32_t alignmentBytes = 0);
    Tensor(const Tensor &tensorInstance) = default;
    Tensor(Tensor &&tensorInstance) noexcept = default;
    Tensor &operator=(const Tensor &tensorInstance) = default;
    Tensor &operator=(Tensor &&tensorInstance) noexcept = default;
    virtual ~Tensor() = default;

    bool isInitialized() const { return backingMemory != nullptr; }

    Tensor clone() const { return uninitialized() ? Tensor() : Tensor(placement, descriptor); }
    Tensor clone(TensorPlacement newPlacement) const { return uninitialized() ? Tensor() : Tensor(newPlacement, descriptor); }
    Tensor clone(DataType newDataType) const {
        return uninitialized() ? Tensor() : Tensor(placement, TensorDescriptor(newDataType, descriptor.getDimensions()));
    }
    Tensor clone(TensorPlacement newPlacement, DataType newDataType) const {
        return uninitialized() ? Tensor() : Tensor(newPlacement, TensorDescriptor(newDataType, descriptor.getDimensions()));
    }
    Tensor clone(std::vector<uint64_t> newDimensions) const {
        return uninitialized() ? Tensor() : Tensor(placement, TensorDescriptor(getDataType(), newDimensions));
    }

    TensorPlacement getPlacement() const { return placement; }
    template <typename ElementDataType = void>
    ElementDataType *getMemPtr();
    template <typename ElementDataType = void>
    const ElementDataType *getMemPtr() const;
    template <typename ElementDataType>
    ElementDataType getElement(std::vector<uint64_t> dimensionIndex);
    template <typename ElementDataType>
    void setElement(std::vector<uint64_t> dimensionIndex, const ElementDataType &value);
    template <typename ElementDataType = void>
    ElementDataType *getElementPointer(std::vector<uint64_t> dimensionIndex);
    TensorDescriptor getDescriptor() const;
    // The descriptor getDescriptor() returns, without copying it. The reference is valid only while this Tensor handle
    // is alive and unmodified.
    const TensorDescriptor &getDescriptorRef() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return descriptor;
    }

    uint64_t getTensorId() const { return isInitialized() ? instanceId : 0; }

    // Copies source into this tensor (the same number of elements). It may change the data type within one placement,
    // out of place, or change the placement, not both: a copy that would also change the type across placements is
    // refused (copy, then convert on one side, with a staging tensor of your own).
    void copyFromAsync(Tensor source, Stream stream);
    // Copies the first numElements of source into the first numElements of this tensor. Both must have the same data
    // type and hold at least numElements.
    void copyElementsFromAsync(Tensor source, uint64_t numElements, Stream stream);

    void downloadSection(Tensor &source, Stream &stream, uint64_t sourceOffset, uint64_t destOffset, uint64_t sizeBytes);
    void uploadSection(Tensor &dest, Stream &stream, uint64_t sourceOffset, uint64_t destOffset, uint64_t sizeBytes);

    // The values are set at the end of stream
    // A tensor with its own descriptor and identity (a new tensor id) at the start of `allocation`'s memory, for
    // Thor's byte pools (the backward tensor pool). It keeps Thor's tensor contract: it starts where the allocation
    // starts, so it has the allocation's alignment, and it must fit in `allocation`'s bytes, so the allocation's
    // 128 bytes of padding lie past its end. It keeps the allocation alive; per-allocation host state (row
    // partitions, logical-work summaries) is its own. Never an interior slice.
    [[nodiscard]] static Tensor startOfAllocation(const Tensor &allocation, TensorDescriptor descriptor);
    // A tensor on memory Thor's tensors do not own (a plan temporary's segment of its stream's PlanTemporaryArena):
    // `address` must be aligned for the tensor, with 128 readable bytes past its end. Keeps `owner` alive; frees
    // nothing.
    [[nodiscard]] static Tensor onBorrowedMemory(TensorPlacement placement,
                                                 TensorDescriptor descriptor,
                                                 void *address,
                                                 std::shared_ptr<void> owner);
    // Whether two tensors use the same memory (the same allocation, or one at the start of the other's).
    [[nodiscard]] bool sharesMemoryWith(const Tensor &other) const;
    // Whether this GPU tensor's end padding lies on its GPU's shared tail page (a tensor whose size fills whole 2 MiB
    // pages), so the padding costs no page of its own.
    [[nodiscard]] bool paddingUsesSharedTailPage() const;

    static Tensor zeros(TensorPlacement placement, TensorDescriptor descriptor, Stream stream);
    static Tensor randoms(TensorPlacement placement, TensorDescriptor descriptor, Stream stream, double minValue, double maxValue);
    static Tensor values(TensorPlacement placement, TensorDescriptor descriptor, Stream stream, double value);
    static Tensor identityMatrix(uint32_t N, TensorPlacement placement, DataType dataType, Stream stream);

    // numElements = 0 indicates all elements
    // Note that this takes num elements as its parameter rather than num bytes like regular memset
    // however the memory is set per byte like other versions of memset. To make this clear, value is int8_t.
    void memset(int8_t value, uint64_t numElements = 0);
    void memsetAsync(Stream stream, int8_t value, uint64_t numElements = 0);
    // Sets every byte of elements [firstElement, firstElement + numElements) to value, in storage order. The range
    // must lie inside the tensor.
    void memsetElementsAsync(Stream stream, int8_t value, uint64_t firstElement, uint64_t numElements);

    // Convert this tensor to refer to an uninitialized tensor
    // If this is the only reference to this tensor, its resources (memory) will be freed
    // Freeing of resources happens immediately, so you must ensure that there are no pending
    // accesses of the tensor's memory still enqueued on a stream, when the reference is dropped
    // Warning! Ensure that all async work involving this tensor has been synchronized on the host before calling dropReference()!
    //
    // A correct pattern:
    // Tensor tensorFp32(cpuPlacement, descriptorFp32);
    // Tensor tensorFp16(cpuPlacement, descriptorFp16);
    // tensorFp16.copyFromAsync(tensorFp32, stream);
    // stream.synchronize();    <---- this is needed
    // tensorFp32.dropReference();
    void dropReference() { *this = Tensor(); }

    // Note minValue and maxValue are igorned for boolean types.
    void fillRandom(double minValue, double maxValue, Stream stream);
    void fillZero(Stream dataStream);

    void reshape(std::vector<uint64_t> dimensions);
    // Always true: every Tensor is dense. Kept so that code reads a Tensor and a StridedSpan through the same names.
    [[nodiscard]] bool isDenseContiguous() const;
    /** 1222: true when the data (getMemPtr()) starts on a multiple of `bytes`, a power of two. A reduction picks its
     *  fastest kernels only on 16-byte aligned inputs. */
    [[nodiscard]] bool isAligned(uint64_t bytes) const;
    /** 1222: the largest power of two, at most `limit` (a power of two), dividing the data's address. */
    [[nodiscard]] uint64_t alignmentBytes(uint64_t limit = 256) const;
    // The dense row-major strides of the dimensions, in elements (as StridedSpan::getStridesElements).
    [[nodiscard]] std::vector<uint64_t> getStridesElements() const;
    // void concatenateFrom(std::vector<Tensor> sources);
    // void splitInto(std::vector<Tensor> destinations);

    void fill(const double value, Stream stream);
    // The bits fill(value) stores in each element of a dataType tensor, in the low bytes (element size) of the result.
    [[nodiscard]] static uint64_t storageBitsOf(DataType dataType, double value);

    // The scalar is cast to the type of the argument tensor, same behavior for the other scalar operations:
    // These functions perform the operation on the source tensor and write into this tensor
    // Both tensors must be on the same device.

    // Block-scaled FP8. The scales travel inside the tensor: a block-scaled FP8 matrix carries its UE8M0 scales (one
    // UINT8 a block of 32, in cuBLASLt's tiles), and a matrix carries the block-scaled FP8 copies stored of it, each
    // with its own scales. Like the row-partition host state, they belong to the allocation, so every handle of the
    // tensor has them (a layer's output handle, a fanout's, the reading layer's input handle). Set while a network is
    // stamped (CustomLayer::shareFp8BlockCopiesBeforeCompile), never while it runs.
    //
    // This FP8 [rows, columns] tensor's block scales, and the way its blocks run.
    // A tensor-scaled FP16 copy (Fp16TensorScale.h) travels the same way: an FP16 [rows, columns] tensor whose scale is 4
    // UINT32 (the exponent its values were stored with), kept as the copy along rows (key {true, FP16}): one copy serves
    // every GEMM, whichever way its K runs.
    void setFp8BlockScales(bool alongRows, const Tensor &scales);
    [[nodiscard]] bool hasFp8BlockScales() const;
    [[nodiscard]] Tensor getFp8BlockScales() const;
    [[nodiscard]] bool fp8BlocksRunAlongRows() const;
    // The copies layers reading this tensor (of rank 2 or more) ask the layer computing it to store beside it; joined
    // over its readers.
    void requestFp8BlockCopies(const std::set<Fp8BlockCopyKey> &copies);
    [[nodiscard]] std::set<Fp8BlockCopyKey> getFp8BlockCopyRequests() const;
    // A block-scaled FP8 copy of this tensor (a tensor with its scales set, of fp8BlockMatrixDimensions of this
    // tensor's dimensions, and its placement), by the way its blocks run and its element dtype.
    void setFp8BlockCopy(const Tensor &copy);
    [[nodiscard]] std::optional<Tensor> getFp8BlockCopy(Fp8BlockCopyKey key) const;

    // Gives this tensor's memory back: for a tensor nothing writes or reads any more (a layer's output that only its
    // block-scaled FP8 copies are read of). Every handle keeps the tensor's identity, its descriptor and its block-scaled
    // FP8 state; taking its memory pointer throws from here on.
    void releaseValues();
    [[nodiscard]] bool valuesReleased() const;

    bool operator==(const Tensor &other) const;
    bool operator!=(const Tensor &other) const;
    bool operator<(const Tensor &other) const;

    // Convenience functions to pass information from the descriptor
    DataType getDataType() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return descriptor.getDataType();
    }
    std::vector<uint64_t> getDimensions() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return descriptor.getDimensions();
    }
    // The reference is valid only while this Tensor handle is alive and unmodified.
    const std::vector<uint64_t>& getDimensionsRef() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return descriptor.getDimensionsRef();
    }
    uint32_t getNumDimensions() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return descriptor.getNumDimensions();
    }
    uint64_t getTotalNumElements() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return descriptor.getTotalNumElements();
    }
    uint64_t getArraySizeInBytes() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        return descriptor.getArraySizeInBytes();
    }

    std::string dimensionsToString();

    static uint32_t getThreadIdHash(uint32_t seed = 0);
    static uint64_t getThreadIdHash64(uint64_t seed = 0);

   private:
    void copyFromAsyncImpl(Tensor source, Stream copyStream);

    // A row partition's host offsets are authoritative structural state. The
    // offsets Tensor payload is only an execution mirror and generic Tensor
    // mutations must not mutate or invalidate the logical partition.
    //
    // The state follows BackingMemory so independently-created RowPartitionRuntime
    // wrappers around the same canonical offsets allocation share one host partition.
    struct RowPartitionHostState {
        uint64_t rowPartitionId = 0;
        std::vector<uint64_t> offsets;
        uint64_t activeValueCount = 0;
        uint64_t maxActiveRowLength = 0;

        // Logical-work summaries are derived while authoritative host offsets
        // are already being validated/published. They let telemetry answer the
        // corresponding whole-partition queries in O(1), without re-walking
        // offsets on every submitted batch. These fields are opt-in; a missing
        // value means either no stamped consumer requested it or the telemetry-
        // only accumulator overflowed. Neither case may fail row publication.
        std::optional<uint64_t> nonEmptyRowCount;
        std::optional<uint64_t> sumSquaredRowLengths;
        uint64_t publicationGeneration = 0;
    };

    uint64_t setRowPartitionHostOffsets(uint64_t rowPartitionId,
                                        std::vector<uint64_t> hostOffsets,
                                        uint64_t activeValueCount,
                                        uint64_t maxActiveRowLength,
                                        std::optional<uint64_t> nonEmptyRowCount,
                                        std::optional<uint64_t> sumSquaredRowLengths) {
        THOR_THROW_IF_FALSE(!uninitialized());
        THOR_THROW_IF_FALSE(rowPartitionId != 0);
        auto nextState = std::make_shared<RowPartitionHostState>();
        nextState->rowPartitionId = rowPartitionId;
        nextState->offsets = std::move(hostOffsets);
        nextState->activeValueCount = activeValueCount;
        nextState->maxActiveRowLength = maxActiveRowLength;
        nextState->nonEmptyRowCount = nonEmptyRowCount;
        nextState->sumSquaredRowLengths = sumSquaredRowLengths;
        nextState->publicationGeneration =
            backingMemory->rowPartitionHostState == nullptr
                ? 1
                : backingMemory->rowPartitionHostState->publicationGeneration + 1;
        const uint64_t publicationGeneration = nextState->publicationGeneration;
        backingMemory->rowPartitionHostState = std::move(nextState);
        return publicationGeneration;
    }
    [[nodiscard]] std::optional<uint64_t> getRowPartitionHostId() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        if (backingMemory->rowPartitionHostState == nullptr) return std::nullopt;
        THOR_THROW_IF_FALSE(backingMemory->rowPartitionHostState->rowPartitionId != 0);
        return backingMemory->rowPartitionHostState->rowPartitionId;
    }
    [[nodiscard]] std::optional<std::vector<uint64_t>> getRowPartitionHostOffsets() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        if (backingMemory->rowPartitionHostState == nullptr) return std::nullopt;
        return backingMemory->rowPartitionHostState->offsets;
    }
    [[nodiscard]] std::optional<uint64_t> getRowPartitionHostOffset(uint64_t row) const {
        THOR_THROW_IF_FALSE(!uninitialized());
        if (backingMemory->rowPartitionHostState == nullptr) return std::nullopt;
        THOR_THROW_IF_FALSE(row < backingMemory->rowPartitionHostState->offsets.size());
        return backingMemory->rowPartitionHostState->offsets[row];
    }
    [[nodiscard]] std::optional<uint64_t> getRowPartitionHostActiveValueCount() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        if (backingMemory->rowPartitionHostState == nullptr) return std::nullopt;
        return backingMemory->rowPartitionHostState->activeValueCount;
    }
    [[nodiscard]] std::optional<uint64_t> getRowPartitionHostMaxActiveRowLength() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        if (backingMemory->rowPartitionHostState == nullptr) return std::nullopt;
        return backingMemory->rowPartitionHostState->maxActiveRowLength;
    }
    [[nodiscard]] std::optional<uint64_t> getRowPartitionHostNonEmptyRowCount() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        if (backingMemory->rowPartitionHostState == nullptr) return std::nullopt;
        return backingMemory->rowPartitionHostState->nonEmptyRowCount;
    }
    [[nodiscard]] std::optional<uint64_t> getRowPartitionHostSumSquaredRowLengths() const {
        THOR_THROW_IF_FALSE(!uninitialized());
        if (backingMemory->rowPartitionHostState == nullptr) return std::nullopt;
        return backingMemory->rowPartitionHostState->sumSquaredRowLengths;
    }
    TensorPlacement placement;
    // The block-scaled FP8 state of an allocation (above); made when first set.
    struct Fp8BlockState;
    struct BackingMemory {
        explicit BackingMemory(TensorPlacement placement) : placement(placement) {}
        ~BackingMemory() noexcept;

        void releaseChecked();

        struct RowPartitionLogicalWorkState {
            struct PairSummary {
                std::weak_ptr<BackingMemory> partner;
                uint64_t localPublicationGeneration = 0;
                uint64_t partnerPublicationGeneration = 0;
                std::optional<uint64_t> sumRowLengthProducts;

                // Exact prefix sums for this unique row-partition
                // pairing. Both symmetric PairSummary entries share the same
                // allocation, so memory grows with unique live partition pairs
                // rather than attention-layer count. Storage is allocated only
                // while stamping/registration, never during batch publication.
                std::shared_ptr<std::vector<uint64_t>> rowLengthProductPrefix;

                // Scratch used only while the owner is already walking a newly
                // published partition. Keeping it inline avoids telemetry-driven
                // per-batch heap allocation. It is never dereferenced outside that
                // publication call.
                const RowPartitionHostState* pendingPartnerState = nullptr;
                uint64_t pendingPartnerGeneration = 0;
                uint64_t pendingSumRowLengthProducts = 0;
                bool pendingSummaryAvailable = false;
            };

            bool needsNonEmptyRowCount = false;
            bool needsSquaredRowLengthSum = false;

            // Self-attention prefix sum(sum row_length^2). Like the
            // segmented-mean prefix below, storage is allocated during
            // registration and only filled during the existing publication
            // validation pass.
            std::vector<uint64_t> squaredRowLengthPrefix;
            uint64_t squaredRowLengthPrefixPublicationGeneration = 0;

            // Reusable exact prefix summary for segmented mean.
            // Storage is allocated best-effort while stamping/registering, never
            // during per-batch host publication. Index i is the number of
            // non-empty rows in [0, i). The generation gate prevents telemetry
            // from observing a prefix from an older host publication.
            std::vector<uint64_t> nonEmptyRowCountPrefix;
            uint64_t nonEmptyRowCountPrefixPublicationGeneration = 0;

            // Deduplicated by partner BackingMemory: one shared
            // [B+1] prefix table per unique live pairing, so memory is
            // O(B * unique partition pairs), never O(B * attention layers).
            std::vector<PairSummary> pairs;
        };

        TensorPlacement placement;
        void *mem = nullptr;
        bool cpuMemPinnedViaCudaHostRegister = false;
        // Set when a GPU tensor's padding maps the GPU's shared tail page (GpuTailPageAllocation.h) instead of costing
        // a page of its own; freed through it instead of cudaFree.
        std::optional<GpuTailPageAllocation> sharedTailPage;
        // Set for a tensor made by startOfAllocation: the allocation whose memory `mem` is. Kept alive here, and never
        // freed by this BackingMemory.
        std::shared_ptr<BackingMemory> borrowedAllocation;
        // Set for a tensor made by onBorrowedMemory: what keeps `mem` valid. Never freed by this BackingMemory.
        std::shared_ptr<void> externalOwner;
        std::shared_ptr<RowPartitionHostState> rowPartitionHostState;
        std::shared_ptr<Fp8BlockState> fp8BlockState;

        // Most tensor allocations are not row-partition telemetry carriers.
        // Allocate this only when stamping discovers a consumer that needs one
        // of the exact cached summaries.
        std::unique_ptr<RowPartitionLogicalWorkState> rowPartitionLogicalWorkState;
    };

    std::shared_ptr<BackingMemory> backingMemory;

    uint64_t instanceId = 0;

    TensorDescriptor descriptor;

    static std::atomic<uint64_t> nextInstanceId;

    void *getBaseMemPtr() const;
    void allocateMemory(uint32_t alignmentBytes = 0);
    bool uninitialized() const { return backingMemory == nullptr; }

    template <typename T>
    void launchFillValueGpuKernel(T value, T *mem, uint64_t numElements, uint32_t deviceNum, Stream stream);
    void fillGpuIdentityMatrixOnes(Stream stream);
    template <typename DATA_TYPE>
    void launchGpuFillRandom(void *mem, uint64_t numElements, double minValue, double maxValue, Stream stream);


    void construct(TensorPlacement placement, TensorDescriptor descriptor, uint32_t alignmentBytes);
};

}  // namespace ThorImplementation
