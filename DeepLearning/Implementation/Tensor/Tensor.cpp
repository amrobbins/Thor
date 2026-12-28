#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/ScopedGpu.h"

#include "Utilities/Common/SharedOwnership.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/GpuTailPageAllocation.h"
#include <cmath>
#include <map>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include "Utilities/Common/LowPrecisionFloat.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Expression/CudaHelpers.h"
using namespace ThorImplementation;
using namespace std;

atomic<unsigned long> Tensor::nextInstanceId(1);

uint32_t murmurHash(const void *key, int32_t len, uint32_t seed) {
    const uint32_t m = 0x5bd1e995;
    const int32_t r = 24;
    uint32_t h = seed ^ len;
    const uint8_t *data = (const uint8_t *)key;

    while (len >= 4) {
        uint32_t k = *(uint32_t *)data;
        k *= m;
        k ^= k >> r;
        k *= m;

        h *= m;
        h ^= k;
        data += 4;
        len -= 4;
    }

    switch (len) {
        case 3:
            h ^= data[2] << 16;
            // fallthrough
        case 2:
            h ^= data[1] << 8;
            // fallthrough
        case 1:
            h ^= data[0];
            h *= m;
            // fallthrough
    }

    h ^= h >> 13;
    h *= m;
    h ^= h >> 15;

    return h;
}

uint64_t murmurHash64(const void *key, int32_t len, uint64_t seed) {
    const uint64_t m = 0xc6a4a7935bd1e995;
    const int32_t r = 47;

    uint64_t h = seed ^ (len * m);

    const uint8_t *data = (const uint8_t *)key;

    while (len >= 8) {
        uint64_t k = *(uint64_t *)data;

        k *= m;
        k ^= k >> r;
        k *= m;

        h ^= k;
        h *= m;
        data += 8;
        len -= 8;
    }

    switch (len) {
        case 7:
            h ^= uint64_t(data[6]) << 48;
            // fallthrough
        case 6:
            h ^= uint64_t(data[5]) << 40;
            // fallthrough
        case 5:
            h ^= uint64_t(data[4]) << 32;
            // fallthrough
        case 4:
            h ^= uint64_t(data[3]) << 24;
            // fallthrough
        case 3:
            h ^= uint64_t(data[2]) << 16;
            // fallthrough
        case 2:
            h ^= uint64_t(data[1]) << 8;
            // fallthrough
        case 1:
            h ^= uint64_t(data[0]);
            h *= m;
    };

    h ^= h >> r;
    h *= m;
    h ^= h >> r;

    return h;
}

uint32_t Tensor::getThreadIdHash(uint32_t seed) {
    uint64_t long_hash = getThreadIdHash64(seed);
    return long_hash ^ (long_hash >> 31);
}

static inline uint64_t splitmixA64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t splitmixB64(uint64_t x) noexcept {
    x += 0xda942042e4dd58b5ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t Tensor::getThreadIdHash64(uint64_t seed) {
    uint64_t threadId = omp_get_thread_num();
    uint64_t tag = threadId;
    return splitmixA64(seed) ^ splitmixB64(tag);
}

Tensor::BackingMemory::~BackingMemory() noexcept {
    SharedOwnership::cleanupNoThrow("Tensor", "release backing memory", [&]() { releaseChecked(); });
}

void Tensor::BackingMemory::releaseChecked() {
    if (externalOwner != nullptr) {
        mem = nullptr;
        externalOwner.reset();
        return;
    }
    if (borrowedAllocation != nullptr) {
        // The memory belongs to the borrowed allocation, which frees it when its last user goes.
        mem = nullptr;
        borrowedAllocation.reset();
        return;
    }
    if (mem == nullptr)
        return;

    if (placement.getMemDevice() == TensorPlacement::MemDevices::CPU) {
        void *memory = mem;
        mem = nullptr;

        if (cpuMemPinnedViaCudaHostRegister) {
            cpuMemPinnedViaCudaHostRegister = false;
            const cudaError_t unregisterStatus = cudaHostUnregister(memory);
            free(memory);
            CUDA_CHECK(unregisterStatus);
        } else {
            CUDA_CHECK(cudaFreeHost(memory));
        }
        return;
    }

    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);

    int previousGpuNum = -1;
    CUDA_CHECK(cudaGetDevice(&previousGpuNum));
    const int targetGpuNum = placement.getDeviceNum();
    const bool switchGpu = previousGpuNum != targetGpuNum;
    if (switchGpu)
        CUDA_CHECK(ScopedGpu::setCurrentDevice(targetGpuNum));

    void *memory = mem;
    mem = nullptr;
    reportGpuTensorFree(memory);
    if (sharedTailPage.has_value()) {
        const GpuTailPageAllocation allocation = sharedTailPage.value();
        sharedTailPage.reset();
        try {
            releaseSharedTailPageAllocation(allocation);
        } catch (...) {
            if (switchGpu)
                (void)ScopedGpu::setCurrentDevice(previousGpuNum);
            throw;
        }
        if (switchGpu)
            CUDA_CHECK(ScopedGpu::setCurrentDevice(previousGpuNum));
        return;
    }
    const cudaError_t freeStatus = cudaFree(memory);
    const cudaError_t restoreStatus = switchGpu ? ScopedGpu::setCurrentDevice(previousGpuNum) : cudaSuccess;

    CUDA_CHECK(freeStatus);
    CUDA_CHECK(restoreStatus);
}

Tensor::Tensor(TensorPlacement placement, TensorDescriptor descriptor, uint32_t alignmentBytes) {
    construct(placement, descriptor, alignmentBytes);
}

Tensor Tensor::startOfAllocation(const Tensor &allocation, TensorDescriptor descriptor) {
    THOR_THROW_IF_FALSE(allocation.isInitialized());
    THOR_THROW_IF_FALSE(allocation.backingMemory->mem != nullptr);
    THOR_THROW_IF_FALSE(descriptor.getTotalNumElements() > 0);
    if (descriptor.getArraySizeInBytes() > allocation.getArraySizeInBytes()) {
        throw std::runtime_error("Tensor::startOfAllocation: a " + std::to_string(descriptor.getArraySizeInBytes()) +
                                 "-byte tensor does not fit in a " + std::to_string(allocation.getArraySizeInBytes()) +
                                 "-byte allocation (its 128 bytes of padding must stay past the tensor's end).");
    }
    // Borrow from the owner, so a handle made from a handle still names the real allocation.
    const std::shared_ptr<BackingMemory> &owner = allocation.backingMemory->borrowedAllocation != nullptr
                                                      ? allocation.backingMemory->borrowedAllocation
                                                      : allocation.backingMemory;
    Tensor tensor;
    tensor.placement = allocation.placement;
    tensor.descriptor = descriptor;
    tensor.backingMemory = std::make_shared<BackingMemory>(allocation.placement);
    tensor.backingMemory->mem = owner->mem;
    tensor.backingMemory->borrowedAllocation = owner;
    tensor.instanceId = nextInstanceId.fetch_add(1, std::memory_order_relaxed);
    return tensor;
}

Tensor Tensor::onBorrowedMemory(TensorPlacement placement, TensorDescriptor descriptor, void *address, std::shared_ptr<void> owner) {
    THOR_THROW_IF_FALSE(address != nullptr);
    THOR_THROW_IF_FALSE(owner != nullptr);
    THOR_THROW_IF_FALSE(descriptor.getTotalNumElements() > 0);
    Tensor tensor;
    tensor.placement = placement;
    tensor.descriptor = descriptor;
    tensor.backingMemory = std::make_shared<BackingMemory>(placement);
    tensor.backingMemory->mem = address;
    tensor.backingMemory->externalOwner = std::move(owner);
    tensor.instanceId = nextInstanceId.fetch_add(1, std::memory_order_relaxed);
    return tensor;
}

bool Tensor::paddingUsesSharedTailPage() const {
    if (!isInitialized() || backingMemory == nullptr)
        return false;
    const std::shared_ptr<BackingMemory> &owner =
        backingMemory->borrowedAllocation != nullptr ? backingMemory->borrowedAllocation : backingMemory;
    return owner->sharedTailPage.has_value();
}

bool Tensor::sharesMemoryWith(const Tensor &other) const {
    if (!isInitialized() || !other.isInitialized())
        return false;
    auto ownerOf = [](const Tensor &tensor) {
        return tensor.backingMemory->borrowedAllocation != nullptr ? tensor.backingMemory->borrowedAllocation.get()
                                                                   : tensor.backingMemory.get();
    };
    return ownerOf(*this) == ownerOf(other);
}

void Tensor::releaseValues() {
    THOR_THROW_IF_FALSE(!uninitialized());
    backingMemory->releaseChecked();
}

bool Tensor::valuesReleased() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return backingMemory->mem == nullptr;
}

struct Tensor::Fp8BlockState {
    // This tensor as a block-scaled FP8 copy: the way its blocks run, and its scales.
    std::optional<bool> blocksAlongRows;
    Tensor scales;
    // This tensor's copies: asked for, and stored.
    std::set<Fp8BlockCopyKey> requested;
    std::map<Fp8BlockCopyKey, Tensor> copies;
};

void Tensor::setFp8BlockScales(bool alongRows, const Tensor &scales) {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(!scales.uninitialized());
    const DataType dataType = descriptor.getDataType();
    if (dataType == DataType::FP16) {
        // A tensor-scaled FP16 copy (Fp16TensorScale.h): one scale for the tensor, 4 UINT32, kept as the copy along rows.
        if (descriptor.getNumDimensions() != 2 || !alongRows || scales.getDataType() != DataType::UINT32 || scales.getNumDimensions() != 1 ||
            scales.getTotalNumElements() != 4 || scales.getPlacement() != placement) {
            throw std::invalid_argument("Tensor::setFp8BlockScales: a tensor-scaled FP16 copy is an FP16 [rows, columns] tensor with its scale, 4 "
                                        "UINT32 on its device, as the copy along rows; not " + descriptor.toString() + ".");
        }
    } else {
        if ((dataType != DataType::FP8_E4M3 && dataType != DataType::FP8_E5M2) || descriptor.getNumDimensions() != 2) {
            throw std::invalid_argument("Tensor::setFp8BlockScales: block scales are of an FP8 [rows, columns] tensor, not " +
                                        descriptor.toString() + ".");
        }
        if (scales.getDataType() != DataType::UINT8 || scales.getNumDimensions() != 1 || scales.getPlacement() != placement) {
            throw std::invalid_argument("Tensor::setFp8BlockScales: block scales are a UINT8 vector on the tensor's device.");
        }
    }
    if (backingMemory->fp8BlockState == nullptr) backingMemory->fp8BlockState = std::make_shared<Fp8BlockState>();
    backingMemory->fp8BlockState->blocksAlongRows = alongRows;
    backingMemory->fp8BlockState->scales = scales;
}

bool Tensor::hasFp8BlockScales() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return backingMemory->fp8BlockState != nullptr && backingMemory->fp8BlockState->blocksAlongRows.has_value();
}

Tensor Tensor::getFp8BlockScales() const {
    if (!hasFp8BlockScales()) throw std::runtime_error("Tensor::getFp8BlockScales: the tensor is not a block-scaled FP8 tensor.");
    return backingMemory->fp8BlockState->scales;
}

bool Tensor::fp8BlocksRunAlongRows() const {
    if (!hasFp8BlockScales()) throw std::runtime_error("Tensor::fp8BlocksRunAlongRows: the tensor is not a block-scaled FP8 tensor.");
    return backingMemory->fp8BlockState->blocksAlongRows.value();
}

void Tensor::requestFp8BlockCopies(const std::set<Fp8BlockCopyKey> &copies) {
    THOR_THROW_IF_FALSE(!uninitialized());
    if (copies.empty()) return;
    if (descriptor.getNumDimensions() < 2) {
        throw std::invalid_argument("Tensor::requestFp8BlockCopies: block-scaled FP8 copies are of a [..., columns] tensor, not " +
                                    descriptor.toString() + ".");
    }
    if (backingMemory->fp8BlockState == nullptr) backingMemory->fp8BlockState = std::make_shared<Fp8BlockState>();
    backingMemory->fp8BlockState->requested.insert(copies.begin(), copies.end());
}

std::set<Fp8BlockCopyKey> Tensor::getFp8BlockCopyRequests() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return backingMemory->fp8BlockState == nullptr ? std::set<Fp8BlockCopyKey>{} : backingMemory->fp8BlockState->requested;
}

void Tensor::setFp8BlockCopy(const Tensor &copy) {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(!copy.uninitialized());
    if (!copy.hasFp8BlockScales() || descriptor.getNumDimensions() < 2 ||
        copy.getDimensions() != fp8BlockMatrixDimensions(descriptor.getDimensions()) || copy.getPlacement() != placement) {
        throw std::invalid_argument(
            "Tensor::setFp8BlockCopy: a copy is a block-scaled FP8 tensor (its scales set) of this tensor's matrix "
            "(fp8BlockMatrixDimensions) on its placement.");
    }
    if (backingMemory->fp8BlockState == nullptr) backingMemory->fp8BlockState = std::make_shared<Fp8BlockState>();
    backingMemory->fp8BlockState->copies.insert_or_assign(Fp8BlockCopyKey{copy.fp8BlocksRunAlongRows(), copy.getDataType()}, copy);
}

std::optional<Tensor> Tensor::getFp8BlockCopy(Fp8BlockCopyKey key) const {
    THOR_THROW_IF_FALSE(!uninitialized());
    if (backingMemory->fp8BlockState == nullptr) return std::nullopt;
    const auto found = backingMemory->fp8BlockState->copies.find(key);
    return found == backingMemory->fp8BlockState->copies.end() ? std::nullopt : std::optional<Tensor>(found->second);
}

bool Tensor::operator==(const Tensor &other) const {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(!other.uninitialized());
    return instanceId == other.instanceId;
}

bool Tensor::operator!=(const Tensor &other) const {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(!other.uninitialized());
    return instanceId != other.instanceId;
}

bool Tensor::operator<(const Tensor &other) const {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(!other.uninitialized());
    return instanceId < other.instanceId;
}

void Tensor::construct(TensorPlacement placement, TensorDescriptor descriptor, uint32_t alignmentBytes) {
    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::CPU ||
                        placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
    THOR_THROW_IF_FALSE(placement.getDeviceNum() >= 0);
    if (placement.getMemDevice() == TensorPlacement::MemDevices::CPU)
        THOR_THROW_IF_FALSE(placement.getDeviceNum() == 0);
    else
        THOR_THROW_IF_FALSE(placement.getDeviceNum() < (int)MachineEvaluator::instance().getNumGpus());
    this->placement = placement;

    this->descriptor = descriptor;

    backingMemory = std::make_shared<BackingMemory>(placement);
    instanceId = nextInstanceId.fetch_add(1, std::memory_order_relaxed);

    allocateMemory(alignmentBytes);
}

static inline bool isPow2(std::size_t x) { return x && ((x & (x - 1)) == 0); }

void Tensor::allocateMemory(uint32_t alignmentBytes) {
    THOR_THROW_IF_FALSE(backingMemory != nullptr);
    THOR_THROW_IF_FALSE(backingMemory->mem == nullptr);
    THOR_THROW_IF_FALSE(backingMemory->placement == placement);

    unsigned long numElements = descriptor.getTotalNumElements();
    THOR_THROW_IF_FALSE(numElements > 0);

    if (alignmentBytes != 0)
        THOR_THROW_IF_FALSE(isPow2(alignmentBytes));

    unsigned long memBytes = descriptor.getArraySizeInBytes();
    // All tensors add 128 bytes of padding to make reading and writing 32 * 4 bytes past the end safe.
    memBytes += 128;

    if (placement.getMemDevice() == TensorPlacement::MemDevices::CPU) {
        if (alignmentBytes <= 256) {
            // CUDA provides this alignment natively.
            CUDA_CHECK(cudaHostAlloc(&backingMemory->mem, memBytes, cudaHostAllocPortable));
        } else {
            void *p = nullptr;
            const int prc = posix_memalign(&p, alignmentBytes, memBytes);
            if (prc != 0 || p == nullptr)
                throw std::runtime_error(std::string("posix_memalign failed: ") + std::strerror(prc));

            // Pin it so it still behaves like cudaHostAlloc memory for GPU transfers.
            const cudaError_t registerStatus = cudaHostRegister(p, memBytes, cudaHostRegisterPortable);
            if (registerStatus != cudaSuccess) {
                free(p);
                CUDA_CHECK(registerStatus);
            }
            backingMemory->mem = p;
            backingMemory->cpuMemPinnedViaCudaHostRegister = true;
        }
        return;
    }

    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::GPU);

    int previousGpuNum = -1;
    CUDA_CHECK(cudaGetDevice(&previousGpuNum));
    const int targetGpuNum = placement.getDeviceNum();
    const bool switchGpu = previousGpuNum != targetGpuNum;
    if (switchGpu)
        CUDA_CHECK(ScopedGpu::setCurrentDevice(targetGpuNum));

    // A tensor whose size fills whole pages would take a page of its own for its 128 bytes of padding: map the GPU's
    // shared tail page there instead (GpuTailPageAllocation.h).
    const uint64_t payloadBytes = descriptor.getArraySizeInBytes();
    cudaError_t allocationStatus = cudaSuccess;
    std::string tailPageFailure;
    if (gpuPaddingSpillsIntoNewPage(payloadBytes, memBytes, gpuTailPageGranularity(targetGpuNum))) {
        try {
            GpuTailPageAllocation allocation = allocateWithSharedTailPage(targetGpuNum, payloadBytes);
            backingMemory->mem = allocation.address;
            backingMemory->sharedTailPage = allocation;
        } catch (const std::exception &error) {
            allocationStatus = cudaErrorMemoryAllocation;
            tailPageFailure = error.what();
        }
    } else {
        allocationStatus = cudaMalloc(&backingMemory->mem, memBytes);
    }
    if (allocationStatus != cudaSuccess) {
        size_t freeBytes = 0;
        size_t totalBytes = 0;
        const cudaError_t memoryInfoStatus = cudaMemGetInfo(&freeBytes, &totalBytes);
        const std::string allocationContext = currentGpuAllocationContext();
        const cudaError_t restoreStatus = switchGpu ? ScopedGpu::setCurrentDevice(previousGpuNum) : cudaSuccess;

        std::ostringstream message;
        message << "GPU tensor allocation failed with " << cudaGetErrorName(allocationStatus) << " ("
                << static_cast<int>(allocationStatus) << "): " << cudaGetErrorString(allocationStatus)
                << "; gpu=" << targetGpuNum
                << "; requested=" << formatGpuMemoryBytes(memBytes)
                << "; tensor_payload=" << formatGpuMemoryBytes(descriptor.getArraySizeInBytes())
                << "; dtype=" << descriptor.getElementTypeName()
                << "; dims=" << descriptor.toString();
        if (memoryInfoStatus == cudaSuccess) {
            message << "; free_before_failure=" << formatGpuMemoryBytes(static_cast<uint64_t>(freeBytes))
                    << "; total=" << formatGpuMemoryBytes(static_cast<uint64_t>(totalBytes));
        }
        if (!tailPageFailure.empty()) {
            message << "; shared_tail_page_allocation=\"" << tailPageFailure << "\"";
        }
        if (!allocationContext.empty()) {
            message << "; allocation_context=\"" << allocationContext << "\"";
        }
        if (restoreStatus != cudaSuccess) {
            message << "; additionally failed to restore CUDA device with " << cudaGetErrorName(restoreStatus)
                    << ": " << cudaGetErrorString(restoreStatus);
        }
        throw std::runtime_error(message.str());
    }
    reportGpuTensorAllocation(targetGpuNum, backingMemory->mem, memBytes, descriptor.getElementTypeName(), descriptor.getDimensions());

    const cudaError_t restoreStatus = switchGpu ? ScopedGpu::setCurrentDevice(previousGpuNum) : cudaSuccess;
    CUDA_CHECK(restoreStatus);
}

void *Tensor::getBaseMemPtr() const {
    THOR_THROW_IF_FALSE(isInitialized());
    THOR_THROW_IF_FALSE(backingMemory != nullptr);
    THOR_THROW_IF_FALSE(backingMemory->mem != nullptr);
    return backingMemory->mem;
}

static uint64_t checkedWholeByteElementSizeBytes(DataType dataType, const char *context) {
    const float size = TensorDescriptor::getElementSizeInBytes(dataType);
    if (size < 1.0f || size != std::floor(size)) {
        throw std::runtime_error(std::string(context) + " does not support sub-byte element types.");
    }
    return static_cast<uint64_t>(size);
}

static uint8_t *dataPointerWithElementOffset(void *mem, DataType dataType, uint64_t elementOffset) {
    if (elementOffset == 0) {
        return static_cast<uint8_t *>(mem);
    }
    const uint64_t elementSizeBytes = checkedWholeByteElementSizeBytes(dataType, "Tensor storage offsets");
    return static_cast<uint8_t *>(mem) + elementOffset * elementSizeBytes;
}

static std::vector<uint64_t> denseStridesForDims(const std::vector<uint64_t> &dims) {
    if (dims.empty()) {
        throw std::runtime_error("Tensor dense strides require non-empty dimensions.");
    }
    std::vector<uint64_t> strides(dims.size(), 1);
    for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i) {
        if (strides[static_cast<size_t>(i) + 1] > std::numeric_limits<uint64_t>::max() / dims[static_cast<size_t>(i) + 1]) {
            throw std::runtime_error("Tensor dense stride computation overflowed.");
        }
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i) + 1] * dims[static_cast<size_t>(i) + 1];
    }
    return strides;
}

template <typename ElementDataType>
ElementDataType *Tensor::getMemPtr() {
    THOR_THROW_IF_FALSE(isInitialized());
    THOR_THROW_IF_FALSE(backingMemory != nullptr);
    THOR_THROW_IF_FALSE(backingMemory->mem != nullptr);

    using BaseT = std::remove_cv_t<ElementDataType>;
    static_assert(!std::is_const_v<ElementDataType>, "Non-const getMemPtr() should not return const pointer type");

    // Ensure that if the convenience template parameter ElementDataType is used that it agrees with the descriptor
    if (!(is_same<BaseT, void>::value)) {
        if (descriptor.getDataType() == DataType::FP16)
            THOR_THROW_IF_FALSE((is_same<BaseT, half>::value));
        else if (descriptor.getDataType() == DataType::FP32)
            THOR_THROW_IF_FALSE((is_same<BaseT, float>::value));
        else if (descriptor.getDataType() == DataType::FP64)
            THOR_THROW_IF_FALSE((is_same<BaseT, double>::value));
        else if (is_same<BaseT, char>::value)
            THOR_THROW_IF_FALSE(descriptor.getDataType() == DataType::UINT8 || descriptor.getDataType() == DataType::INT8);
        else if (descriptor.getDataType() == DataType::INT8)
            THOR_THROW_IF_FALSE((is_same<BaseT, int8_t>::value));
        else if (descriptor.getDataType() == DataType::INT16)
            THOR_THROW_IF_FALSE((is_same<BaseT, int16_t>::value));
        else if (descriptor.getDataType() == DataType::INT32)
            THOR_THROW_IF_FALSE((is_same<BaseT, int32_t>::value));
        else if (descriptor.getDataType() == DataType::INT64)
            THOR_THROW_IF_FALSE((is_same<BaseT, int64_t>::value));
        else if (descriptor.getDataType() == DataType::UINT8)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint8_t>::value));
        else if (descriptor.getDataType() == DataType::UINT16)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint16_t>::value));
        else if (descriptor.getDataType() == DataType::UINT32)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint32_t>::value));
        else if (descriptor.getDataType() == DataType::UINT64)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint64_t>::value));
        else if (descriptor.getDataType() == DataType::BOOLEAN)
            THOR_THROW_IF_FALSE((is_same<BaseT, bool>::value));
        else if (descriptor.getDataType() == DataType::BF16)
            THOR_THROW_IF_FALSE((is_same<BaseT, __nv_bfloat16>::value));
        else if (descriptor.getDataType() == DataType::FP8_E4M3)
            THOR_THROW_IF_FALSE((is_same<BaseT, __nv_fp8_e4m3>::value));
        else if (descriptor.getDataType() == DataType::FP8_E5M2)
            THOR_THROW_IF_FALSE((is_same<BaseT, __nv_fp8_e5m2>::value));
        else
            THOR_UNREACHABLE();
    }
    return reinterpret_cast<ElementDataType *>(
        static_cast<uint8_t *>(getBaseMemPtr()));
}

template <typename ElementDataType>
const ElementDataType *Tensor::getMemPtr() const {
    THOR_THROW_IF_FALSE(isInitialized());
    THOR_THROW_IF_FALSE(backingMemory != nullptr);
    THOR_THROW_IF_FALSE(backingMemory->mem != nullptr);

    using BaseT = std::remove_cv_t<ElementDataType>;

    // Ensure that if the convenience template parameter ElementDataType is used that it agrees with the descriptor
    if (!(is_same<BaseT, void>::value)) {
        if (descriptor.getDataType() == DataType::FP16)
            THOR_THROW_IF_FALSE((is_same<BaseT, half>::value));
        else if (descriptor.getDataType() == DataType::FP32)
            THOR_THROW_IF_FALSE((is_same<BaseT, float>::value));
        else if (descriptor.getDataType() == DataType::FP64)
            THOR_THROW_IF_FALSE((is_same<BaseT, double>::value));
        else if (is_same<BaseT, char>::value)
            THOR_THROW_IF_FALSE(descriptor.getDataType() == DataType::UINT8 || descriptor.getDataType() == DataType::INT8);
        else if (descriptor.getDataType() == DataType::INT8)
            THOR_THROW_IF_FALSE((is_same<BaseT, int8_t>::value));
        else if (descriptor.getDataType() == DataType::INT16)
            THOR_THROW_IF_FALSE((is_same<BaseT, int16_t>::value));
        else if (descriptor.getDataType() == DataType::INT32)
            THOR_THROW_IF_FALSE((is_same<BaseT, int32_t>::value));
        else if (descriptor.getDataType() == DataType::INT64)
            THOR_THROW_IF_FALSE((is_same<BaseT, int64_t>::value));
        else if (descriptor.getDataType() == DataType::UINT8)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint8_t>::value));
        else if (descriptor.getDataType() == DataType::UINT16)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint16_t>::value));
        else if (descriptor.getDataType() == DataType::UINT32)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint32_t>::value));
        else if (descriptor.getDataType() == DataType::UINT64)
            THOR_THROW_IF_FALSE((is_same<BaseT, uint64_t>::value));
        else if (descriptor.getDataType() == DataType::BOOLEAN)
            THOR_THROW_IF_FALSE((is_same<BaseT, bool>::value));
        else if (descriptor.getDataType() == DataType::BF16)
            THOR_THROW_IF_FALSE((is_same<BaseT, __nv_bfloat16>::value));
        else if (descriptor.getDataType() == DataType::FP8_E4M3)
            THOR_THROW_IF_FALSE((is_same<BaseT, __nv_fp8_e4m3>::value));
        else if (descriptor.getDataType() == DataType::FP8_E5M2)
            THOR_THROW_IF_FALSE((is_same<BaseT, __nv_fp8_e5m2>::value));
        else
            THOR_UNREACHABLE();
    }

    return reinterpret_cast<const ElementDataType *>(
        static_cast<const uint8_t *>(getBaseMemPtr()));
}

template <typename ElementDataType>
ElementDataType Tensor::getElement(vector<unsigned long> dimensionIndex) {
    THOR_THROW_IF_FALSE(!uninitialized());

#ifdef THOR_DEBUG
    // This seems like too much overhead to get just one element, so it is explicitly removed for release.
    if (descriptor.getDataType() == DataType::FP16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, half>::value));
    else if (descriptor.getDataType() == DataType::FP32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, float>::value));
    else if (descriptor.getDataType() == DataType::FP64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, double>::value));
    else if (descriptor.getDataType() == DataType::INT8)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int8_t>::value));
    else if (descriptor.getDataType() == DataType::INT16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int16_t>::value));
    else if (descriptor.getDataType() == DataType::INT32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int32_t>::value));
    else if (descriptor.getDataType() == DataType::INT64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int64_t>::value));
    else if (descriptor.getDataType() == DataType::UINT8)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint8_t>::value));
    else if (descriptor.getDataType() == DataType::UINT16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint16_t>::value));
    else if (descriptor.getDataType() == DataType::UINT32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint32_t>::value));
    else if (descriptor.getDataType() == DataType::UINT64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint64_t>::value));
    else if (descriptor.getDataType() == DataType::BOOLEAN)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, bool>::value));
    else if (descriptor.getDataType() == DataType::BF16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_bfloat16>::value));
    else if (descriptor.getDataType() == DataType::FP8_E4M3)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_fp8_e4m3>::value));
    else if (descriptor.getDataType() == DataType::FP8_E5M2)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_fp8_e5m2>::value));
    else
        THOR_UNREACHABLE();
#endif

    return *getElementPointer<ElementDataType>(dimensionIndex);
}

template <typename ElementDataType>
void Tensor::setElement(std::vector<unsigned long> dimensionIndex, const ElementDataType &value) {
    THOR_THROW_IF_FALSE(!uninitialized());

#ifdef THOR_DEBUG
    // This seems like too much overhead to get just one element, so it is explicitly removed for release.
    if (descriptor.getDataType() == DataType::FP16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, half>::value));
    else if (descriptor.getDataType() == DataType::FP32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, float>::value));
    else if (descriptor.getDataType() == DataType::FP64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, double>::value));
    else if (descriptor.getDataType() == DataType::INT8)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int8_t>::value));
    else if (descriptor.getDataType() == DataType::INT16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int16_t>::value));
    else if (descriptor.getDataType() == DataType::INT32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int32_t>::value));
    else if (descriptor.getDataType() == DataType::INT64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int64_t>::value));
    else if (descriptor.getDataType() == DataType::UINT8)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint8_t>::value));
    else if (descriptor.getDataType() == DataType::UINT16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint16_t>::value));
    else if (descriptor.getDataType() == DataType::UINT32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint32_t>::value));
    else if (descriptor.getDataType() == DataType::UINT64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint64_t>::value));
    else if (descriptor.getDataType() == DataType::BOOLEAN)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, bool>::value));
    else if (descriptor.getDataType() == DataType::BF16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_bfloat16>::value));
    else if (descriptor.getDataType() == DataType::FP8_E4M3)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_fp8_e4m3>::value));
    else if (descriptor.getDataType() == DataType::FP8_E5M2)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_fp8_e5m2>::value));
    else
        THOR_UNREACHABLE();
#endif

    *getElementPointer<ElementDataType>(dimensionIndex) = value;
}

template <typename ElementDataType>
ElementDataType *Tensor::getElementPointer(std::vector<unsigned long> dimensionIndex) {
    THOR_THROW_IF_FALSE(!uninitialized());

#ifdef THOR_DEBUG
    // This seems like too much overhead to get just one element, so it is explicitly removed for release.
    if (descriptor.getDataType() == DataType::FP16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, half>::value));
    else if (descriptor.getDataType() == DataType::FP32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, float>::value));
    else if (descriptor.getDataType() == DataType::FP64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, double>::value));
    else if (descriptor.getDataType() == DataType::INT8)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int8_t>::value));
    else if (descriptor.getDataType() == DataType::INT16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int16_t>::value));
    else if (descriptor.getDataType() == DataType::INT32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int32_t>::value));
    else if (descriptor.getDataType() == DataType::INT64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, int64_t>::value));
    else if (descriptor.getDataType() == DataType::UINT8)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint8_t>::value));
    else if (descriptor.getDataType() == DataType::UINT16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint16_t>::value));
    else if (descriptor.getDataType() == DataType::UINT32)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint32_t>::value));
    else if (descriptor.getDataType() == DataType::UINT64)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, uint64_t>::value));
    else if (descriptor.getDataType() == DataType::BOOLEAN)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, bool>::value));
    else if (descriptor.getDataType() == DataType::BF16)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_bfloat16>::value));
    else if (descriptor.getDataType() == DataType::FP8_E4M3)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_fp8_e4m3>::value));
    else if (descriptor.getDataType() == DataType::FP8_E5M2)
        THOR_THROW_IF_FALSE((is_same<ElementDataType, __nv_fp8_e5m2>::value));
    else
        THOR_UNREACHABLE();
#endif

    const std::vector<uint64_t> dims = getDimensions();
    const std::vector<uint64_t> strides = getStridesElements();
    THOR_THROW_IF_FALSE(dimensionIndex.size() <= dims.size());
    uint64_t elementOffset = 0;
    for (size_t i = 0; i < dimensionIndex.size(); ++i) {
        THOR_THROW_IF_FALSE(dimensionIndex[i] < dims[i]);
        elementOffset += dimensionIndex[i] * strides[i];
    }
    return reinterpret_cast<ElementDataType *>(dataPointerWithElementOffset(getBaseMemPtr(), descriptor.getDataType(), elementOffset));
}

// Use same memory, but change dimension sizes, must be exactly the same number of elements.
void Tensor::reshape(vector<unsigned long> dimensions) { descriptor.reshape(dimensions); }

std::vector<uint64_t> Tensor::getStridesElements() const {
    THOR_THROW_IF_FALSE(isInitialized());
    return denseStridesForDims(getDimensions());
}

bool Tensor::isDenseContiguous() const {
    THOR_THROW_IF_FALSE(isInitialized());
    return true;
}

bool Tensor::isAligned(uint64_t bytes) const {
    THOR_THROW_IF_FALSE(isInitialized());
    THOR_THROW_IF_FALSE(bytes != 0 && (bytes & (bytes - 1)) == 0);
    return (reinterpret_cast<uintptr_t>(getMemPtr<void>()) & static_cast<uintptr_t>(bytes - 1)) == 0;
}

uint64_t Tensor::alignmentBytes(uint64_t limit) const {
    THOR_THROW_IF_FALSE(limit != 0 && (limit & (limit - 1)) == 0);
    uint64_t alignment = 1;
    while (alignment < limit && isAligned(alignment * 2)) alignment *= 2;
    return alignment;
}

// Stream is on either the source or dest device
void Tensor::copyFromAsync(Tensor source, Stream stream) {
    THOR_THROW_IF_FALSE(!uninitialized());
    vector<int> devicesInvolved;
    if (source.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU)
        devicesInvolved.push_back(source.getPlacement().getDeviceNum());
    if (getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU)
        devicesInvolved.push_back(getPlacement().getDeviceNum());
    if (!devicesInvolved.empty())
        THOR_THROW_IF_FALSE(stream.getGpuNum() == devicesInvolved[0] ||
                            (devicesInvolved.size() == 2 && stream.getGpuNum() == devicesInvolved[1]));
    copyFromAsyncImpl(source, stream);
}

// One same-type byte copy between any two placements, on copyStream.
static void copyBytesAsync(void *destMem,
                           const TensorPlacement &destPlacement,
                           const void *sourceMem,
                           const TensorPlacement &sourcePlacement,
                           uint64_t numBytes,
                           Stream copyStream) {
    const bool sourceOnGpu = sourcePlacement.getMemDevice() == TensorPlacement::MemDevices::GPU;
    const bool destOnGpu = destPlacement.getMemDevice() == TensorPlacement::MemDevices::GPU;
    if (!sourceOnGpu && !destOnGpu) {
        ScopedGpu scopedGpu(0);  // CPU local stream belongs to gpu 0
        CUDA_CHECK(cudaMemcpyAsync(destMem, sourceMem, numBytes, cudaMemcpyHostToHost, copyStream.getStream()));
    } else if (!sourceOnGpu) {
        ScopedGpu scopedGpu(destPlacement.getDeviceNum());
        CUDA_CHECK(cudaMemcpyAsync(destMem, sourceMem, numBytes, cudaMemcpyHostToDevice, copyStream.getStream()));
    } else if (!destOnGpu) {
        ScopedGpu scopedGpu(sourcePlacement.getDeviceNum());
        CUDA_CHECK(cudaMemcpyAsync(destMem, sourceMem, numBytes, cudaMemcpyDeviceToHost, copyStream.getStream()));
    } else if (destPlacement.getDeviceNum() == sourcePlacement.getDeviceNum()) {
        ScopedGpu scopedGpu(destPlacement.getDeviceNum());
        CUDA_CHECK(cudaMemcpyAsync(destMem, sourceMem, numBytes, cudaMemcpyDeviceToDevice, copyStream.getStream()));
    } else {
        ScopedGpu scopedGpu(destPlacement.getDeviceNum());
        CUDA_CHECK(cudaMemcpyPeerAsync(
            destMem, destPlacement.getDeviceNum(), sourceMem, sourcePlacement.getDeviceNum(), numBytes, copyStream.getStream()));
    }
}

void Tensor::copyElementsFromAsync(Tensor source, uint64_t numElements, Stream stream) {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(!source.uninitialized());
    if (source.getDataType() != getDataType()) {
        throw std::invalid_argument("Tensor::copyElementsFromAsync requires source and destination of the same data type.");
    }
    if (numElements > source.getTotalNumElements() || numElements > getTotalNumElements()) {
        throw std::invalid_argument("Tensor::copyElementsFromAsync copies " + to_string(numElements) + " elements, but the source holds " +
                                    to_string(source.getTotalNumElements()) + " and the destination " + to_string(getTotalNumElements()) +
                                    ".");
    }
    if (numElements == 0 || (source.getTensorId() == getTensorId() && source.getMemPtr<void>() == getMemPtr<void>())) {
        return;
    }
    vector<int> devicesInvolved;
    if (source.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU)
        devicesInvolved.push_back(source.getPlacement().getDeviceNum());
    if (getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU)
        devicesInvolved.push_back(getPlacement().getDeviceNum());
    if (!devicesInvolved.empty())
        THOR_THROW_IF_FALSE(stream.getGpuNum() == devicesInvolved[0] ||
                            (devicesInvolved.size() == 2 && stream.getGpuNum() == devicesInvolved[1]));

    const uint64_t elementBytes = getArraySizeInBytes() / getTotalNumElements();
    THOR_THROW_IF_FALSE(elementBytes * getTotalNumElements() == getArraySizeInBytes());
    copyBytesAsync(getMemPtr<void>(), placement, source.getMemPtr<void>(), source.placement, numElements * elementBytes, stream);
}

void Tensor::downloadSection(Tensor &source, Stream &stream, uint64_t sourceOffset, uint64_t destOffset, uint64_t sizeBytes) {
    if (source.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
        THOR_THROW_IF_FALSE(stream.getGpuNum() == source.getPlacement().getDeviceNum());
    }

    // Check that access is within range
    uint64_t destArraySizeBytes = descriptor.getArraySizeInBytes();
    uint64_t sourceArraySizeBytes = source.descriptor.getArraySizeInBytes();
    THOR_THROW_IF_FALSE(destOffset + sizeBytes <= destArraySizeBytes);
    THOR_THROW_IF_FALSE(sourceOffset + sizeBytes <= sourceArraySizeBytes);

    uint8_t *destMemBytes = static_cast<uint8_t *>(getMemPtr<void>());
    uint8_t *sourceMemBytes = static_cast<uint8_t *>(source.getMemPtr<void>());
    CUDA_CHECK(
        cudaMemcpyAsync(destMemBytes + destOffset, sourceMemBytes + sourceOffset, sizeBytes, cudaMemcpyDeviceToHost, stream.getStream()));
}

void Tensor::uploadSection(Tensor &dest, Stream &stream, uint64_t sourceOffset, uint64_t destOffset, uint64_t sizeBytes) {
    if (dest.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
        THOR_THROW_IF_FALSE(stream.getGpuNum() == dest.getPlacement().getDeviceNum());
    }

    // Check that access is within range
    uint64_t sourceArraySizeBytes = descriptor.getArraySizeInBytes();
    uint64_t destArraySizeBytes = dest.descriptor.getArraySizeInBytes();
    THOR_THROW_IF_FALSE(sourceOffset + sizeBytes <= sourceArraySizeBytes);
    THOR_THROW_IF_FALSE(destOffset + sizeBytes <= destArraySizeBytes);

    uint8_t *sourceMemBytes = static_cast<uint8_t *>(getMemPtr<void>());
    uint8_t *destMemBytes = static_cast<uint8_t *>(dest.getMemPtr<void>());
    CUDA_CHECK(
        cudaMemcpyAsync(destMemBytes + destOffset, sourceMemBytes + sourceOffset, sizeBytes, cudaMemcpyHostToDevice, stream.getStream()));
}

TensorDescriptor Tensor::getDescriptor() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return descriptor;
}

void Tensor::copyFromAsyncImpl(Tensor source, Stream copyStream) {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(!source.uninitialized());

    void *destMem = getMemPtr<void>();
    void *sourceMem = source.getMemPtr<void>();
    if (destMem == sourceMem && source.getDescriptor().getDataType() == getDescriptor().getDataType()) {
        return;
    }

    THOR_THROW_IF_FALSE(copyStream.isInitialized());

    // must have the same number of elements
    TensorDescriptor sourceDescriptor = source.getDescriptor();
    TensorDescriptor destDescriptor = getDescriptor();
    if (sourceDescriptor.getTotalNumElements() != destDescriptor.getTotalNumElements()) {
        printf("Error: total number of elements does not match when copying tensors.\n source dimensions %s\n dest dimensions %s\n",
               source.dimensionsToString().c_str(),
               dimensionsToString().c_str());
        fflush(stdout);
    }
    THOR_THROW_IF_FALSE(sourceDescriptor.getTotalNumElements() == destDescriptor.getTotalNumElements());

    int sourceDeviceNum = source.placement.getDeviceNum();
    int destDeviceNum = placement.getDeviceNum();

    // A copy changes the data type only within one placement (a conversion from one tensor into another). A copy that
    // would also change placement is refused, whichever way the type goes: it needs a staging tensor on one side,
    // which C++ callers make explicit (copy, then convert, or convert, then copy) so a slow path is never hidden. The
    // Python binding's copy_from_async makes that temporary itself.
    if (sourceDescriptor.getDataType() != destDescriptor.getDataType() && source.placement != placement) {
        throw runtime_error("Tensor::copyFromAsync refuses a copy that changes both the placement and the data type (" +
                            TensorDescriptor::getElementTypeName(sourceDescriptor.getDataType()) + " to " +
                            TensorDescriptor::getElementTypeName(destDescriptor.getDataType()) +
                            "): copy into a tensor of the source's type on the destination placement and convert there, "
                            "or convert on the source placement and copy");
    }

    if (source.placement.getMemDevice() == TensorPlacement::MemDevices::CPU &&
        placement.getMemDevice() == TensorPlacement::MemDevices::CPU) {
        if (sourceDescriptor.getDataType() == destDescriptor.getDataType()) {
            copyBytesAsync(destMem, placement, sourceMem, source.placement, sourceDescriptor.getArraySizeInBytes(), copyStream);
        } else {
            ScopedGpu scopedGpu(0);  // CPU local stream belongs to gpu 0
            // Convert between data types on the CPU, out of place (TypeConverter refuses overlapping tensors).
            TypeConverter::convertType(source,
                                       *this,
                                       sourceDescriptor.getDataType(),
                                       destDescriptor.getDataType(),
                                       destDescriptor.getTotalNumElements(),
                                       copyStream);
        }
    } else if (source.placement.getMemDevice() == TensorPlacement::MemDevices::CPU &&
               placement.getMemDevice() == TensorPlacement::MemDevices::GPU) {
        copyBytesAsync(destMem, placement, sourceMem, source.placement, sourceDescriptor.getArraySizeInBytes(), copyStream);
    } else if (source.placement.getMemDevice() == TensorPlacement::MemDevices::GPU &&
               placement.getMemDevice() == TensorPlacement::MemDevices::CPU) {
        copyBytesAsync(destMem, placement, sourceMem, source.placement, sourceDescriptor.getArraySizeInBytes(), copyStream);
    } else if (source.placement.getMemDevice() == TensorPlacement::MemDevices::GPU &&
               placement.getMemDevice() == TensorPlacement::MemDevices::GPU) {
        if (destDeviceNum == sourceDeviceNum) {
            // Local copy
            if (sourceDescriptor.getDataType() == destDescriptor.getDataType()) {
                copyBytesAsync(destMem, placement, sourceMem, source.placement, sourceDescriptor.getArraySizeInBytes(), copyStream);
            } else {
                ScopedGpu scopedGpu(destDeviceNum);
                // Convert between data types on the device, out of place (TypeConverter refuses overlapping tensors).
                TypeConverter::convertType(sourceMem,
                                           destMem,
                                           sourceDescriptor.getDataType(),
                                           destDescriptor.getDataType(),
                                           sourceDescriptor.getTotalNumElements(),
                                           copyStream,
                                           sourceDeviceNum);
            }
        } else {
            // Cross device copy
            copyBytesAsync(destMem, placement, sourceMem, source.placement, sourceDescriptor.getArraySizeInBytes(), copyStream);
        }
    } else {
        THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::CPU ||
                            placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
        THOR_THROW_IF_FALSE(source.placement.getMemDevice() == TensorPlacement::MemDevices::CPU ||
                            source.placement.getMemDevice() == TensorPlacement::MemDevices::GPU);
    }
}

void Tensor::memset(int8_t value, uint64_t numElements) {
    // On GPU this would require device synchronization so this is not supported.
    THOR_THROW_IF_FALSE(placement.getMemDevice() != TensorPlacement::MemDevices::GPU);
    THOR_THROW_IF_FALSE(placement.getMemDevice() == TensorPlacement::MemDevices::CPU);

    uint64_t numBytes;
    if (numElements == 0) {
        numBytes = getArraySizeInBytes();
    } else {
        numBytes = numElements * (getArraySizeInBytes() / getTotalNumElements());
    }

    // invoke global memset instead of member function memset
    ::memset(getMemPtr<void>(), value, numBytes);
}

struct IdentityMatrixArgs : HostFunctionArgsBase {
    IdentityMatrixArgs(Tensor tensor) : tensor(tensor) {}
    Tensor tensor;
};

// A host double into a tensor element: castToStorage (FP16 / BF16 / FP8 through FP32, as Rounding.h defines; integers by
// Thor's float -> integer rule).
template <typename T>
inline T castCpuTensorValue(double value) {
    return ThorLowPrecision::castToStorage<T>(value);
}

template <typename T>
static void fillCpuIdentityMatrixOnesTyped(Tensor tensor) {
    uint64_t N = tensor.getDimensions()[0];
    T *mem = tensor.getMemPtr<T>();
    const T one = castCpuTensorValue<T>(1.0);
    for (uint64_t i = 0; i < N; ++i)
        mem[i * N + i] = one;
}

void fillCpuIdentityMatrixOnes(void *data) {
    HostFunctionArgsBase *baseArgs = static_cast<HostFunctionArgsBase *>(data);
    THOR_THROW_IF_FALSE(baseArgs != nullptr);
    IdentityMatrixArgs *args = dynamic_cast<IdentityMatrixArgs *>(baseArgs);
    THOR_THROW_IF_FALSE(args != nullptr);

    THOR_THROW_IF_FALSE(args->tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::CPU);
    DataType dataType = args->tensor.getDataType();

    if (dataType == DataType::FP16)
        fillCpuIdentityMatrixOnesTyped<half>(args->tensor);
    else if (dataType == DataType::BF16)
        fillCpuIdentityMatrixOnesTyped<__nv_bfloat16>(args->tensor);
    else if (dataType == DataType::FP8_E4M3)
        fillCpuIdentityMatrixOnesTyped<__nv_fp8_e4m3>(args->tensor);
    else if (dataType == DataType::FP8_E5M2)
        fillCpuIdentityMatrixOnesTyped<__nv_fp8_e5m2>(args->tensor);
    else if (dataType == DataType::FP32)
        fillCpuIdentityMatrixOnesTyped<float>(args->tensor);
    else if (dataType == DataType::FP64)
        fillCpuIdentityMatrixOnesTyped<double>(args->tensor);
    else if (dataType == DataType::INT8)
        fillCpuIdentityMatrixOnesTyped<int8_t>(args->tensor);
    else if (dataType == DataType::INT16)
        fillCpuIdentityMatrixOnesTyped<int16_t>(args->tensor);
    else if (dataType == DataType::INT32)
        fillCpuIdentityMatrixOnesTyped<int32_t>(args->tensor);
    else if (dataType == DataType::INT64)
        fillCpuIdentityMatrixOnesTyped<int64_t>(args->tensor);
    else if (dataType == DataType::UINT8)
        fillCpuIdentityMatrixOnesTyped<uint8_t>(args->tensor);
    else if (dataType == DataType::UINT16)
        fillCpuIdentityMatrixOnesTyped<uint16_t>(args->tensor);
    else if (dataType == DataType::UINT32)
        fillCpuIdentityMatrixOnesTyped<uint32_t>(args->tensor);
    else if (dataType == DataType::UINT64)
        fillCpuIdentityMatrixOnesTyped<uint64_t>(args->tensor);
    else if (dataType == DataType::BOOLEAN)
        fillCpuIdentityMatrixOnesTyped<bool>(args->tensor);
    else
        THOR_UNREACHABLE();
}

Tensor Tensor::identityMatrix(uint32_t N, TensorPlacement placement, DataType dataType, Stream stream) {
    Tensor tensor(placement, TensorDescriptor(dataType, {N, N}));

    if (placement.getMemDevice() == TensorPlacement::MemDevices::CPU) {
        tensor.memsetAsync(stream, 0);
        std::unique_ptr<HostFunctionArgsBase> args(new IdentityMatrixArgs(tensor));
        stream.enqueueHostFunction(fillCpuIdentityMatrixOnes, std::move(args));
    } else {
        tensor.memsetAsync(stream, 0);
        tensor.fillGpuIdentityMatrixOnes(stream);
    }

    return tensor;
}

Tensor Tensor::zeros(TensorPlacement placement, TensorDescriptor descriptor, Stream stream) {
    Tensor tensor(placement, descriptor);
    tensor.fillZero(stream);
    return tensor;
}

Tensor Tensor::randoms(TensorPlacement placement, TensorDescriptor descriptor, Stream stream, double minValue, double maxValue) {
    Tensor tensor(placement, descriptor);
    tensor.fillRandom(minValue, maxValue, stream);
    return tensor;
}

Tensor Tensor::values(TensorPlacement placement, TensorDescriptor descriptor, Stream stream, double value) {
    Tensor tensor(placement, descriptor);
    tensor.fill(value, stream);
    return tensor;
}

struct MemsetArgs : HostFunctionArgsBase {
    MemsetArgs(Tensor tensor, int8_t value, uint64_t numElements) : tensor(tensor), value(value), numElements(numElements) {}
    Tensor tensor;
    int8_t value;
    uint64_t numElements;
};

void callMemsetOnTensor(void *data) {
    HostFunctionArgsBase *baseArgs = static_cast<HostFunctionArgsBase *>(data);
    THOR_THROW_IF_FALSE(baseArgs != nullptr);
    MemsetArgs *args = dynamic_cast<MemsetArgs *>(baseArgs);
    THOR_THROW_IF_FALSE(args != nullptr);
    args->tensor.memset(args->value, args->numElements);
}

void Tensor::memsetAsync(Stream stream, int8_t value, uint64_t numElements) {
    if (placement.getMemDevice() == TensorPlacement::MemDevices::GPU) {
        uint64_t numBytes;
        if (numElements == 0) {
            numBytes = getArraySizeInBytes();
        } else {
            numBytes = numElements * (getArraySizeInBytes() / getTotalNumElements());
        }

        ScopedGpu scopedGpu(placement.getDeviceNum());
        CUDA_CHECK(cudaMemsetAsync(getMemPtr<void>(), value, numBytes, stream));
    } else {
        std::unique_ptr<HostFunctionArgsBase> args(new MemsetArgs(*this, value, numElements));
        stream.enqueueHostFunction(callMemsetOnTensor, std::move(args));
    }
}

struct MemsetBytesArgs : HostFunctionArgsBase {
    MemsetBytesArgs(Tensor tensor, int8_t value, uint64_t firstByte, uint64_t numBytes)
        : tensor(tensor), value(value), firstByte(firstByte), numBytes(numBytes) {}
    Tensor tensor;  // keeps the storage alive until the host function runs
    int8_t value;
    uint64_t firstByte;
    uint64_t numBytes;
};

void callMemsetBytesOnTensor(void *data) {
    MemsetBytesArgs *args = dynamic_cast<MemsetBytesArgs *>(static_cast<HostFunctionArgsBase *>(data));
    THOR_THROW_IF_FALSE(args != nullptr);
    ::memset(static_cast<uint8_t *>(args->tensor.getMemPtr<void>()) + args->firstByte, args->value, args->numBytes);
}

void Tensor::memsetElementsAsync(Stream stream, int8_t value, uint64_t firstElement, uint64_t numElements) {
    THOR_THROW_IF_FALSE(!uninitialized());
    const uint64_t totalElements = getTotalNumElements();
    if (firstElement > totalElements || numElements > totalElements - firstElement) {
        throw std::invalid_argument("Tensor::memsetElementsAsync range [" + to_string(firstElement) + ", " +
                                    to_string(firstElement) + " + " + to_string(numElements) + ") is outside the tensor's " +
                                    to_string(totalElements) + " elements.");
    }
    if (numElements == 0) {
        return;
    }
    const uint64_t elementBytes = getArraySizeInBytes() / totalElements;
    THOR_THROW_IF_FALSE(elementBytes * totalElements == getArraySizeInBytes());
    const uint64_t firstByte = firstElement * elementBytes;
    const uint64_t numBytes = numElements * elementBytes;

    if (placement.getMemDevice() == TensorPlacement::MemDevices::GPU) {
        ScopedGpu scopedGpu(placement.getDeviceNum());
        CUDA_CHECK(cudaMemsetAsync(static_cast<uint8_t *>(getMemPtr<void>()) + firstByte, value, numBytes, stream));
    } else {
        std::unique_ptr<HostFunctionArgsBase> args(new MemsetBytesArgs(*this, value, firstByte, numBytes));
        stream.enqueueHostFunction(callMemsetBytesOnTensor, std::move(args));
    }
}

string Tensor::dimensionsToString() {
    string s = "[";
    vector<uint64_t> dimensions = getDimensions();
    for (uint32_t i = 0; i < dimensions.size(); ++i) {
        if (i > 0)
            s += ", ";
        s += to_string(dimensions[i]);
    }
    s += "]";
    return s;
}

struct FillRandomArgs : HostFunctionArgsBase {
    FillRandomArgs(Tensor tensor, double minValue, double maxValue) : tensor(tensor), minValue(minValue), maxValue(maxValue) {}
    Tensor tensor;
    double minValue;
    double maxValue;
};

template <typename T>
static void fillCpuRandomFloating(Tensor tensor, double minValue, double maxValue, uint32_t numProcs, uint64_t elementsPerThread) {
    const uint64_t numElements = tensor.getTotalNumElements();
    T *mem = tensor.getMemPtr<T>();
    if (numProcs > 1) {
#pragma omp parallel num_threads(numProcs)
        {
            random_device rd;
            uint32_t seed = Tensor::getThreadIdHash(rd());
            mt19937 gen(seed);
            uniform_real_distribution<double> dis(minValue, maxValue);

#pragma omp for schedule(static, elementsPerThread)
            for (uint64_t i = 0; i < numElements; ++i) {
                mem[i] = castCpuTensorValue<T>(dis(gen));
            }
        }
    } else {
        random_device rd;
        uint32_t seed = Tensor::getThreadIdHash(rd());
        mt19937 gen(seed);
        uniform_real_distribution<double> dis(minValue, maxValue);

        for (uint64_t i = 0; i < numElements; ++i) {
            mem[i] = castCpuTensorValue<T>(dis(gen));
        }
    }
}

template <typename T, typename DISTRIBUTION_VALUE_TYPE>
static void fillCpuRandomIntegral(
    Tensor tensor, DISTRIBUTION_VALUE_TYPE minValue, DISTRIBUTION_VALUE_TYPE maxValue, uint32_t numProcs, uint64_t elementsPerThread) {
    const uint64_t numElements = tensor.getTotalNumElements();
    T *mem = tensor.getMemPtr<T>();
    if (numProcs > 1) {
#pragma omp parallel num_threads(numProcs)
        {
            random_device rd;
            uint32_t seed = Tensor::getThreadIdHash(rd());
            mt19937 gen(seed);
            uniform_int_distribution<DISTRIBUTION_VALUE_TYPE> dis(minValue, maxValue);

#pragma omp for schedule(static, elementsPerThread)
            for (uint64_t i = 0; i < numElements; ++i) {
                mem[i] = static_cast<T>(dis(gen));
            }
        }
    } else {
        random_device rd;
        uint32_t seed = Tensor::getThreadIdHash(rd());
        mt19937 gen(seed);
        uniform_int_distribution<DISTRIBUTION_VALUE_TYPE> dis(minValue, maxValue);

        for (uint64_t i = 0; i < numElements; ++i) {
            mem[i] = static_cast<T>(dis(gen));
        }
    }
}

void fillCpuRandom(void *data) {
    HostFunctionArgsBase *baseArgs = static_cast<HostFunctionArgsBase *>(data);
    THOR_THROW_IF_FALSE(baseArgs != nullptr);
    FillRandomArgs *args = dynamic_cast<FillRandomArgs *>(baseArgs);
    THOR_THROW_IF_FALSE(args != nullptr);

    THOR_THROW_IF_FALSE(args->tensor.getPlacement().getMemDevice() == TensorPlacement::MemDevices::CPU);
    DataType dataType = args->tensor.getDataType();

    Tensor tensor = args->tensor;
    double minValue = args->minValue;
    double maxValue = args->maxValue;
    if (minValue > maxValue)
        swap(minValue, maxValue);
    uint64_t numElements = tensor.getTotalNumElements();
    const uint32_t numProcs = max(min((uint64_t)omp_get_num_procs(), numElements / 500000), uint64_t(1));
    const uint64_t elementsPerThread = (numElements + (numProcs - 1)) / numProcs;

    if (dataType == DataType::FP16)
        fillCpuRandomFloating<half>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::BF16)
        fillCpuRandomFloating<__nv_bfloat16>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::FP8_E4M3)
        fillCpuRandomFloating<__nv_fp8_e4m3>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::FP8_E5M2)
        fillCpuRandomFloating<__nv_fp8_e5m2>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::FP32)
        fillCpuRandomFloating<float>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::FP64)
        fillCpuRandomFloating<double>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::INT8)
        fillCpuRandomIntegral<int8_t, int16_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::INT16)
        fillCpuRandomIntegral<int16_t, int32_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::INT32)
        fillCpuRandomIntegral<int32_t, int64_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::INT64)
        fillCpuRandomIntegral<int64_t, int64_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT8)
        fillCpuRandomIntegral<uint8_t, uint16_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT16)
        fillCpuRandomIntegral<uint16_t, uint32_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT32)
        fillCpuRandomIntegral<uint32_t, uint64_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT64)
        fillCpuRandomIntegral<uint64_t, uint64_t>(tensor, minValue, maxValue, numProcs, elementsPerThread);
    else if (dataType == DataType::BOOLEAN)
        fillCpuRandomIntegral<bool, uint16_t>(tensor, 0, 1, numProcs, elementsPerThread);
    else
        THOR_UNREACHABLE();
}

// fillRandom draws from [minValue, maxValue]; an integer type draws uniform integers in [trunc(minValue),
// trunc(maxValue)], on the CPU and on the GPU. A range the element
// type cannot hold, or a NaN bound, is refused, so there is no saturating or wrapping policy for it. BOOLEAN ignores the
// range.
static void refuseRandomRangeOutsideType(DataType dataType, double minValue, double maxValue) {
    bool inside = true;
    double low = 0.0;
    double high = 0.0;
    auto signedBits = [&](int bits) {
        low = -std::ldexp(1.0, bits - 1);
        high = std::ldexp(1.0, bits - 1) - 1.0;
        // 2^(N-1) is exact in a double and 2^63 - 1 is not, so compare against the exclusive bound.
        inside = std::trunc(minValue) >= low && std::trunc(maxValue) < std::ldexp(1.0, bits - 1);
    };
    auto unsignedBits = [&](int bits) {
        high = std::ldexp(1.0, bits) - 1.0;
        inside = std::trunc(minValue) >= 0.0 && std::trunc(maxValue) < std::ldexp(1.0, bits);
    };
    auto floating = [&](double largest) {
        low = -largest;
        high = largest;
        inside = minValue >= low && maxValue <= high;
    };
    switch (dataType) {
        case DataType::INT8:
            signedBits(8);
            break;
        case DataType::INT16:
            signedBits(16);
            break;
        case DataType::INT32:
            signedBits(32);
            break;
        case DataType::INT64:
            signedBits(64);
            break;
        case DataType::UINT8:
            unsignedBits(8);
            break;
        case DataType::UINT16:
            unsignedBits(16);
            break;
        case DataType::UINT32:
            unsignedBits(32);
            break;
        case DataType::UINT64:
            unsignedBits(64);
            break;
        case DataType::FP8_E4M3:
            floating(448.0);
            break;
        case DataType::FP8_E5M2:
            floating(57344.0);
            break;
        case DataType::FP16:
            floating(65504.0);
            break;
        case DataType::BF16:
            floating(3.3895313892515355e38);
            break;
        case DataType::FP32:
            floating(static_cast<double>(numeric_limits<float>::max()));
            break;
        case DataType::FP64:
            floating(numeric_limits<double>::max());
            break;
        case DataType::BOOLEAN:
            return;
        default:
            THOR_UNREACHABLE();
    }
    if (!inside) {
        std::ostringstream message;
        message << "Tensor::fillRandom range [" << minValue << ", " << maxValue << "] is outside the range of "
                << TensorDescriptor::getElementTypeName(dataType) << " [" << low << ", " << high << "].";
        throw std::invalid_argument(message.str());
    }
}

void Tensor::fillRandom(double minValue, double maxValue, Stream stream) {
    if (maxValue < minValue)
        swap(maxValue, minValue);
    refuseRandomRangeOutsideType(getDataType(), minValue, maxValue);

    if (getPlacement().getMemDevice() == TensorPlacement::MemDevices::CPU) {
        std::unique_ptr<HostFunctionArgsBase> args(new FillRandomArgs(*this, minValue, maxValue));
        stream.enqueueHostFunction(fillCpuRandom, std::move(args));
    } else {
        DataType dataType = getDataType();
        if (dataType == DataType::FP16) {
            launchGpuFillRandom<half>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::BF16) {
            launchGpuFillRandom<__nv_bfloat16>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::FP8_E4M3) {
            launchGpuFillRandom<__nv_fp8_e4m3>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::FP8_E5M2) {
            launchGpuFillRandom<__nv_fp8_e5m2>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::FP32) {
            launchGpuFillRandom<float>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::FP64) {
            launchGpuFillRandom<double>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::INT8) {
            // Integer types: uniform integers in [trunc(minValue), trunc(maxValue)] (launchGpuFillRandom), as on the CPU.
            launchGpuFillRandom<int8_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::INT16) {
            launchGpuFillRandom<int16_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::INT32) {
            launchGpuFillRandom<int32_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::INT64) {
            launchGpuFillRandom<int64_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::UINT8) {
            launchGpuFillRandom<uint8_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::UINT16) {
            launchGpuFillRandom<uint16_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::UINT32) {
            launchGpuFillRandom<uint32_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::UINT64) {
            launchGpuFillRandom<uint64_t>(getMemPtr(), getTotalNumElements(), minValue, maxValue, stream);
        } else if (dataType == DataType::BOOLEAN) {
            launchGpuFillRandom<bool>(getMemPtr(), getTotalNumElements(), 0, 1, stream);
        } else {
            THOR_UNREACHABLE();
        }
    }
}

void Tensor::fillZero(Stream dataStream) { this->fill(0.0, dataStream); }

struct CpuFillParams : HostFunctionArgsBase {
    CpuFillParams(double value, Tensor tensor) : value(value), tensor(tensor) {}

    double value;
    Tensor tensor;
};

template <typename T>
static void fillValueTyped(Tensor tensor, double rawValue, uint32_t numProcs, uint64_t elementsPerThread) {
    uint64_t numElements = tensor.getTotalNumElements();
    T *mem = tensor.getMemPtr<T>();
    T value = castCpuTensorValue<T>(rawValue);
    if (numProcs > 1) {
#pragma omp parallel for schedule(static, elementsPerThread) shared(mem, value, elementsPerThread, numElements) default(none)
        for (uint64_t i = 0; i < numElements; ++i) {
            mem[i] = value;
        }
    } else {
        for (uint64_t i = 0; i < numElements; ++i) {
            mem[i] = value;
        }
    }
}

void fillValue(void *params) {
    HostFunctionArgsBase *baseParams = static_cast<HostFunctionArgsBase *>(params);
    THOR_THROW_IF_FALSE(baseParams != nullptr);
    CpuFillParams *cpuFillParams = dynamic_cast<CpuFillParams *>(baseParams);
    THOR_THROW_IF_FALSE(cpuFillParams != nullptr);

    uint64_t numElements = cpuFillParams->tensor.getTotalNumElements();
    const uint32_t numProcs = max(min((uint64_t)omp_get_num_procs(), numElements / 500000), uint64_t(1));
    const uint64_t elementsPerThread = (numElements + (numProcs - 1)) / numProcs;

    DataType dataType = cpuFillParams->tensor.getDataType();

    if (dataType == DataType::FP16)
        fillValueTyped<half>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::BF16)
        fillValueTyped<__nv_bfloat16>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::FP8_E4M3)
        fillValueTyped<__nv_fp8_e4m3>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::FP8_E5M2)
        fillValueTyped<__nv_fp8_e5m2>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::FP32)
        fillValueTyped<float>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::FP64)
        fillValueTyped<double>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::INT8)
        fillValueTyped<int8_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::INT16)
        fillValueTyped<int16_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::INT32)
        fillValueTyped<int32_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::INT64)
        fillValueTyped<int64_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT8)
        fillValueTyped<uint8_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT16)
        fillValueTyped<uint16_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT32)
        fillValueTyped<uint32_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::UINT64)
        fillValueTyped<uint64_t>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else if (dataType == DataType::BOOLEAN)
        fillValueTyped<bool>(cpuFillParams->tensor, cpuFillParams->value, numProcs, elementsPerThread);
    else {
        THOR_UNREACHABLE();
    }
}

// Note: value will be cast to the type of the tensor elements
template <typename T>
static uint64_t storageBitsAs(double value) {
    static_assert(sizeof(T) <= sizeof(uint64_t));
    const T element = castCpuTensorValue<T>(value);
    uint64_t bits = 0;
    std::memcpy(&bits, &element, sizeof(T));
    return bits;
}

uint64_t Tensor::storageBitsOf(DataType dataType, double value) {
    switch (dataType) {
        case DataType::FP16:
            return storageBitsAs<half>(value);
        case DataType::BF16:
            return storageBitsAs<__nv_bfloat16>(value);
        case DataType::FP8_E4M3:
            return storageBitsAs<__nv_fp8_e4m3>(value);
        case DataType::FP8_E5M2:
            return storageBitsAs<__nv_fp8_e5m2>(value);
        case DataType::FP32:
            return storageBitsAs<float>(value);
        case DataType::FP64:
            return storageBitsAs<double>(value);
        case DataType::UINT8:
            return storageBitsAs<uint8_t>(value);
        case DataType::UINT16:
            return storageBitsAs<uint16_t>(value);
        case DataType::UINT32:
            return storageBitsAs<uint32_t>(value);
        case DataType::UINT64:
            return storageBitsAs<uint64_t>(value);
        case DataType::INT8:
            return storageBitsAs<int8_t>(value);
        case DataType::INT16:
            return storageBitsAs<int16_t>(value);
        case DataType::INT32:
            return storageBitsAs<int32_t>(value);
        case DataType::INT64:
            return storageBitsAs<int64_t>(value);
        case DataType::BOOLEAN:
            return storageBitsAs<bool>(value);
        default:
            THOR_UNREACHABLE();
    }
}

void Tensor::fill(double value, Stream stream) {
    DataType dataType = getDataType();
    if (getPlacement().getMemDevice() == TensorPlacement::MemDevices::CPU) {
        std::unique_ptr<HostFunctionArgsBase> args(new CpuFillParams(value, *this));
        stream.enqueueHostFunction(fillValue, std::move(args));
    } else {
        if (dataType == DataType::FP16) {
            launchFillValueGpuKernel<half>(
                castCpuTensorValue<half>(value), (half *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::BF16) {
            launchFillValueGpuKernel<__nv_bfloat16>(castCpuTensorValue<__nv_bfloat16>(value),
                                                    (__nv_bfloat16 *)getMemPtr(),
                                                    getTotalNumElements(),
                                                    getPlacement().getDeviceNum(),
                                                    stream);
        } else if (dataType == DataType::FP8_E4M3) {
            launchFillValueGpuKernel<__nv_fp8_e4m3>(castCpuTensorValue<__nv_fp8_e4m3>(value),
                                                    (__nv_fp8_e4m3 *)getMemPtr(),
                                                    getTotalNumElements(),
                                                    getPlacement().getDeviceNum(),
                                                    stream);
        } else if (dataType == DataType::FP8_E5M2) {
            launchFillValueGpuKernel<__nv_fp8_e5m2>(castCpuTensorValue<__nv_fp8_e5m2>(value),
                                                    (__nv_fp8_e5m2 *)getMemPtr(),
                                                    getTotalNumElements(),
                                                    getPlacement().getDeviceNum(),
                                                    stream);
        } else if (dataType == DataType::FP32) {
            launchFillValueGpuKernel<float>(castCpuTensorValue<float>(value), (float *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::FP64) {
            launchFillValueGpuKernel<double>(castCpuTensorValue<double>(value), (double *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::UINT8) {
            launchFillValueGpuKernel<uint8_t>(castCpuTensorValue<uint8_t>(value), (uint8_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::UINT16) {
            launchFillValueGpuKernel<uint16_t>(
                castCpuTensorValue<uint16_t>(value), (uint16_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::UINT32) {
            launchFillValueGpuKernel<uint32_t>(
                castCpuTensorValue<uint32_t>(value), (uint32_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::UINT64) {
            launchFillValueGpuKernel<uint64_t>(
                castCpuTensorValue<uint64_t>(value), (uint64_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::INT8) {
            launchFillValueGpuKernel<int8_t>(castCpuTensorValue<int8_t>(value), (int8_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::INT16) {
            launchFillValueGpuKernel<int16_t>(castCpuTensorValue<int16_t>(value), (int16_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::INT32) {
            launchFillValueGpuKernel<int32_t>(castCpuTensorValue<int32_t>(value), (int32_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::INT64) {
            launchFillValueGpuKernel<int64_t>(castCpuTensorValue<int64_t>(value), (int64_t *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else if (dataType == DataType::BOOLEAN) {
            launchFillValueGpuKernel<bool>(castCpuTensorValue<bool>(value), (bool *)getMemPtr(), getTotalNumElements(), getPlacement().getDeviceNum(), stream);
        } else {
            THOR_UNREACHABLE();
        }
    }
}

template void *Tensor::getMemPtr();
template half *Tensor::getMemPtr();
template float *Tensor::getMemPtr();
template double *Tensor::getMemPtr();
template int8_t *Tensor::getMemPtr();
template int16_t *Tensor::getMemPtr();
template int32_t *Tensor::getMemPtr();
template int64_t *Tensor::getMemPtr();
template uint8_t *Tensor::getMemPtr();
template uint16_t *Tensor::getMemPtr();
template uint32_t *Tensor::getMemPtr();
template uint64_t *Tensor::getMemPtr();
template char *Tensor::getMemPtr();
template bool *Tensor::getMemPtr();
template __nv_bfloat16 *Tensor::getMemPtr();
template __nv_fp8_e4m3 *Tensor::getMemPtr();
template __nv_fp8_e5m2 *Tensor::getMemPtr();

template const void *Tensor::getMemPtr<void>() const;
template const half *Tensor::getMemPtr<half>() const;
template const float *Tensor::getMemPtr<float>() const;
template const double *Tensor::getMemPtr<double>() const;
template const int8_t *Tensor::getMemPtr<int8_t>() const;
template const int16_t *Tensor::getMemPtr<int16_t>() const;
template const int32_t *Tensor::getMemPtr<int32_t>() const;
template const int64_t *Tensor::getMemPtr<int64_t>() const;
template const uint8_t *Tensor::getMemPtr<uint8_t>() const;
template const uint16_t *Tensor::getMemPtr<uint16_t>() const;
template const uint32_t *Tensor::getMemPtr<uint32_t>() const;
template const uint64_t *Tensor::getMemPtr<uint64_t>() const;
template const char *Tensor::getMemPtr<char>() const;
template const bool *Tensor::getMemPtr<bool>() const;
template const __nv_bfloat16 *Tensor::getMemPtr<__nv_bfloat16>() const;
template const __nv_fp8_e4m3 *Tensor::getMemPtr<__nv_fp8_e4m3>() const;
template const __nv_fp8_e5m2 *Tensor::getMemPtr<__nv_fp8_e5m2>() const;

template half Tensor::getElement(vector<unsigned long> dimensionIndex);
template float Tensor::getElement(vector<unsigned long> dimensionIndex);
template double Tensor::getElement(vector<unsigned long> dimensionIndex);
template int8_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template int16_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template int32_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template int64_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template uint8_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template uint16_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template uint32_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template uint64_t Tensor::getElement(vector<unsigned long> dimensionIndex);
template char Tensor::getElement(vector<unsigned long> dimensionIndex);
template __nv_bfloat16 Tensor::getElement(vector<unsigned long> dimensionIndex);
template __nv_fp8_e4m3 Tensor::getElement(vector<unsigned long> dimensionIndex);
template __nv_fp8_e5m2 Tensor::getElement(vector<unsigned long> dimensionIndex);

template void Tensor::setElement(vector<unsigned long> dimensionIndex, const half &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const float &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const double &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const int8_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const int16_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const int32_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const int64_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const uint8_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const uint16_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const uint32_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const uint64_t &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const char &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const __nv_bfloat16 &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const __nv_fp8_e4m3 &value);
template void Tensor::setElement(vector<unsigned long> dimensionIndex, const __nv_fp8_e5m2 &value);

template void *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template half *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template float *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template double *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template int8_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template int16_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template int32_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template int64_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template uint8_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template uint16_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template uint32_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template uint64_t *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template char *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template __nv_bfloat16 *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template __nv_fp8_e4m3 *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
template __nv_fp8_e5m2 *Tensor::getElementPointer(vector<unsigned long> dimensionIndex);
