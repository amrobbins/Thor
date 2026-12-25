#include "Utilities/Common/Stream.h"
#include "Utilities/Common/ScopedGpu.h"

#include "DeepLearning/Implementation/Tensor/Tensor.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/HostFunctionCleanupQueue.h"
#include "Utilities/Common/SharedOwnership.h"
#include "Utilities/Common/SynchronizationDiagnostics.h"
#include "Utilities/Expression/CudaHelpers.h"

#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

using namespace std;

namespace {

atomic<uint64_t> nextStreamId{1};
atomic<int> numCudnnHandles{0};
atomic<int> numCublasHandles{0};
atomic<int> numCublasLtHandles{0};

// cuBLASLt before 13.10.0 has BF16 kernels on sm120 and sm121 that read kilobytes past the end of an input addressed
// with a leading dimension wider than its matrix (column blocks of one matrix: a grouped convolution's GEMMs, attention
// heads) when it has 64 rows or fewer, and fault where nothing is mapped behind it. Measured on 13.6.0, gone in 13.10.0
// (Convolution1d redo logs 59 to 71); Thor ships 13.10.0, and a build on a host CUDA stack must not load an older one.
constexpr size_t kMinCublasLtVersionOnSm12x = 131000;

void requireCublasLtForGpu(int gpuNum) {
    int major = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpuNum));
    const size_t version = cublasLtGetVersion();
    if (major == 12 && version < kMinCublasLtVersionOnSm12x) {
        throw std::runtime_error("Thor needs cuBLASLt 13.10.0 or newer on sm_12x GPUs (GPU " + to_string(gpuNum) +
                                 "), and the cuBLASLt loaded is " + to_string(version) +
                                 ": older ones read past the end of the batched operands Thor gives them.");
    }
}

void reportCudaCleanupFailure(const char *operation, cudaError_t status) noexcept {
    if (status == cudaSuccess)
        return;
    ThorImplementation::SharedOwnership::reportCleanupFailure("Stream", operation, cudaGetErrorString(status));
}

void reportCudnnCleanupFailure(const char *operation, cudnnStatus_t status) noexcept {
    if (status == CUDNN_STATUS_SUCCESS)
        return;
    ThorImplementation::SharedOwnership::reportCleanupFailure("Stream", operation, cudnnGetErrorString(status));
}

void reportCublasCleanupFailure(const char *operation, cublasStatus_t status) noexcept {
    if (status == CUBLAS_STATUS_SUCCESS)
        return;

    char detail[64];
    std::snprintf(detail, sizeof(detail), "cuBLAS status %d", static_cast<int>(status));
    ThorImplementation::SharedOwnership::reportCleanupFailure("Stream", operation, detail);
}

}  // namespace

struct Stream::HostFunctionFailureState {
    mutex mtx;
    exception_ptr firstFailure;

    void captureCurrentException() noexcept {
        try {
            lock_guard<mutex> lock(mtx);
            if (firstFailure == nullptr)
                firstFailure = current_exception();
        } catch (...) {
            // Nothing may escape a CUDA host callback. Failure to record the
            // original exception leaves no safe recovery path.
            terminate();
        }
    }

    exception_ptr takeFailure() {
        lock_guard<mutex> lock(mtx);
        exception_ptr failure = firstFailure;
        firstFailure = nullptr;
        return failure;
    }
};

// One device buffer shared by every scratch lease on a stream. Readers of the
// pointer and capacity do not take the mutex: they run on the host thread that
// owns the stream's enqueue order, and the buffer only moves inside
// leaseScratch() under the mutex.
struct Stream::StreamScratch {
    mutex mtx;
    atomic<void *> buffer{nullptr};
    atomic<uint64_t> capacityBytes{0};
    atomic<uint32_t> leaseCount{0};
    atomic<uint64_t> allocations{0};
    multiset<uint64_t> leasedBytes;                  // guarded by mtx
    optional<ThorImplementation::Tensor> tensor;     // guarded by mtx; owns buffer
};

struct Stream::State {
    struct PersistingL2AccessPolicyState {
        const void *base = nullptr;
        uint64_t bytes = 0;
        float hitRatio = 0.0f;
        uint64_t sourceIdentity = 0;
        uint64_t policyGeneration = 0;

        bool operator==(const PersistingL2AccessPolicyState &rhs) const = default;
    };

    State(int gpuNum, uint64_t id) : gpuNum(gpuNum), id(id) {}

    ~State() noexcept {
        if (processLifetime ||
            (cudaStream == nullptr && cudnnHandles.empty() && !cublasHandle.has_value() && !cublasLtHandle.has_value()))
            return;

        ThorImplementation::SharedOwnership::cleanupNoThrow("Stream", "release CUDA stream state", [&]() {
            int previousGpuNum = -1;
            const cudaError_t getDeviceStatus = cudaGetDevice(&previousGpuNum);
            if (getDeviceStatus != cudaSuccess) {
                reportCudaCleanupFailure("cudaGetDevice before stream cleanup", getDeviceStatus);
                return;
            }

            const bool switchGpu = previousGpuNum != gpuNum;
            if (switchGpu) {
                const cudaError_t setDeviceStatus = ScopedGpu::setCurrentDevice(gpuNum);
                if (setDeviceStatus != cudaSuccess) {
                    reportCudaCleanupFailure("cudaSetDevice before stream cleanup", setDeviceStatus);
                    return;
                }
            }

            // Leases own this State, so the scratch buffer is normally gone already.
            scratch.buffer.store(nullptr);
            scratch.capacityBytes.store(0);
            scratch.tensor.reset();

            for (auto& [threadId, cudnnHandle] : cudnnHandles) {
                (void)threadId;
                numCudnnHandles.fetch_sub(1, memory_order_relaxed);
                reportCudnnCleanupFailure("cudnnDestroy", cudnnDestroy(cudnnHandle));
            }
            cudnnHandles.clear();

            if (cublasHandle.has_value()) {
                numCublasHandles.fetch_sub(1, memory_order_relaxed);
                reportCublasCleanupFailure("cublasDestroy", cublasDestroy(cublasHandle.value()));
                cublasHandle.reset();
            }

            if (cublasLtHandle.has_value()) {
                numCublasLtHandles.fetch_sub(1, memory_order_relaxed);
                reportCublasCleanupFailure("cublasLtDestroy", cublasLtDestroy(cublasLtHandle.value()));
                cublasLtHandle.reset();
            }

            if (cudaStream != nullptr) {
                reportCudaCleanupFailure("cudaStreamDestroy", cudaStreamDestroy(cudaStream));
                cudaStream = nullptr;
            }

            if (switchGpu)
                reportCudaCleanupFailure("cudaSetDevice after stream cleanup", ScopedGpu::setCurrentDevice(previousGpuNum));
        });
    }

    int gpuNum;
    cudaStream_t cudaStream = nullptr;
    unordered_map<thread::id, cudnnHandle_t> cudnnHandles;
    optional<cublasHandle_t> cublasHandle;
    optional<cublasLtHandle_t> cublasLtHandle;

    mutex libraryHandleMutex;
    HostFunctionFailureState hostFunctionFailureState;

    // Access-policy-window configuration is host-side stream state. Stream
    // handles are copyable and share State, so cache it here rather than in a
    // particular caller such as NetworkInput. The mutex keeps concurrent
    // handles from racing the CUDA attribute update and the cached key.
    mutex persistingL2AccessPolicyMutex;
    optional<PersistingL2AccessPolicyState> persistingL2AccessPolicy;

    StreamScratch scratch;

    uint64_t id;
    bool processLifetime = false;
};

Stream::Stream(int gpuNum) { construct(gpuNum); }

Stream::Stream(ThorImplementation::TensorPlacement placement) {
    const int gpuNum = placement.getMemDevice() == ThorImplementation::TensorPlacement::MemDevices::GPU ? placement.getDeviceNum() : 0;
    construct(gpuNum);
}

Stream::operator cudaStream_t() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return state->cudaStream;
}

Event Stream::putEvent(bool enableTiming, bool expectingHostToWaitOnThisOne) const {
    THOR_THROW_IF_FALSE(!uninitialized());

    ScopedGpu scopedGpu(state->gpuNum);

    Event event(state->gpuNum, enableTiming, expectingHostToWaitOnThisOne);
    event.record(*this);

    return event;
}

void Stream::putEvent(Event &event, bool enableTiming, bool expectingHostToWaitOnThisOne) const {
    THOR_THROW_IF_FALSE(!uninitialized());

    ScopedGpu scopedGpu(state->gpuNum);

    if (!event.isInitialized()) {
        event = Event(state->gpuNum, enableTiming, expectingHostToWaitOnThisOne);
    } else {
        THOR_THROW_IF_FALSE(event.getGpuNum() == state->gpuNum);
        THOR_THROW_IF_FALSE(event.usesTiming() == enableTiming);
        THOR_THROW_IF_FALSE(event.usesBlockingSync() == expectingHostToWaitOnThisOne);
    }
    event.record(*this);
}

bool gradientStreamsAllowed() {
    const char* setting = std::getenv("THOR_GRADIENT_STREAMS");
    return setting == nullptr || std::string(setting) != "0";
}

Stream GradientUpdateStreamPool::getNext() {
    unique_lock<mutex> lck(mtx);

    uint32_t numGpus = MachineEvaluator::instance().getNumGpus();
    if (deviceNum >= numGpus) {
        printf("Error: trying to get a gradient-update stream for gpu %d but there are only %d gpus\n", deviceNum, numGpus);
        fflush(stdout);
        THOR_THROW_IF_FALSE(deviceNum < numGpus);
    }

    if (streams.size() < MAX_STREAMS) {
        streams.emplace_back(deviceNum);
        return streams.back();
    }

    Stream stream = streams[nextStreamIndex];
    nextStreamIndex = (nextStreamIndex + 1) % MAX_STREAMS;
    return stream;
}

uint32_t GradientUpdateStreamPool::getNumAllocatedStreams() const {
    unique_lock<mutex> lck(mtx);
    return static_cast<uint32_t>(streams.size());
}

// Note: These are global because destroying a stream when static members are destroyed seems to be a problem.
// Also Note: I would rather be able to use unlimited streams to avoid potential false dependencies in very large very branched networks
//            But I need to support whatever hardware limitation that may exist, so I have the ability to set lower limits on the number
//            of streams that are in place. I don't do this for forward/backward (i.e. data) streams because false dependencies along
//            the execution graph could result in deadlock.
vector<deque<Stream>> uploadStreams;
mutex uploadStreamMutex;
uint32_t maxNumUploadStreams = 4;

vector<deque<Stream>> downloadStreams;
mutex downloadStreamMutex;
uint32_t maxNumDownloadStreams = 4;

Stream Stream::getNextUploadStream(uint32_t deviceNum) {
    unique_lock<mutex> lck(uploadStreamMutex);

    uint32_t numGpus = MachineEvaluator::instance().getNumGpus();
    if (deviceNum >= numGpus) {
        printf("Error: trying to get a stream for gpu %d but there are only %d gpus\n", deviceNum, numGpus);
        fflush(stdout);
        THOR_THROW_IF_FALSE(deviceNum < numGpus);
    }

    THOR_THROW_IF_FALSE(maxNumUploadStreams > 0);

    while (uploadStreams.size() < numGpus)
        uploadStreams.emplace_back();

    // I never delete streams since they may be in use. Only ever add new ones.
    if (uploadStreams[deviceNum].size() < maxNumUploadStreams) {
        uploadStreams[deviceNum].emplace_front(deviceNum);
        uploadStreams[deviceNum].front().informIsStatic();
    }

    Stream stream = uploadStreams[deviceNum].front();
    uploadStreams[deviceNum].pop_front();
    uploadStreams[deviceNum].push_back(stream);
    return stream;
}

void Stream::setMaxNumUploadStreams(uint32_t numUploadStreams) {
    unique_lock<mutex> lck(uploadStreamMutex);

    maxNumUploadStreams = numUploadStreams;
}

Stream Stream::getNextDownloadStream(uint32_t deviceNum) {
    unique_lock<mutex> lck(downloadStreamMutex);

    uint32_t numGpus = MachineEvaluator::instance().getNumGpus();
    if (deviceNum >= numGpus) {
        printf("Error: trying to get a stream for gpu %d but there are only %d gpus\n", deviceNum, numGpus);
        fflush(stdout);
        THOR_THROW_IF_FALSE(deviceNum < numGpus);
    }

    THOR_THROW_IF_FALSE(maxNumDownloadStreams > 0);

    while (downloadStreams.size() < numGpus)
        downloadStreams.emplace_back();

    // I never delete streams since they may be in use. Only ever add new ones.
    if (downloadStreams[deviceNum].size() < maxNumDownloadStreams) {
        downloadStreams[deviceNum].emplace_front(deviceNum);
        downloadStreams[deviceNum].front().informIsStatic();
    }

    Stream stream = downloadStreams[deviceNum].front();
    downloadStreams[deviceNum].pop_front();
    downloadStreams[deviceNum].push_back(stream);
    return stream;
}

void Stream::setMaxNumDownloadStreams(uint32_t numDownloadStreams) {
    unique_lock<mutex> lck(downloadStreamMutex);

    maxNumDownloadStreams = numDownloadStreams;
}

void Stream::waitEvent(Event event) const {
    THOR_THROW_IF_FALSE(!uninitialized());

    ScopedGpu scopedGpu(state->gpuNum);

    CUDA_CHECK(cudaStreamWaitEvent(state->cudaStream, event.getEvent(), 0));
#ifdef THOR_DEBUG
    ThorImplementation::detail::recordCudaStreamWaitEventForTests();
#endif
}

void Stream::waitFor(const Stream &producer, Event &reusableEvent) const {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(producer.isInitialized());

    if (*this == producer)
        return;

    producer.putEvent(reusableEvent,
                      /*enableTiming=*/false,
                      /*expectingHostToWaitOnThisOne=*/false);
    waitEvent(reusableEvent);
}

void Stream::synchronize() const {
    THOR_THROW_IF_FALSE(!uninitialized());

    // cudaStreamSynchronize follows the process-wide CUDA scheduling policy
    // and may busy-spin. A blocking event preserves stream completion
    // semantics while putting this genuine host wait to sleep.
    Event completionEvent = putEvent(
        /*enableTiming=*/false,
        /*expectingHostToWaitOnThisOne=*/true);
    completionEvent.synchronize();
    rethrowHostFunctionFailure();
}

void Stream::deviceSynchronize(int gpuNum) {
    ScopedGpu scopedGpu(gpuNum);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CUDART_CB Stream::hostFunctionTrampoline(void *rawArgs) noexcept {
    auto *args = static_cast<HostFunctionArgsBase *>(rawArgs);
    if (args == nullptr || args->function == nullptr || args->failureState == nullptr)
        terminate();

    auto *failureState = static_cast<HostFunctionFailureState *>(args->failureState);
    try {
        args->function(args);
    } catch (...) {
        failureState->captureCurrentException();
    }

    // Hold the lifetime-rendezvous mutex through function exit. The cleanup
    // worker first waits for callbackCompleted, then acquires this mutex before
    // destroying args. Publishing completion while this guard is held ensures
    // the worker cannot destroy args while notify_one() or any other trampoline
    // access to args is still in progress.
    lock_guard<mutex> callbackCompletionLock(args->callbackCompletionMutex);
    args->markCallbackCompleted();
}

void Stream::rethrowHostFunctionFailure() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    exception_ptr failure = state->hostFunctionFailureState.takeFailure();
    if (failure != nullptr)
        rethrow_exception(failure);
}

void Stream::enqueueHostFunction(cudaHostFn_t function, std::unique_ptr<HostFunctionArgsBase> &&args) {
    THOR_THROW_IF_FALSE(function != nullptr);
    THOR_THROW_IF_FALSE(args != nullptr);
    THOR_THROW_IF_FALSE(!uninitialized());

    args->function = function;
    args->failureState = &state->hostFunctionFailureState;
    CUDA_CHECK(cudaLaunchHostFunc(*this, &Stream::hostFunctionTrampoline, args.get()));
    HostFunctionCleanupQueue::instance().push(*this, std::move(args));
    THOR_THROW_IF_FALSE(args == nullptr);
}

cudnnHandle_t Stream::getCudnnHandle() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    const thread::id requestingThread = this_thread::get_id();
    lock_guard<mutex> lock(state->libraryHandleMutex);

    auto existingHandle = state->cudnnHandles.find(requestingThread);
    if (existingHandle != state->cudnnHandles.end()) {
        return existingHandle->second;
    }

    ScopedGpu scopedGpu(state->gpuNum);
    cudnnHandle_t handle = nullptr;
    const cudnnStatus_t createStatus = cudnnCreate(&handle);
    if (createStatus != CUDNN_STATUS_SUCCESS) {
        printf("cudnnStatus %d : %s   gpu:%d   numCudnnHandles %d\n",
               createStatus,
               cudnnGetErrorString(createStatus),
               state->gpuNum,
               numCudnnHandles.load(memory_order_relaxed));
        fflush(stdout);
    }
    THOR_THROW_IF_FALSE(createStatus == CUDNN_STATUS_SUCCESS);

    const cudnnStatus_t setStreamStatus = cudnnSetStream(handle, state->cudaStream);
    if (setStreamStatus != CUDNN_STATUS_SUCCESS) {
        reportCudnnCleanupFailure("cudnnDestroy after cudnnSetStream failure", cudnnDestroy(handle));
        THOR_THROW_IF_FALSE(setStreamStatus == CUDNN_STATUS_SUCCESS);
    }

    try {
        const auto [insertedHandle, inserted] = state->cudnnHandles.emplace(requestingThread, handle);
        THOR_THROW_IF_FALSE(inserted);
        numCudnnHandles.fetch_add(1, memory_order_relaxed);
        return insertedHandle->second;
    } catch (...) {
        reportCudnnCleanupFailure("cudnnDestroy after handle-cache insertion failure", cudnnDestroy(handle));
        throw;
    }
}

cudaStream_t Stream::getStream() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return state->cudaStream;
}

ThorImplementation::PersistingL2OperationResult Stream::trySetPersistingL2AccessPolicyWindow(
    const void *base,
    uint64_t bytes,
    float hitRatio,
    uint64_t sourceIdentity,
    uint64_t policyGeneration) const {
    if (uninitialized()) {
        return ThorImplementation::PersistingL2OperationResult{
            .status = ThorImplementation::PersistingL2OperationStatus::INVALID_ARGUMENT,
            .cuda_status = cudaErrorInvalidResourceHandle,
            .detail = "Stream is uninitialized",
        };
    }

    const State::PersistingL2AccessPolicyState requested{
        .base = base,
        .bytes = bytes,
        .hitRatio = hitRatio,
        .sourceIdentity = sourceIdentity,
        .policyGeneration = policyGeneration,
    };

    lock_guard<mutex> lock(state->persistingL2AccessPolicyMutex);
    if (state->persistingL2AccessPolicy.has_value() &&
        state->persistingL2AccessPolicy.value() == requested) {
        return ThorImplementation::PersistingL2OperationResult{};
    }

    ThorImplementation::PersistingL2OperationResult result =
        ThorImplementation::trySetPersistingL2AccessPolicyWindow(
            state->gpuNum, state->cudaStream, base, bytes, hitRatio);
    if (result.succeeded())
        state->persistingL2AccessPolicy = requested;
    return result;
}

ThorImplementation::PersistingL2OperationResult Stream::tryClearPersistingL2AccessPolicyWindow() const {
    if (uninitialized()) {
        return ThorImplementation::PersistingL2OperationResult{
            .status = ThorImplementation::PersistingL2OperationStatus::INVALID_ARGUMENT,
            .cuda_status = cudaErrorInvalidResourceHandle,
            .detail = "Stream is uninitialized",
        };
    }

    lock_guard<mutex> lock(state->persistingL2AccessPolicyMutex);
    if (!state->persistingL2AccessPolicy.has_value())
        return ThorImplementation::PersistingL2OperationResult{};

    ThorImplementation::PersistingL2OperationResult result =
        ThorImplementation::tryClearPersistingL2AccessPolicyWindow(
            state->gpuNum, state->cudaStream);
    if (result.succeeded())
        state->persistingL2AccessPolicy.reset();
    return result;
}

cublasHandle_t Stream::getCublasHandle() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    lock_guard<mutex> lock(state->libraryHandleMutex);

    if (!state->cublasHandle.has_value()) {
        ScopedGpu scopedGpu(state->gpuNum);
        cublasHandle_t handle = nullptr;
        const cublasStatus_t createStatus = cublasCreate(&handle);
        if (createStatus != CUBLAS_STATUS_SUCCESS) {
            printf("cublasStatus %d    gpu:%d   numcublasHandles %d\n",
                   createStatus,
                   state->gpuNum,
                   numCublasHandles.load(memory_order_relaxed));
            fflush(stdout);
        }
        THOR_THROW_IF_FALSE(createStatus == CUBLAS_STATUS_SUCCESS);

        const cublasStatus_t setStreamStatus = cublasSetStream(handle, state->cudaStream);
        if (setStreamStatus != CUBLAS_STATUS_SUCCESS) {
            reportCublasCleanupFailure("cublasDestroy after cublasSetStream failure", cublasDestroy(handle));
            THOR_THROW_IF_FALSE(setStreamStatus == CUBLAS_STATUS_SUCCESS);
        }

        state->cublasHandle = handle;
        numCublasHandles.fetch_add(1, memory_order_relaxed);
    }

    return state->cublasHandle.value();
}

cublasLtHandle_t Stream::getCublasLtHandle() const { return getCublasLtHandleUnchecked(); }

cublasLtHandle_t Stream::getCublasLtHandleUnchecked() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    THOR_THROW_IF_FALSE(state->cublasLtHandle.has_value());
    return state->cublasLtHandle.value();
}

int Stream::getGpuNum() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return state->gpuNum;
}

void Stream::informIsStatic() {
    THOR_THROW_IF_FALSE(!uninitialized());
    state->processLifetime = true;
}

uint64_t Stream::getId() const { return state != nullptr ? state->id : 0; }

Stream::LibraryHandleCounts Stream::libraryHandleCounts() {
    LibraryHandleCounts counts;
    counts.streamsCreated = nextStreamId.load(memory_order_relaxed) - 1;
    counts.cudnnHandles = numCudnnHandles.load(memory_order_relaxed);
    counts.cublasHandles = numCublasHandles.load(memory_order_relaxed);
    counts.cublasLtHandles = numCublasLtHandles.load(memory_order_relaxed);
    return counts;
}

namespace {

// Growth is rare (stamp time only), so round up: a later stage that needs slightly more than the current buffer then
// usually fits as is. 64 KiB below 16 MiB, so a stream whose largest lease is a few KiB does not hold a whole MiB;
// 1 MiB above.
uint64_t roundStreamScratchCapacity(uint64_t bytes) {
    const uint64_t granule = bytes < (16ULL << 20) ? (64ULL << 10) : (1ULL << 20);
    if (bytes > UINT64_MAX - (granule - 1)) {
        throw std::runtime_error("Stream scratch request of " + to_string(bytes) + " bytes overflows its rounding.");
    }
    return (bytes + granule - 1) / granule * granule;
}

}  // namespace

Stream::ScratchLease Stream::leaseScratch(uint64_t bytes, std::string_view category, std::string_view detail) const {
    THOR_THROW_IF_FALSE(!uninitialized());
    if (bytes == 0) {
        return ScratchLease();
    }

    StreamScratch &scratch = state->scratch;
    lock_guard<mutex> lock(scratch.mtx);
    const uint64_t oldCapacity = scratch.capacityBytes.load();
    if (bytes > oldCapacity) {
        const uint64_t newCapacity = roundStreamScratchCapacity(bytes);
        {
            ostringstream allocationDetail;
            allocationDetail << "stream=" << state->id << " grow " << oldCapacity << " -> " << newCapacity
                             << " bytes for " << (category.empty() ? string_view("lease") : category);
            if (!detail.empty()) {
                allocationDetail << " (" << detail << ")";
            }
            // Report the net growth, so a placement's aggregate counts the buffer once.
            ThorImplementation::reportGpuWorkspaceAllocationRequest(
                "stream_scratch", state->gpuNum, newCapacity - oldCapacity, allocationDetail.str());
        }

        // Work already enqueued may still be using the old buffer.
        synchronize();
        scratch.buffer.store(nullptr);
        scratch.capacityBytes.store(0);
        scratch.tensor.reset();

        const ThorImplementation::TensorPlacement placement(ThorImplementation::TensorPlacement::MemDevices::GPU, state->gpuNum);
        auto allocate = [&](uint64_t capacity) {
            scratch.tensor.emplace(placement, ThorImplementation::TensorDescriptor(ThorImplementation::DataType::UINT8, {capacity}), 256);
            scratch.buffer.store(scratch.tensor->getMemPtr<void>());
            scratch.capacityBytes.store(capacity);
            scratch.allocations.fetch_add(1);
        };
        try {
            ThorImplementation::ScopedGpuAllocationContext allocationContext(
                "stream_scratch: stream=" + to_string(state->id) + " for " +
                string(category.empty() ? string_view("lease") : category) + (detail.empty() ? "" : " (" + string(detail) + ")"));
            allocate(newCapacity);
        } catch (const std::exception &error) {
            // Put back what the existing leases had, so a failed growth leaves them usable.
            bool restored = oldCapacity == 0;
            if (oldCapacity != 0) {
                try {
                    allocate(oldCapacity);
                    restored = true;
                } catch (...) {
                }
            }
            throw std::runtime_error(string(error.what()) +
                                     (restored ? "; stream scratch kept its previous size"
                                               : "; the previous stream scratch could not be restored, so existing leases "
                                                 "on this stream are unusable"));
        }
    }

    scratch.leasedBytes.insert(bytes);
    scratch.leaseCount.store(static_cast<uint32_t>(scratch.leasedBytes.size()));
    return ScratchLease(state, bytes);
}

void *Stream::scratchPointer() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return state->scratch.buffer.load();
}

uint64_t Stream::scratchCapacityBytes() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return state->scratch.capacityBytes.load();
}

uint64_t Stream::scratchRequiredBytes() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    lock_guard<mutex> lock(state->scratch.mtx);
    return state->scratch.leasedBytes.empty() ? 0 : *state->scratch.leasedBytes.rbegin();
}

uint32_t Stream::scratchLeaseCount() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return state->scratch.leaseCount.load();
}

uint64_t Stream::scratchAllocationCount() const {
    THOR_THROW_IF_FALSE(!uninitialized());
    return state->scratch.allocations.load();
}

Stream::ScratchLease::ScratchLease(ScratchLease &&other) noexcept
    : state(std::move(other.state)), leasedBytes(std::exchange(other.leasedBytes, 0)) {}

Stream::ScratchLease &Stream::ScratchLease::operator=(ScratchLease &&other) noexcept {
    if (this != &other) {
        release();
        state = std::move(other.state);
        leasedBytes = std::exchange(other.leasedBytes, 0);
    }
    return *this;
}

Stream::ScratchLease::~ScratchLease() { release(); }

uint64_t Stream::ScratchLease::streamId() const { return state != nullptr ? state->id : 0; }

ThorImplementation::Tensor Stream::ScratchLease::tensor() const {
    if (state == nullptr) {
        throw std::runtime_error("Stream scratch tensor requested from an inactive lease.");
    }
    lock_guard<mutex> lock(state->scratch.mtx);
    if (!state->scratch.tensor.has_value() || state->scratch.capacityBytes.load() < leasedBytes) {
        throw std::runtime_error("Stream scratch lease of " + to_string(leasedBytes) + " bytes on stream " +
                                 to_string(state->id) + " has no buffer; an earlier growth failed.");
    }
    return state->scratch.tensor.value();
}

Stream Stream::ScratchLease::stream() const {
    if (state == nullptr) {
        throw std::runtime_error("Stream requested from an inactive scratch lease.");
    }
    return Stream(state);
}

void *Stream::ScratchLease::pointer() const {
    if (state == nullptr) {
        return nullptr;
    }
    void *buffer = state->scratch.buffer.load();
    if (buffer == nullptr || state->scratch.capacityBytes.load() < leasedBytes) {
        throw std::runtime_error("Stream scratch lease of " + to_string(leasedBytes) + " bytes on stream " +
                                 to_string(state->id) + " has no buffer; an earlier growth failed.");
    }
    return buffer;
}

void Stream::ScratchLease::release() noexcept {
    if (state == nullptr) {
        return;
    }
    std::shared_ptr<State> releasedState = std::move(state);
    const uint64_t bytes = std::exchange(leasedBytes, 0);

    ThorImplementation::SharedOwnership::cleanupNoThrow("Stream", "release stream scratch lease", [&]() {
        StreamScratch &scratch = releasedState->scratch;
        lock_guard<mutex> lock(scratch.mtx);
        auto it = scratch.leasedBytes.find(bytes);
        if (it != scratch.leasedBytes.end()) {
            scratch.leasedBytes.erase(it);
        }
        scratch.leaseCount.store(static_cast<uint32_t>(scratch.leasedBytes.size()));
        if (!scratch.leasedBytes.empty()) {
            return;
        }

        // Last lease: free the buffer once the stream is done with it. A
        // process-lifetime stream may outlive the CUDA runtime, so it keeps it.
        if (releasedState->processLifetime) {
            return;
        }
        void *buffer = scratch.buffer.exchange(nullptr);
        scratch.capacityBytes.store(0);
        if (buffer == nullptr) {
            return;
        }
        {
            ScopedGpu scopedGpu(releasedState->gpuNum);
            reportCudaCleanupFailure("cudaStreamSynchronize before freeing stream scratch",
                                     cudaStreamSynchronize(releasedState->cudaStream));
        }
        const uint64_t releasedCapacity = scratch.tensor.has_value() ? scratch.tensor->getArraySizeInBytes() : 0;
        scratch.tensor.reset();
        ThorImplementation::reportGpuWorkspaceRelease("stream_scratch", releasedState->gpuNum, releasedCapacity);
    });
}

void Stream::construct(int gpuNum) {
    auto newState = make_shared<State>(gpuNum, nextStreamId.fetch_add(1, memory_order_relaxed));

    ScopedGpu scopedGpu(gpuNum);

    requireCublasLtForGpu(gpuNum);
    CUDA_CHECK(cudaStreamCreateWithFlags(&newState->cudaStream, cudaStreamNonBlocking));

    cublasLtHandle_t ltHandle = nullptr;
    const cublasStatus_t cublasStatus = cublasLtCreate(&ltHandle);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        printf("cublasLtStatus %d    gpu:%d   numCublasLtHandles %d\n",
               cublasStatus,
               gpuNum,
               numCublasLtHandles.load(memory_order_relaxed));
        fflush(stdout);
    }
    THOR_THROW_IF_FALSE(cublasStatus == CUBLAS_STATUS_SUCCESS);
    newState->cublasLtHandle = ltHandle;
    numCublasLtHandles.fetch_add(1, memory_order_relaxed);

    state = std::move(newState);
}
