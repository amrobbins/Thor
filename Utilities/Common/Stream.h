#pragma once

#include "DeepLearning/Implementation/ThorError.h"
#include "DeepLearning/Implementation/Tensor/TensorPlacement.h"
#include "Event.h"
#include "ScopedGpu.h"
#include "Utilities/Common/HostFunctionArgs.h"
#include "Utilities/Common/PersistingL2Cache.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"

#include <cudnn.h>
#include <cublasLt.h>
#include "cublas_v2.h"
#include "cuda.h"
#include "cuda_runtime.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace ThorImplementation {
class Tensor;
}

/**
 * A shared-ownership container for cudaStream_t and the library handles bound
 * to that stream.
 *
 * Distinct Stream handle objects may be copied, assigned, reset, and destroyed
 * concurrently while referring to the same CUDA stream. Concurrent mutation
 * of the same Stream handle object requires external synchronization, matching
 * the std::shared_ptr ownership contract documented in SharedOwnership.h.
 *
 * Also carries the gpuNum that the stream exists on.
 */
class Stream {
   private:
    struct State;

   public:
    /**
     * A claim on this stream's scratch buffer.
     *
     * Each stream owns at most one device scratch buffer. Every lease sees the same
     * buffer, sized for the largest active lease. Leased work must be enqueued on
     * the leasing stream: stream order is what keeps two lessees from using the
     * buffer at the same time, so no lessee may expect its contents to survive
     * into a later launch.
     *
     * The buffer moves only inside leaseScratch(), which first synchronizes the
     * stream, so lessees read pointer() when they enqueue work rather than caching
     * it. A CUDA graph node would keep the pointer it was captured with, so
     * leased memory must not be captured; StageScratch::privatize() exists for
     * that. Leasing while another host thread enqueues on the same stream is not
     * supported. The buffer is freed when the last lease is released.
     */
    class ScratchLease {
       public:
        ScratchLease() = default;
        ScratchLease(ScratchLease &&other) noexcept;
        ScratchLease &operator=(ScratchLease &&other) noexcept;
        ScratchLease(const ScratchLease &) = delete;
        ScratchLease &operator=(const ScratchLease &) = delete;
        ~ScratchLease();

        [[nodiscard]] bool active() const { return state != nullptr; }
        [[nodiscard]] uint64_t bytes() const { return leasedBytes; }
        [[nodiscard]] bool belongsTo(const Stream &stream) const { return state != nullptr && state == stream.state; }
        [[nodiscard]] uint64_t streamId() const;

        // The current buffer, at least bytes() long. Valid for work enqueued on the
        // leasing stream until the next leaseScratch() on that stream.
        [[nodiscard]] void *pointer() const;
        // The same buffer as a UINT8 tensor of the whole capacity, for APIs that take a workspace tensor.
        [[nodiscard]] ThorImplementation::Tensor tensor() const;
        // The leasing stream.
        [[nodiscard]] Stream stream() const;

        void release() noexcept;

       private:
        friend class Stream;
        ScratchLease(std::shared_ptr<State> state, uint64_t bytes) : state(std::move(state)), leasedBytes(bytes) {}

        std::shared_ptr<State> state;
        uint64_t leasedBytes = 0;
    };

    Stream() = default;

    explicit Stream(int gpuNum);

    Stream(const Stream &other) = default;
    Stream(Stream &&other) noexcept = default;

    explicit Stream(ThorImplementation::TensorPlacement placement);

    Stream &operator=(const Stream &other) = default;
    Stream &operator=(Stream &&other) noexcept = default;

    operator cudaStream_t() const;

    virtual ~Stream() = default;

    // Value-returning putEvent() creates a distinct CUDA event and transfers
    // ownership of that completion token to the caller. Recurring dependency
    // edges should instead own an Event and use the in-place overload below.
    Event putEvent(bool enableTiming = false, bool expectingHostToWaitOnThisOne = false) const;

    // Lazily creates event once, then re-records the same cudaEvent_t. Creation
    // flags are immutable: GPU, timing, and blocking-sync intent must match on
    // every reuse.
    void putEvent(Event &event, bool enableTiming = false, bool expectingHostToWaitOnThisOne = false) const;

    void waitEvent(Event event) const;

    // Record a reusable synchronization-only event on producer and enqueue this
    // stream's wait for that recorded generation. If producer aliases this same
    // physical stream, stream ordering already provides the dependency and this
    // is a no-op; reusableEvent may therefore remain uninitialized. The caller
    // owns the Event and therefore owns the logical dependency edge; Thor
    // intentionally does not cache events implicitly by stream pair.
    void waitFor(const Stream &producer, Event &reusableEvent) const;

    void synchronize() const;

    static void deviceSynchronize(int gpuNum);

    // Enqueue host work without allowing exceptions to escape through CUDA's C callback boundary.
    // Any exception thrown by the callback is captured and rethrown by synchronize().
    void enqueueHostFunction(cudaHostFn_t function, std::unique_ptr<HostFunctionArgsBase> &&args);

    // cuDNN handles are scoped by requesting host thread within the shared
    // stream state. This keeps each handle permanently bound to this CUDA
    // stream without allowing simultaneous host-thread use of one handle.
    cudnnHandle_t getCudnnHandle() const;

    cudaStream_t getStream() const;

    // Non-throwing CUDA persisting-L2 access-policy helpers. These only
    // configure this stream; they do not decide which allocations should be
    // cached or reserve device-wide L2 capacity.
    // sourceIdentity and policyGeneration are opaque cache-key components for
    // callers that own a higher-level policy. Repeating an identical request
    // on the same shared stream state is a no-op after the first successful
    // CUDA update. Changing the source, geometry, hit ratio, identity, or
    // generation forces the stream attribute to be refreshed.
    [[nodiscard]] ThorImplementation::PersistingL2OperationResult trySetPersistingL2AccessPolicyWindow(
        const void* base,
        uint64_t bytes,
        float hitRatio,
        uint64_t sourceIdentity = 0,
        uint64_t policyGeneration = 0) const;

    // Repeated clears are likewise cached: once this Stream state knows the
    // window is disabled, no CUDA call is issued until a later successful set.
    [[nodiscard]] ThorImplementation::PersistingL2OperationResult tryClearPersistingL2AccessPolicyWindow() const;

    cublasHandle_t getCublasHandle() const;

    cublasLtHandle_t getCublasLtHandle() const;

    cublasLtHandle_t getCublasLtHandleUnchecked() const;

    bool operator==(const Stream &other) const { return state != nullptr && state == other.state; }

    int getGpuNum() const;

    bool isInitialized() const { return !uninitialized(); }

    virtual std::string getObjectName() const { return "Stream"; }

    // Process-lifetime streams cannot safely interact with CUDA from static
    // destruction. Mark the shared resource state so every handle agrees that
    // CUDA/library resources intentionally survive until process exit.
    void informIsStatic();

    uint64_t getId() const;

    // Grows the scratch buffer to at least bytes, then returns a lease on it. Growth
    // synchronizes this stream, frees the old buffer, and allocates the new one.
    // A zero-byte request returns an inactive lease and allocates nothing.
    // category and detail only label the allocation in THOR_MEMORY_DIAGNOSTICS.
    [[nodiscard]] ScratchLease leaseScratch(uint64_t bytes, std::string_view category = {}, std::string_view detail = {}) const;

    // nullptr when no lease is active.
    [[nodiscard]] void *scratchPointer() const;
    [[nodiscard]] uint64_t scratchCapacityBytes() const;
    // The largest active lease. The buffer never shrinks while a lease is active,
    // so capacity can exceed this after a large lessee is released.
    [[nodiscard]] uint64_t scratchRequiredBytes() const;
    [[nodiscard]] uint32_t scratchLeaseCount() const;
    // Counts buffer allocations over this stream's lifetime.
    [[nodiscard]] uint64_t scratchAllocationCount() const;

    // Process-wide counts, for memory diagnostics: streams created so far, and library handles alive now.
    struct LibraryHandleCounts {
        uint64_t streamsCreated = 0;
        int cudnnHandles = 0;
        int cublasHandles = 0;
        int cublasLtHandles = 0;
    };
    [[nodiscard]] static LibraryHandleCounts libraryHandleCounts();

    static Stream getNextUploadStream(uint32_t deviceNum);
    static void setMaxNumUploadStreams(uint32_t numGradientUpdateStreams);

    static Stream getNextDownloadStream(uint32_t deviceNum);
    static void setMaxNumDownloadStreams(uint32_t numGradientUpdateStreams);

   private:
    struct HostFunctionFailureState;
    struct StreamScratch;

    static void CUDART_CB hostFunctionTrampoline(void *rawArgs) noexcept;
    void rethrowHostFunctionFailure() const;

    void construct(int gpuNum);
    bool uninitialized() const { return state == nullptr; }

    // A handle on existing shared state (ScratchLease::stream()).
    explicit Stream(std::shared_ptr<State> existingState) : state(std::move(existingState)) {}

   private:
    std::shared_ptr<State> state;

    static std::unordered_map<uint32_t, Stream> staticDeviceStreams;
};

/**
 * A lazily allocated, owner-scoped pool for gradient-update streams.
 *
 * Each placed model owns one pool per GPU. All physical stamps for that model
 * on the GPU share the pool. The first three requests allocate distinct
 * streams; subsequent requests reuse those streams
 * round-robin. Keeping the pool owner-scoped prevents optimizer work from one
 * model from adding ordering dependencies to another concurrently executing
 * model.
 */
// THOR_GRADIENT_STREAMS=0: every network of the process runs its gradient work on its data streams, whatever its own
// setting (Network::setGradientStreamsEnabled). For comparing the two, and bisecting.
[[nodiscard]] bool gradientStreamsAllowed();

class GradientUpdateStreamPool {
   public:
    static constexpr uint32_t MAX_STREAMS = 3;

    // onDataStreams: the model's gradient work has no streams of its own (Network::setGradientStreamsEnabled(false)).
    // A layer then updates its parameters on its own data stream, and its backward plans run their stages one after
    // another on their stream, with no helper streams; getNext() is not called.
    explicit GradientUpdateStreamPool(uint32_t deviceNum, bool onDataStreams = false)
        : deviceNum(deviceNum), dataStreamsOnly(onDataStreams) {}

    Stream getNext();

    uint32_t getDeviceNum() const { return deviceNum; }
    uint32_t getNumAllocatedStreams() const;
    [[nodiscard]] bool onDataStreams() const { return dataStreamsOnly; }

   private:
    const uint32_t deviceNum;
    const bool dataStreamsOnly;
    mutable std::mutex mtx;
    std::deque<Stream> streams;
    uint32_t nextStreamIndex = 0;
};
