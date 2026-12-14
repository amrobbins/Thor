#pragma once

#include <cstdint>

#ifdef THOR_DEBUG
#include <cuda_runtime_api.h>

#include <optional>
#endif

namespace ThorImplementation {

#ifdef THOR_DEBUG
// Debug/test-only accounting for CUDA synchronization operations emitted
// through Thor's central Event/Stream wrappers. Production Release builds do
// not contain the counters or instrumentation calls.
struct SynchronizationOperationCounts {
    uint64_t eventRecordCount = 0;
    uint64_t streamWaitEventCount = 0;
    uint64_t hostEventSynchronizeCount = 0;
};

void resetSynchronizationOperationCountsForTests();
[[nodiscard]] SynchronizationOperationCounts synchronizationOperationCountsForTests();

// The next `count` Event::query() calls report `error` instead of the event's status: a device error a test can raise
// without breaking the CUDA context.
void failNextEventQueriesForTests(cudaError_t error, uint32_t count = 1);
// The same for the next `count` Event::synchronize() calls.
void failNextEventSynchronizesForTests(cudaError_t error, uint32_t count = 1);

// The next `count` batch-session buffer requeues (the queue push that returns a released batch buffer to its session's
// pool) throw std::bad_alloc: the allocation failure a test cannot otherwise cause.
void failNextBatchRequeuesForTests(uint32_t count = 1);

// The safety rechecks of waitForNotification() (NotifiedWait.h) that found their condition already true: notifications
// that were missed.
[[nodiscard]] uint64_t missedNotificationCountForTests();

namespace detail {
void recordMissedNotificationForTests() noexcept;
// The injected failure for this Event::query() call, if one is armed (and counts it down).
[[nodiscard]] std::optional<cudaError_t> takeInjectedEventQueryFailureForTests() noexcept;
// The injected failure for this Event::synchronize() call, if one is armed (and counts it down).
[[nodiscard]] std::optional<cudaError_t> takeInjectedEventSynchronizeFailureForTests() noexcept;
// Whether this batch requeue is to fail (and counts it down).
[[nodiscard]] bool takeInjectedBatchRequeueFailureForTests() noexcept;
void recordCudaEventRecordForTests() noexcept;
void recordCudaStreamWaitEventForTests() noexcept;
void recordCudaEventSynchronizeForTests() noexcept;
}  // namespace detail
#endif

}  // namespace ThorImplementation
