#include "Utilities/Common/SynchronizationDiagnostics.h"

#ifdef THOR_DEBUG
#include <atomic>

namespace ThorImplementation {
namespace {

struct AtomicSynchronizationOperationCounts {
    std::atomic<uint64_t> eventRecordCount{0};
    std::atomic<uint64_t> streamWaitEventCount{0};
    std::atomic<uint64_t> hostEventSynchronizeCount{0};
};

AtomicSynchronizationOperationCounts& synchronizationOperationCountsStorage() {
    static AtomicSynchronizationOperationCounts counts;
    return counts;
}

struct InjectedEventFailure {
    std::atomic<uint32_t> remaining{0};
    std::atomic<int> error{static_cast<int>(cudaSuccess)};
};

InjectedEventFailure& injectedEventQueryFailureStorage() {
    static InjectedEventFailure failure;
    return failure;
}

InjectedEventFailure& injectedEventSynchronizeFailureStorage() {
    static InjectedEventFailure failure;
    return failure;
}

std::atomic<uint32_t>& injectedBatchRequeueFailuresStorage() {
    static std::atomic<uint32_t> remaining{0};
    return remaining;
}

bool takeOne(std::atomic<uint32_t>& remainingCount) noexcept {
    uint32_t remaining = remainingCount.load(std::memory_order_acquire);
    while (remaining != 0) {
        if (remainingCount.compare_exchange_weak(remaining, remaining - 1, std::memory_order_acq_rel))
            return true;
    }
    return false;
}

void arm(InjectedEventFailure& failure, cudaError_t error, uint32_t count) {
    failure.error.store(static_cast<int>(error), std::memory_order_relaxed);
    failure.remaining.store(count, std::memory_order_release);
}

std::optional<cudaError_t> take(InjectedEventFailure& failure) noexcept {
    if (takeOne(failure.remaining))
        return static_cast<cudaError_t>(failure.error.load(std::memory_order_relaxed));
    return std::nullopt;
}

}  // namespace

void resetSynchronizationOperationCountsForTests() {
    AtomicSynchronizationOperationCounts& counts = synchronizationOperationCountsStorage();
    counts.eventRecordCount.store(0, std::memory_order_relaxed);
    counts.streamWaitEventCount.store(0, std::memory_order_relaxed);
    counts.hostEventSynchronizeCount.store(0, std::memory_order_relaxed);
}

SynchronizationOperationCounts synchronizationOperationCountsForTests() {
    const AtomicSynchronizationOperationCounts& counts = synchronizationOperationCountsStorage();
    return SynchronizationOperationCounts{
        .eventRecordCount = counts.eventRecordCount.load(std::memory_order_relaxed),
        .streamWaitEventCount = counts.streamWaitEventCount.load(std::memory_order_relaxed),
        .hostEventSynchronizeCount = counts.hostEventSynchronizeCount.load(std::memory_order_relaxed),
    };
}

static std::atomic<uint64_t>& missedNotificationCountStorage() {
    static std::atomic<uint64_t> count{0};
    return count;
}

uint64_t missedNotificationCountForTests() { return missedNotificationCountStorage().load(std::memory_order_relaxed); }

void detail::recordMissedNotificationForTests() noexcept {
    missedNotificationCountStorage().fetch_add(1, std::memory_order_relaxed);
}

void failNextEventQueriesForTests(cudaError_t error, uint32_t count) {
    arm(injectedEventQueryFailureStorage(), error, count);
}

void failNextEventSynchronizesForTests(cudaError_t error, uint32_t count) {
    arm(injectedEventSynchronizeFailureStorage(), error, count);
}

std::optional<cudaError_t> detail::takeInjectedEventQueryFailureForTests() noexcept {
    return take(injectedEventQueryFailureStorage());
}

std::optional<cudaError_t> detail::takeInjectedEventSynchronizeFailureForTests() noexcept {
    return take(injectedEventSynchronizeFailureStorage());
}

void failNextBatchRequeuesForTests(uint32_t count) {
    injectedBatchRequeueFailuresStorage().store(count, std::memory_order_release);
}

bool detail::takeInjectedBatchRequeueFailureForTests() noexcept { return takeOne(injectedBatchRequeueFailuresStorage()); }

void detail::recordCudaEventRecordForTests() noexcept {
    synchronizationOperationCountsStorage().eventRecordCount.fetch_add(1, std::memory_order_relaxed);
}

void detail::recordCudaStreamWaitEventForTests() noexcept {
    synchronizationOperationCountsStorage().streamWaitEventCount.fetch_add(1, std::memory_order_relaxed);
}

void detail::recordCudaEventSynchronizeForTests() noexcept {
    synchronizationOperationCountsStorage().hostEventSynchronizeCount.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace ThorImplementation
#endif
