#pragma once

#include "Utilities/Common/SynchronizationDiagnostics.h"

#include <chrono>
#include <condition_variable>
#include <stop_token>

namespace ThorImplementation {

// The safety recheck interval of a waitForNotification that has no reason to choose another.
inline constexpr std::chrono::seconds kNotificationSafetyRecheckInterval{1};

// Waits on cv, with lock held, until pred() holds. Whoever changes what pred() reads does so under the lock and then
// notifies cv: that is how the wait ends. The safety recheck interval is not a poll. If pred() is found true when the
// interval elapses, a notification was missed; the wait recovers from it, and THOR_DEBUG builds count it
// (missedNotificationCountForTests()), since it is a bug. (A notification that lands just as the interval elapses can be
// counted too.)
template <class ConditionVariable, class Lock, class Rep, class Period, class Predicate>
void waitForNotification(ConditionVariable &cv,
                         Lock &lock,
                         std::chrono::duration<Rep, Period> safetyRecheckInterval,
                         Predicate pred) {
    while (!pred()) {
        if (cv.wait_for(lock, safetyRecheckInterval) == std::cv_status::timeout && pred()) {
#ifdef THOR_DEBUG
            detail::recordMissedNotificationForTests();
#endif
            return;
        }
    }
}

// The same, ending early when stopToken is stopped (a cancellation): a stop request wakes the wait itself, so whoever
// requests it needs no access to cv. Returns pred(): false when the wait ended because of the stop request.
template <class Lock, class Rep, class Period, class Predicate>
bool waitForNotification(std::condition_variable_any &cv,
                         Lock &lock,
                         std::stop_token stopToken,
                         std::chrono::duration<Rep, Period> safetyRecheckInterval,
                         Predicate pred) {
    while (!pred()) {
        if (stopToken.stop_requested())
            return false;
        const auto recheckAt = std::chrono::steady_clock::now() + safetyRecheckInterval;
        if (cv.wait_until(lock, stopToken, recheckAt, pred)) {
#ifdef THOR_DEBUG
            if (std::chrono::steady_clock::now() >= recheckAt)
                detail::recordMissedNotificationForTests();
#endif
            return true;
        }
    }
    return true;
}

}  // namespace ThorImplementation
