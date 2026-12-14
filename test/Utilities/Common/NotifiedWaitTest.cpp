#include "Utilities/Common/NotifiedWait.h"
#include "Utilities/Common/SynchronizationDiagnostics.h"

#include "gtest/gtest.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>

using ThorImplementation::waitForNotification;

namespace {

uint64_t missedNotifications() {
#ifdef THOR_DEBUG
    return ThorImplementation::missedNotificationCountForTests();
#else
    return 0;
#endif
}

}  // namespace

TEST(NotifiedWait, ANotifiedChangeEndsTheWaitWithoutTheSafetyRecheck) {
    std::mutex mutex;
    std::condition_variable cv;
    bool ready = false;
    const uint64_t missedBefore = missedNotifications();

    std::thread changer([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        {
            std::lock_guard<std::mutex> lock(mutex);
            ready = true;
        }
        cv.notify_all();
    });
    const auto start = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lock(mutex);
        waitForNotification(cv, lock, std::chrono::seconds(30), [&]() { return ready; });
        EXPECT_TRUE(ready);
    }
    changer.join();

    // Woken by the notification, long before the recheck.
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(15));
    EXPECT_EQ(missedNotifications(), missedBefore);
}

TEST(NotifiedWait, AnUnnotifiedChangeIsRecoveredByTheSafetyRecheckAndCounted) {
    std::mutex mutex;
    std::condition_variable cv;
    bool ready = false;
    const uint64_t missedBefore = missedNotifications();

    std::thread changer([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::lock_guard<std::mutex> lock(mutex);
        ready = true;  // The bug the recheck exists for: no notification.
    });
    {
        std::unique_lock<std::mutex> lock(mutex);
        waitForNotification(cv, lock, std::chrono::milliseconds(50), [&]() { return ready; });
        EXPECT_TRUE(ready);
    }
    changer.join();

#ifdef THOR_DEBUG
    EXPECT_EQ(missedNotifications(), missedBefore + 1);
#else
    (void)missedBefore;
#endif
}

TEST(NotifiedWait, AStopRequestEndsAStopTokenWait) {
    std::mutex mutex;
    std::condition_variable_any cv;
    std::stop_source source;
    const uint64_t missedBefore = missedNotifications();

    std::thread canceller([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        source.request_stop();  // Needs no access to cv.
    });
    const auto start = std::chrono::steady_clock::now();
    bool satisfied = true;
    {
        std::unique_lock<std::mutex> lock(mutex);
        satisfied = waitForNotification(cv, lock, source.get_token(), std::chrono::seconds(30), []() { return false; });
    }
    canceller.join();

    EXPECT_FALSE(satisfied);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(15));
    EXPECT_EQ(missedNotifications(), missedBefore);
}

TEST(NotifiedWait, AStopTokenWaitReturnsAtOnceWhenStoppedOrSatisfiedAlready) {
    std::mutex mutex;
    std::condition_variable_any cv;
    std::stop_source source;
    std::unique_lock<std::mutex> lock(mutex);

    EXPECT_TRUE(waitForNotification(cv, lock, source.get_token(), std::chrono::seconds(30), []() { return true; }));
    source.request_stop();
    EXPECT_FALSE(waitForNotification(cv, lock, source.get_token(), std::chrono::seconds(30), []() { return false; }));
    // A satisfied condition is reported as satisfied, stopped or not.
    EXPECT_TRUE(waitForNotification(cv, lock, source.get_token(), std::chrono::seconds(30), []() { return true; }));
}
