#include "Utilities/WorkQueue/AsyncQueue.h"

#include <stdio.h>
#include "cuda.h"
#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <chrono>
#include <future>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include "omp.h"

using std::mutex;
using std::pair;
using std::set;
using std::string;
using std::vector;

TEST(AsyncQueue, blockingApiWorks) {
    uint32_t numProcs = omp_get_num_procs() > 12 ? 12 : omp_get_num_procs();
    omp_set_num_threads(numProcs - 1);
    srand(time(nullptr));

    mutex mtx;

    for (int test = 0; test < 1; ++test) {
        AsyncQueue<uint32_t> queue(100);
        set<uint32_t> observedNumbers;

        const uint32_t numIters = 100000;

        queue.open();
#pragma omp parallel for schedule(static, 1)
        for (uint32_t i = 0; i < numIters; ++i) {
            bool status;
            status = queue.push(i);
            assert(status == true);

            if (queue.occupancy() > 95) {
                uint32_t val;
                if (i % 10 == 0) {
                    status = queue.peek(val);
                    assert(status == true);
                    assert(val < numIters);
                }
                status = queue.pop(val);
                assert(status == true);
                assert(val < numIters);
                mtx.lock();
                observedNumbers.insert(val);
                mtx.unlock();
            }
        }

        while (!queue.isEmpty()) {
            uint32_t val;
            bool status = queue.pop(val);
            ASSERT_EQ(status, true);
            ASSERT_LT(val, numIters);
            observedNumbers.insert(val);
        }

        ASSERT_EQ(observedNumbers.size(), numIters);
        ASSERT_EQ(queue.capacity(), 100);

        queue.close();
    }
}

TEST(AsyncQueue, nonBlockingApiWorks) {
    uint32_t numProcs = omp_get_num_procs() > 12 ? 12 : omp_get_num_procs();
    omp_set_num_threads(numProcs - 1);
    srand(time(nullptr));

    mutex mtx;

    for (int test = 0; test < 1; ++test) {
        AsyncQueue<uint32_t> queue(100);
        set<uint32_t> observedNumbers;

        const uint32_t numIters = 100000;

        queue.open();
#pragma omp parallel for schedule(static, 1)
        for (uint32_t i = 0; i < numIters; ++i) {
            bool status;
            do {
                status = queue.tryPush(i);
            } while (status != true);

            if (queue.occupancy() > 95) {
                uint32_t val;
                if (i % 10 == 0) {
                    status = queue.tryPeek(val);
                    if (status == true)
                        assert(val < numIters);
                }

                status = queue.tryPop(val);
                if (status == true) {
                    assert(status == true);
                    assert(val < numIters);
                    mtx.lock();
                    observedNumbers.insert(val);
                    mtx.unlock();
                }
            }
        }

        while (!queue.isEmpty()) {
            uint32_t val;
            bool status = queue.tryPop(val);
            ASSERT_EQ(status, true);
            ASSERT_LT(val, numIters);
            observedNumbers.insert(val);
        }

        ASSERT_EQ(observedNumbers.size(), numIters);
        ASSERT_EQ(queue.capacity(), 100);

        queue.close();
    }
}

// A push wakes one waiter. When a peek takes that wake (it leaves the element), it passes the wake on, so a pop waiting
// alongside it returns at once rather than at the 5 s safety recheck. Repeated so either waiter takes the wake.
TEST(AsyncQueue, aPopWaitingAlongsideAPeekIsWokenByThePush) {
    for (int attempt = 0; attempt < 6; ++attempt) {
        AsyncQueue<int> queue(4);
        queue.open();

        std::thread peeker([&queue]() {
            // The peek sees the element if it is woken before the pop takes it; otherwise it waits until the close.
            int peeked = 0;
            if (queue.peek(peeked)) {
                EXPECT_EQ(peeked, 7);
            }
        });
        std::promise<int> popped;
        std::future<int> poppedValue = popped.get_future();
        std::thread popper([&queue, &popped]() {
            int value = 0;
            EXPECT_TRUE(queue.pop(value));
            popped.set_value(value);
        });
        // Both are waiting on the empty queue.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        EXPECT_TRUE(queue.push(7));
        const bool popReturned = poppedValue.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
        EXPECT_TRUE(popReturned) << "attempt " << attempt;

        // A peek that lost the race to the pop waits until the close, so the queue closes before either thread is
        // joined (joining the peeker first hung whenever the push woke the pop). No ASSERT above: leaving early would
        // destroy the queue open and the threads joinable.
        queue.close();
        peeker.join();
        popper.join();
        if (popReturned) {
            EXPECT_EQ(poppedValue.get(), 7) << "attempt " << attempt;
        }
    }
}
