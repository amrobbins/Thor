#include "Utilities/Random/FullPeriodRandom.h"

#include <stdio.h>
#include "cuda.h"
#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

using std::pair;
using std::set;
using std::string;
using std::vector;

TEST(FullPeriodRandom, createsAFullPeriodCycle) {
    srand(time(nullptr));

    bool PRINT = false;

    for (int test = 0; test < 100; ++test) {
        uint32_t period = rand() % 10000 + 1;

        FullPeriodRandom fullPeriodRandom(period, rand() % 2 ? true : false);

        for (uint32_t j = 0; j < 3; ++j) {
            set<uint64_t> observedNumbers;
            for (uint32_t i = 0; i < period; ++i) {
                uint64_t number = fullPeriodRandom.getRandomNumber();
                ASSERT_LT(number, period);
                observedNumbers.insert(number);
            }
            ASSERT_EQ(observedNumbers.size(), period);
        }

        if (PRINT) {
            for (uint32_t j = 0; j < 3; ++j) {
                for (uint32_t i = 0; i < period; ++i) {
                    printf("%ld\n", fullPeriodRandom.getRandomNumber());
                }
                printf("\n\n");
            }
            printf("------------------------\n\n");
        }
    }
}

// A seed (as the trainer derives one: any 64-bit value) gives the same order every time, period after period; another
// seed another order; each period still every number once.
TEST(FullPeriodRandom, ASeedGivesTheSameOrderEveryPeriod) {
    for (uint64_t period : {2ull, 7ull, 100ull, 4099ull, 65536ull}) {
        SCOPED_TRACE(period);
        auto draw = [&](uint64_t seed) {
            FullPeriodRandom random(period);
            random.reseed(seed);
            vector<uint64_t> order;
            for (uint64_t i = 0; i < 3 * period; ++i) order.push_back(random.getRandomNumber());
            return order;
        };
        const uint64_t seed = 0xD1B54A32D192ED03ull;  // a top-bit seed: its first LCG step wraps
        const vector<uint64_t> first = draw(seed);
        EXPECT_EQ(first, draw(seed));
        if (period > 2) EXPECT_NE(first, draw(seed + 1));
        for (uint64_t p = 0; p < 3; ++p) {
            set<uint64_t> seen(first.begin() + p * period, first.begin() + (p + 1) * period);
            EXPECT_EQ(seen.size(), period);
            EXPECT_LT(*seen.rbegin(), period);
        }
    }
}

// Shared by threads (synchronized): between them they draw every number once a period. (Before, the lock was taken
// inside an if and released at once, so concurrent draws raced on the generator's state.)
TEST(FullPeriodRandom, SynchronizedDrawsFromManyThreadsCoverEachPeriodExactly) {
    constexpr uint64_t period = 10007;
    constexpr uint32_t threads = 8;
    constexpr uint64_t periods = 4;
    FullPeriodRandom random(period, /*synchronized=*/true);
    random.reseed(12345);
    vector<vector<uint64_t>> drawn(threads);
    vector<std::thread> workers;
    for (uint32_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            for (uint64_t i = t; i < periods * period; i += threads) drawn[t].push_back(random.getRandomNumber());
        });
    }
    for (std::thread& worker : workers) worker.join();
    vector<uint32_t> counts(period, 0);
    uint64_t total = 0;
    for (const vector<uint64_t>& numbers : drawn) {
        for (uint64_t n : numbers) {
            ASSERT_LT(n, period);
            ++counts[n];
            ++total;
        }
    }
    EXPECT_EQ(total, periods * period);
    for (uint64_t n = 0; n < period; ++n) ASSERT_EQ(counts[n], periods) << n;
}
