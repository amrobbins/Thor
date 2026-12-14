#include "DeepLearning/Api/Training/Cancellation/TrainingCancellation.h"

#include "gtest/gtest.h"

#include <stop_token>

using namespace Thor;

TEST(TrainingCancellationToken, DefaultTokenIsNotCancelled) {
    TrainingCancellationToken token;

    EXPECT_FALSE(token.isCancellationRequested());
    EXPECT_NO_THROW(token.throwIfCancellationRequested());
}

TEST(TrainingCancellationSource, CancelsSharedTokens) {
    TrainingCancellationSource source;
    TrainingCancellationToken token = source.token();
    TrainingCancellationToken copiedToken = token;

    EXPECT_FALSE(source.isCancellationRequested());
    EXPECT_FALSE(token.isCancellationRequested());
    EXPECT_FALSE(copiedToken.isCancellationRequested());

    source.requestCancellation();

    EXPECT_TRUE(source.isCancellationRequested());
    EXPECT_TRUE(token.isCancellationRequested());
    EXPECT_TRUE(copiedToken.isCancellationRequested());
    EXPECT_THROW(token.throwIfCancellationRequested("stop fold"), TrainingCancelled);
}

TEST(TrainingCancellationSource, CancellationRunsTheTokensStopCallbacks) {
    TrainingCancellationSource source;
    TrainingCancellationToken token = source.token();
    int calls = 0;
    {
        // How a blocked wait learns of the cancellation: its callback wakes the wait.
        std::stop_callback callback(token.stopToken(), [&calls]() { ++calls; });
        EXPECT_EQ(calls, 0);
        source.requestCancellation();
        EXPECT_EQ(calls, 1);
        source.requestCancellation();
        EXPECT_EQ(calls, 1);
    }
    // Registered after the cancellation, a callback runs at once.
    std::stop_callback late(token.stopToken(), [&calls]() { ++calls; });
    EXPECT_EQ(calls, 2);
    // A default token has no source: nothing cancels it.
    EXPECT_FALSE(TrainingCancellationToken().stopToken().stop_possible());
}
