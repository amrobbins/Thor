#pragma once

#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>

namespace Thor {

class TrainingCancelled : public std::runtime_error {
   public:
    explicit TrainingCancelled(const std::string& message = "Training cancelled.") : std::runtime_error(message) {}
};

class TrainingInterrupted : public std::runtime_error {
   public:
    explicit TrainingInterrupted(const std::string& message = "Training interrupted.") : std::runtime_error(message) {}
};

class TrainingCancellationToken {
   public:
    // A token no source cancels.
    TrainingCancellationToken() = default;

    [[nodiscard]] bool isCancellationRequested() const { return stopToken_.stop_requested(); }

    void throwIfCancellationRequested(const std::string& message = "Training cancelled.") const {
        if (isCancellationRequested()) {
            throw TrainingCancelled(message);
        }
    }

    // How a blocked wait learns of a cancellation without polling: a std::stop_callback on this token runs when
    // cancellation is requested (at once if it already was), and a std::condition_variable_any wait given it wakes then.
    [[nodiscard]] const std::stop_token& stopToken() const { return stopToken_; }

   private:
    explicit TrainingCancellationToken(std::stop_token stopToken) : stopToken_(std::move(stopToken)) {}

    std::stop_token stopToken_;

    friend class TrainingCancellationSource;
};

class TrainingCancellationSource {
   public:
    [[nodiscard]] TrainingCancellationToken token() const { return TrainingCancellationToken(source.get_token()); }

    // Cancels every token of this source, running their stop callbacks on this thread.
    void requestCancellation() const { source.request_stop(); }

    [[nodiscard]] bool isCancellationRequested() const { return source.stop_requested(); }

   private:
    // request_stop() is const in effect (the stop state is shared, not part of the source's value).
    mutable std::stop_source source;
};

}  // namespace Thor
