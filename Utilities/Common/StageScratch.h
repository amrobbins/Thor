#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace ThorImplementation {

/**
 * The device scratch one stamped stage uses while it runs: nothing, a lease on a stream's shared scratch buffer, or a
 * private buffer.
 *
 * A lease is only used by work enqueued on the leasing stream, and the stage reads the buffer each time it enqueues
 * work (pointerFor / tensorFor), because a later lease on that stream may move it.
 * - Stages pinned to their stamping stream (convolutions) lease when stamped and use pointerFor, which refuses any
 *   other stream.
 * - Other stages start with a private buffer. A StampedExecutionPlan swaps it for a lease on its stream for the stages
 *   its schedule runs on that stream (bindToStream). tensorFor on any other stream uses a private buffer instead,
 *   allocated the first time it is needed.
 * - A stage captured into a CUDA graph keeps the address it was captured with, so privatize() gives it a private
 *   buffer before capture.
 *
 * Copies share one binding, so changing any copy changes all of them. Binding, growing and privatizing happen at stamp
 * or link time, not concurrently with launches of the same stage.
 */
class StageScratch {
   public:
    StageScratch() = default;

    [[nodiscard]] static StageScratch leased(const Stream& stream,
                                             uint64_t bytes,
                                             std::string_view category,
                                             std::string_view detail = {});
    [[nodiscard]] static StageScratch privateBuffer(const TensorPlacement& placement,
                                                    uint64_t bytes,
                                                    std::string_view category,
                                                    std::string_view detail = {});

    [[nodiscard]] uint64_t bytes() const { return binding ? binding->bytes : 0; }
    [[nodiscard]] bool empty() const { return bytes() == 0; }
    [[nodiscard]] bool isLeased() const { return binding && binding->lease.active(); }
    // Id of the leasing stream, or 0.
    [[nodiscard]] uint64_t leaseStreamId() const { return isLeased() ? binding->lease.streamId() : 0; }

    // The buffer for work enqueued on run_stream now; nullptr when empty. A leased binding throws unless run_stream is
    // the leasing stream, and throws while run_stream is capturing a CUDA graph.
    [[nodiscard]] void* pointerFor(const Stream& run_stream, std::string_view owner) const;

    // The buffer as a UINT8 tensor (at least bytes() long) for work enqueued on run_stream now; nullopt when empty.
    // A lease is used on its own stream, a private buffer on any other. Debug builds also refuse a lease while
    // run_stream is capturing (pointerFor always does).
    [[nodiscard]] std::optional<Tensor> tensorFor(const Stream& run_stream, std::string_view owner) const;

    // The address a launch on the leasing stream (or any launch, when private) would use, for diagnostics; 0 when empty.
    [[nodiscard]] uintptr_t identity() const;

    // Make the binding at least required_bytes: a larger lease on the same stream, or a larger private buffer. An
    // empty binding becomes a private buffer.
    void ensureBytes(const TensorPlacement& placement,
                     uint64_t required_bytes,
                     std::string_view category,
                     std::string_view detail = {});

    // Swap a private buffer for a lease on stream. No-op when empty, already leased, or on another GPU.
    void bindToStream(const Stream& stream) const;

    // Swap a lease for a private buffer of the same size. No-op unless leased. Call outside stream capture.
    void privatize(std::string_view category) const;

   private:
    // Frees the private buffer, if any, and tells the memory diagnostics. Call with binding->mutex held.
    void releasePrivateBuffer() const;

    struct Binding {
        uint64_t bytes = 0;
        TensorPlacement placement;
        std::string category;
        Stream::ScratchLease lease;
        std::optional<Tensor> buffer;
        std::mutex mutex;  // guards buffer when allocated on first use
    };

    std::shared_ptr<Binding> binding;
};

}  // namespace ThorImplementation
