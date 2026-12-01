#include "Utilities/Common/StageScratch.h"

#include "Utilities/Common/GpuMemoryDiagnostics.h"

#include <stdexcept>
#include <string>

namespace ThorImplementation {

namespace {

Tensor allocatePrivateStageScratch(const TensorPlacement& placement,
                                   uint64_t bytes,
                                   std::string_view category,
                                   std::string_view detail) {
    reportGpuWorkspaceAllocationRequest(category, placement.getDeviceNum(), bytes, detail);
    ScopedGpuAllocationContext allocation_context(std::string(category) + ": " + std::string(detail));
    return Tensor(placement, TensorDescriptor(DataType::UINT8, {bytes}), 256);
}

bool streamIsCapturing(const Stream& stream) {
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    const cudaError_t capture_query = cudaStreamIsCapturing(stream.getStream(), &capture_status);
    return capture_query != cudaSuccess || capture_status != cudaStreamCaptureStatusNone;
}

}  // namespace

StageScratch StageScratch::leased(const Stream& stream, uint64_t bytes, std::string_view category, std::string_view detail) {
    StageScratch scratch;
    if (bytes == 0) {
        return scratch;
    }
    scratch.binding = std::make_shared<Binding>();
    scratch.binding->bytes = bytes;
    scratch.binding->placement = TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    scratch.binding->category = std::string(category);
    scratch.binding->lease = stream.leaseScratch(bytes, category, detail);
    return scratch;
}

StageScratch StageScratch::privateBuffer(const TensorPlacement& placement,
                                         uint64_t bytes,
                                         std::string_view category,
                                         std::string_view detail) {
    StageScratch scratch;
    if (bytes == 0) {
        return scratch;
    }
    scratch.binding = std::make_shared<Binding>();
    scratch.binding->bytes = bytes;
    scratch.binding->placement = placement;
    scratch.binding->category = std::string(category);
    scratch.binding->buffer = allocatePrivateStageScratch(placement, bytes, category, detail);
    return scratch;
}

void* StageScratch::pointerFor(const Stream& run_stream, std::string_view owner) const {
    if (!binding) {
        return nullptr;
    }
    if (!binding->lease.active()) {
        std::lock_guard<std::mutex> lock(binding->mutex);
        if (!binding->buffer.has_value()) {
            throw std::runtime_error(std::string(owner) + " stage scratch has neither a lease nor a buffer.");
        }
        return binding->buffer->getMemPtr<void>();
    }
    if (!binding->lease.belongsTo(run_stream)) {
        throw std::runtime_error(std::string(owner) + " leased scratch on stream " +
                                 std::to_string(binding->lease.streamId()) + " but was enqueued on stream " +
                                 std::to_string(run_stream.getId()) +
                                 "; stream order is what keeps lessees of one buffer apart.");
    }
    if (streamIsCapturing(run_stream)) {
        throw std::runtime_error(std::string(owner) +
                                 " would capture leased stream scratch into a CUDA graph; the graph would keep a "
                                 "buffer address that later leases may move. Privatize its scratch before capture.");
    }
    return binding->lease.pointer();
}

std::optional<Tensor> StageScratch::tensorFor(const Stream& run_stream, std::string_view owner) const {
    if (!binding) {
        return std::nullopt;
    }
    if (binding->lease.active() && binding->lease.belongsTo(run_stream)) {
#ifdef THOR_DEBUG
        // Thor privatizes every stage before it captures one (appendPlanSequentiallyIntoGraph). The check is debug-only
        // because this path runs at every launch of small stages (matmul, norms, attention).
        if (streamIsCapturing(run_stream)) {
            throw std::runtime_error(std::string(owner) +
                                     " would capture leased stream scratch into a CUDA graph; the graph would keep a "
                                     "buffer address that later leases may move. Privatize its scratch before capture.");
        }
#endif
        return binding->lease.tensor();
    }

    // A private buffer: this stage's own, or, for a leased stage run on another stream, one made on first use.
    std::lock_guard<std::mutex> lock(binding->mutex);
    if (!binding->buffer.has_value()) {
        if (streamIsCapturing(run_stream)) {
            throw std::runtime_error(std::string(owner) +
                                     " needs a private scratch buffer for a stream other than its lease's, and cannot "
                                     "allocate one while that stream is capturing a CUDA graph.");
        }
        binding->buffer = allocatePrivateStageScratch(
            binding->placement, binding->bytes, binding->category, "private copy for a stream other than the lease's");
    }
    return binding->buffer.value();
}

uintptr_t StageScratch::identity() const {
    if (!binding) {
        return 0;
    }
    if (binding->lease.active()) {
        return reinterpret_cast<uintptr_t>(binding->lease.pointer());
    }
    std::lock_guard<std::mutex> lock(binding->mutex);
    return binding->buffer.has_value() ? reinterpret_cast<uintptr_t>(binding->buffer->getMemPtr<void>()) : 0;
}

void StageScratch::ensureBytes(const TensorPlacement& placement,
                               uint64_t required_bytes,
                               std::string_view category,
                               std::string_view detail) {
    if (required_bytes == 0 || bytes() >= required_bytes) {
        return;
    }
    if (!binding) {
        *this = privateBuffer(placement, required_bytes, category, detail);
        return;
    }
    std::lock_guard<std::mutex> lock(binding->mutex);
    if (binding->lease.active()) {
        // Lease the larger size first, so the stream's buffer grows at most once.
        const Stream stream = binding->lease.stream();
        Stream::ScratchLease larger = stream.leaseScratch(required_bytes, category, detail);
        binding->lease = std::move(larger);
        releasePrivateBuffer();  // a fallback private copy is now too small
    } else {
        releasePrivateBuffer();
        binding->buffer = allocatePrivateStageScratch(placement, required_bytes, category, detail);
    }
    binding->bytes = required_bytes;
    binding->placement = placement;
    binding->category = std::string(category);
}

void StageScratch::bindToStream(const Stream& stream) const {
    if (!binding || binding->lease.active() || stream.getGpuNum() != binding->placement.getDeviceNum() ||
        binding->placement.getMemDevice() != TensorPlacement::MemDevices::GPU) {
        return;
    }
    std::lock_guard<std::mutex> lock(binding->mutex);
    binding->lease = stream.leaseScratch(binding->bytes, binding->category, "bound to the stream that runs it");
    releasePrivateBuffer();
}

void StageScratch::releasePrivateBuffer() const {
    if (binding->buffer.has_value()) {
        reportGpuWorkspaceRelease(binding->category, binding->placement.getDeviceNum(), binding->buffer->getArraySizeInBytes());
        binding->buffer.reset();
    }
}

void StageScratch::privatize(std::string_view category) const {
    if (!isLeased()) {
        return;
    }
    std::lock_guard<std::mutex> lock(binding->mutex);
    if (!binding->buffer.has_value()) {
        binding->buffer = allocatePrivateStageScratch(
            binding->placement, binding->bytes, category, "private copy of a stream scratch lease, for CUDA graph capture");
    }
    binding->lease.release();
}

}  // namespace ThorImplementation
