#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

class Stream;

namespace ThorImplementation {

// One device buffer per stream for stamped plans' temporaries: values a plan's stages produce and consume that are not
// the plan's outputs (backward's dZ between its elementwise kernel and its GEMMs, say), dead once the plan ends.
//
// A stream runs plans one after another, and a plan joins its helper lanes before it returns, so every plan stamped on
// a stream may use the same bytes: each plan packs its temporaries from offset 0, and the buffer is as large as the
// largest plan's. Stage kernels keep the addresses they were stamped with, so the buffer never moves: it is a virtual
// address range reserved once, with physical pages mapped onto its end as later plans need more.
//
// The GPU's shared tail page (GpuTailPageAllocation.h) is mapped right after the mapped pages, so the last segment's
// 128 bytes of padding never cost a page of their own.
//
// The arena lives while any plan's temporaries use it.
class PlanTemporaryArena {
   public:
    // The arena of `stream`, created on first use.
    static std::shared_ptr<PlanTemporaryArena> forStream(const Stream& stream);

    ~PlanTemporaryArena();
    PlanTemporaryArena(const PlanTemporaryArena&) = delete;
    PlanTemporaryArena& operator=(const PlanTemporaryArena&) = delete;

    [[nodiscard]] uint64_t streamId() const { return stream_id; }
    [[nodiscard]] int gpuNum() const { return gpu_num; }
    [[nodiscard]] void* base() const { return reinterpret_cast<void*>(reserved_base); }
    [[nodiscard]] uint64_t mappedBytes() const;
    // Whether `address` lies in the arena's reserved address range.
    [[nodiscard]] bool contains(const void* address) const;

    // Maps pages until [0, bytes) is backed, with the shared tail page after them. Never moves the base. Moving the tail
    // page waits for the GPU (stamping only).
    void ensureMapped(uint64_t bytes);

   private:
    PlanTemporaryArena(uint64_t stream_id, int gpu_num);

    uint64_t stream_id = 0;
    int gpu_num = 0;
    uint64_t granularity = 0;
    unsigned long long reserved_base = 0;
    uint64_t reserved_bytes = 0;
    mutable std::mutex mutex;
    uint64_t mapped_bytes = 0;
    std::vector<unsigned long long> handles;
    std::vector<uint64_t> chunk_bytes;
};

// While alive on this thread, plans stamped with FusedEquation put their temporaries in the arena of the stream they
// are stamped on, packed one after another from offset 0 of each stream's arena (nested stamps continue the packing).
// Only for plans that always run on their stamping stream: such a plan refuses to run on another one.
class ScopedPlanTemporaries {
   public:
    ScopedPlanTemporaries();
    ~ScopedPlanTemporaries();
    ScopedPlanTemporaries(const ScopedPlanTemporaries&) = delete;
    ScopedPlanTemporaries& operator=(const ScopedPlanTemporaries&) = delete;

    // The innermost scope on this thread, or nullptr.
    static ScopedPlanTemporaries* active();

    // A 256-byte aligned offset for `bytes` (plus Thor's 128 bytes of end padding) in `stream`'s arena, mapping pages
    // as needed. Returns the arena, which the caller keeps alive while it uses the bytes.
    std::shared_ptr<PlanTemporaryArena> reserve(const Stream& stream, uint64_t bytes, uint64_t& offset);

    // The next plan stamped in this scope may write a temporary over this tensor (its id), one of the plan's inputs, once the
    // plan has read it: nothing else reads it until the plan has run. The plan's stage that writes there may then run before
    // the rest of the plan, which in the arena could be written over by the stream's other plans in between.
    void mayWriteOver(uint64_t tensor_id) { may_write_over.push_back(tensor_id); }
    [[nodiscard]] std::vector<uint64_t> takeMayWriteOver() { return std::exchange(may_write_over, {}); }

    // Bytes packed so far in this scope, over every stream.
    [[nodiscard]] uint64_t packedBytes() const;

   private:
    ScopedPlanTemporaries* previous = nullptr;
    std::vector<std::pair<uint64_t, uint64_t>> cursor_by_stream_id;
    std::vector<uint64_t> may_write_over;
};

}  // namespace ThorImplementation
