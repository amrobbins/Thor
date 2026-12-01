#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ThorImplementation {

struct GpuMemorySnapshot {
    bool available = false;
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
};

[[nodiscard]] bool gpuMemoryDiagnosticsEnabled();
[[nodiscard]] GpuMemorySnapshot queryGpuMemorySnapshot(int gpu_num) noexcept;
[[nodiscard]] std::string formatGpuMemoryBytes(uint64_t bytes);

// Provides allocation-specific context to Tensor's GPU OOM error reporting.
// Nesting is supported; destruction restores the previous context.
class ScopedGpuAllocationContext {
   public:
    explicit ScopedGpuAllocationContext(std::string context);
    ~ScopedGpuAllocationContext();

    ScopedGpuAllocationContext(const ScopedGpuAllocationContext&) = delete;
    ScopedGpuAllocationContext& operator=(const ScopedGpuAllocationContext&) = delete;

   private:
    std::string previous_context;
};

[[nodiscard]] std::string currentGpuAllocationContext();

// Placement-scoped diagnostics are opt-in through THOR_MEMORY_DIAGNOSTICS=1.
// They report net GPU memory change across Network::place() and aggregate the
// workspace allocation requests made while stamping. The allocation logs are
// intentionally emitted before cudaMalloc so an OOM still identifies the
// operation that requested the memory.
class GpuMemoryDiagnosticsPlacementSession {
   public:
    GpuMemoryDiagnosticsPlacementSession(std::string context, std::vector<int32_t> gpu_nums);
    ~GpuMemoryDiagnosticsPlacementSession();

    GpuMemoryDiagnosticsPlacementSession(const GpuMemoryDiagnosticsPlacementSession&) = delete;
    GpuMemoryDiagnosticsPlacementSession& operator=(const GpuMemoryDiagnosticsPlacementSession&) = delete;

   private:
    friend void reportGpuWorkspaceAllocationRequest(std::string_view category,
                                                    int gpu_num,
                                                    uint64_t requested_bytes,
                                                    std::string_view detail);
    friend void reportGpuWorkspaceRelease(std::string_view category, int gpu_num, uint64_t released_bytes) noexcept;

    friend void reportGpuTensorAllocation(int gpu_num,
                                          const void* address,
                                          uint64_t bytes,
                                          std::string_view element_type,
                                          const std::vector<uint64_t>& dimensions) noexcept;
    friend void reportGpuTensorFree(const void* address) noexcept;
    friend void relabelGpuTensor(const void* address, std::string_view context) noexcept;
    friend void reportGpuModuleLoad(int64_t free_memory_drop_bytes) noexcept;
    friend class ScopedGpuModuleLoadMeasurement;
    struct Impl;
    std::unique_ptr<Impl> impl;
    GpuMemoryDiagnosticsPlacementSession* previous_session = nullptr;
    std::string previous_allocation_context;
};

void reportGpuWorkspaceAllocationRequest(std::string_view category,
                                         int gpu_num,
                                         uint64_t requested_bytes,
                                         std::string_view detail = {});

// A workspace reported above was freed again during the placement, so the summaries' held totals leave it out. Used
// when a stage's private buffer is swapped for a lease on its stream's shared scratch, and when that scratch is freed.
void reportGpuWorkspaceRelease(std::string_view category, int gpu_num, uint64_t released_bytes) noexcept;

// The allocation census (THOR_MEMORY_DIAGNOSTICS): Tensor reports every GPU allocation it makes and frees on the
// placing thread while a placement session is open. An allocation's label is its context up to the first ':' (a role
// such as "forward_plan" or "parameter", a category such as "matmul", or else the placement's own context). The
// session's summary totals what is still held by label, then by label and shape, and compares the total with the
// GPU's net free-memory change (the rest is memory Thor does not allocate as tensors: library handles, loaded kernel
// modules, local memory, raw cudaMalloc). THOR_MEMORY_DIAGNOSTICS=trace also splits each group by call site and
// prints where the largest groups were allocated (a backtrace of each group's first allocation).
void reportGpuTensorAllocation(int gpu_num,
                               const void* address,
                               uint64_t bytes,
                               std::string_view element_type,
                               const std::vector<uint64_t>& dimensions) noexcept;
void reportGpuTensorFree(const void* address) noexcept;

// Moves a held allocation to another label, for a role known only after the allocation (e.g. a forward plan's output
// that backward retains). Ignored outside a session or for an address the census does not hold.
void relabelGpuTensor(const void* address, std::string_view context) noexcept;

// A kernel module load's drop in free GPU memory (approximate: it includes anything else allocated at the same time).
void reportGpuModuleLoad(int64_t free_memory_drop_bytes) noexcept;

// Wrap a cuModuleLoadData so the census can count module memory. Measures only inside an enabled placement session.
class ScopedGpuModuleLoadMeasurement {
   public:
    ScopedGpuModuleLoadMeasurement() noexcept;
    ~ScopedGpuModuleLoadMeasurement();

    ScopedGpuModuleLoadMeasurement(const ScopedGpuModuleLoadMeasurement&) = delete;
    ScopedGpuModuleLoadMeasurement& operator=(const ScopedGpuModuleLoadMeasurement&) = delete;

   private:
    bool measuring = false;
    uint64_t free_before = 0;
};

}  // namespace ThorImplementation
