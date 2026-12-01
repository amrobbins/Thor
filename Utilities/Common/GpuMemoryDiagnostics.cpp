#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/ScopedGpu.h"

#include "Utilities/Common/Stream.h"

#include <cuda_runtime.h>

#include <cxxabi.h>
#include <execinfo.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ThorImplementation {
namespace {

thread_local std::string gpu_allocation_context;
thread_local GpuMemoryDiagnosticsPlacementSession* active_placement_session = nullptr;

bool environmentEnabled(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && std::string(value) != "0";
}

struct DeviceRestoreGuard {
    int previous_gpu = -1;
    bool switched = false;

    ~DeviceRestoreGuard() {
        if (switched && previous_gpu >= 0) {
            (void)ScopedGpu::setCurrentDevice(previous_gpu);
        }
    }
};

std::string escapedDetail(std::string_view detail) {
    // One log line per entry: descriptors' toString() spans lines, so newlines become "; ".
    std::string out;
    out.reserve(detail.size());
    for (const char c : detail) {
        if (c == '\n') {
            while (!out.empty() && out.back() == ' ')
                out.pop_back();
            if (!out.empty())
                out += "; ";
            continue;
        }
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    while (out.size() >= 2 && out.compare(out.size() - 2, 2, "; ") == 0)
        out.resize(out.size() - 2);
    return out;
}

bool gpuMemoryDiagnosticsTraceEnabled() {
    const char* value = std::getenv("THOR_MEMORY_DIAGNOSTICS");
    return value != nullptr && std::string(value) == "trace";
}

// The census label of an allocation: its context up to the first ':' (a category such as "matmul", a role such as
// "forward_plan", or the placement's own context).
std::string censusLabel(std::string_view context) {
    std::string label(context.substr(0, context.find(':')));
    if (label.empty())
        label = "(no context)";
    if (label.size() > 80)
        label.resize(80);
    return escapedDetail(label);
}

// The rest of an allocation's census group: its element type and shape.
std::string censusShape(std::string_view element_type, const std::vector<uint64_t>& dims) {
    std::string shape = " | ";
    shape += element_type;
    shape += " [";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i != 0)
            shape += ',';
        shape += std::to_string(dims[i]);
    }
    shape += ']';
    return escapedDetail(shape);
}

// THOR_MEMORY_DIAGNOSTICS=trace splits groups by call site: a hash of the return addresses above the census and
// Tensor's allocation (frames 2-13), so one shape allocated from two places is two groups.
std::string censusSite(void* const* frames, int frame_count) {
    uint64_t hash = 1469598103934665603ULL;
    for (int f = 2; f < frame_count && f < 14; ++f) {
        hash ^= reinterpret_cast<uintptr_t>(frames[f]);
        hash *= 1099511628211ULL;
    }
    char text[16];
    std::snprintf(text, sizeof(text), "%06llx", static_cast<unsigned long long>(hash & 0xFFFFFFULL));
    return std::string(" site=") + text;
}

uint64_t queryGpuStackLimitBytes(int gpu_num) noexcept {
    int previous_gpu = -1;
    if (cudaGetDevice(&previous_gpu) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    DeviceRestoreGuard restore{.previous_gpu = previous_gpu, .switched = previous_gpu != gpu_num};
    if (restore.switched && ScopedGpu::setCurrentDevice(gpu_num) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    size_t stack = 0;
    if (cudaDeviceGetLimit(&stack, cudaLimitStackSize) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return static_cast<uint64_t>(stack);
}

// The driver reserves local memory for every thread the device can hold at once, at the per-thread stack size.
uint64_t gpuResidentThreadCount(int gpu_num) noexcept {
    int sms = 0;
    int threads_per_sm = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu_num) != cudaSuccess ||
        cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, gpu_num) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return static_cast<uint64_t>(sms) * static_cast<uint64_t>(threads_per_sm);
}

std::string demangledFrame(const char* symbol) {
    // glibc: "binary(mangled+0xoff) [0xaddr]".
    std::string text(symbol);
    const size_t open = text.find('(');
    const size_t plus = text.find('+', open == std::string::npos ? 0 : open);
    if (open == std::string::npos || plus == std::string::npos || plus <= open + 1)
        return text;
    const std::string mangled = text.substr(open + 1, plus - open - 1);
    int status = 0;
    char* demangled = abi::__cxa_demangle(mangled.c_str(), nullptr, nullptr, &status);
    std::string name = status == 0 && demangled != nullptr ? std::string(demangled) : mangled;
    std::free(demangled);
    if (name.size() > 160)
        name = name.substr(0, 157) + "...";
    return name;
}

}  // namespace

struct GpuMemoryDiagnosticsPlacementSession::Impl {
    std::string context;
    bool enabled = false;
    std::vector<int32_t> gpu_nums;
    std::map<int32_t, GpuMemorySnapshot> start_by_gpu;
    struct WorkspaceCategory {
        uint64_t count = 0;
        uint64_t total_bytes = 0;
        uint64_t max_bytes = 0;
        uint64_t released_bytes = 0;  // freed again during the placement (e.g. a private buffer swapped for a lease)
    };
    std::map<std::string, WorkspaceCategory> workspace_by_category;
    uint64_t workspace_request_count = 0;
    uint64_t workspace_request_bytes_total = 0;
    uint64_t workspace_released_bytes_total = 0;

    // The allocation census.
    struct CensusGroup {
        uint64_t count = 0;
        uint64_t allocated_bytes = 0;
        uint64_t freed_count = 0;
        uint64_t freed_bytes = 0;
        std::array<void*, 24> first_frames{};
        int first_frame_count = 0;
    };
    struct CensusAllocation {
        std::string group;
        std::string label;
        std::string shape;
        std::string site;
        uint64_t bytes = 0;
        int gpu_num = 0;
    };
    std::mutex census_mutex;
    std::map<std::string, CensusGroup> census_groups;
    std::unordered_map<const void*, CensusAllocation> census_live;
    std::map<int, uint64_t> census_held_by_gpu;
    bool census_trace = false;
    Stream::LibraryHandleCounts handles_at_start;
    std::map<int32_t, uint64_t> stack_limit_at_start;
    uint64_t module_loads = 0;
    int64_t module_bytes = 0;
};

bool gpuMemoryDiagnosticsEnabled() { return environmentEnabled("THOR_MEMORY_DIAGNOSTICS"); }

GpuMemorySnapshot queryGpuMemorySnapshot(int gpu_num) noexcept {
    GpuMemorySnapshot snapshot;
    int previous_gpu = -1;
    if (cudaGetDevice(&previous_gpu) != cudaSuccess) {
        (void)cudaGetLastError();
        return snapshot;
    }
    DeviceRestoreGuard restore{.previous_gpu = previous_gpu, .switched = previous_gpu != gpu_num};
    if (restore.switched && ScopedGpu::setCurrentDevice(gpu_num) != cudaSuccess) {
        (void)cudaGetLastError();
        return snapshot;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return snapshot;
    }
    snapshot.available = true;
    snapshot.free_bytes = static_cast<uint64_t>(free_bytes);
    snapshot.total_bytes = static_cast<uint64_t>(total_bytes);
    return snapshot;
}

std::string formatGpuMemoryBytes(uint64_t bytes) {
    static constexpr double KIB = 1024.0;
    static constexpr double MIB = 1024.0 * KIB;
    static constexpr double GIB = 1024.0 * MIB;
    std::ostringstream out;
    out << bytes << " B (" << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<uint64_t>(GIB)) {
        out << static_cast<double>(bytes) / GIB << " GiB";
    } else if (bytes >= static_cast<uint64_t>(MIB)) {
        out << static_cast<double>(bytes) / MIB << " MiB";
    } else if (bytes >= static_cast<uint64_t>(KIB)) {
        out << static_cast<double>(bytes) / KIB << " KiB";
    } else {
        out << static_cast<double>(bytes) << " B";
    }
    out << ')';
    return out.str();
}

ScopedGpuAllocationContext::ScopedGpuAllocationContext(std::string context)
    : previous_context(std::move(gpu_allocation_context)) {
    gpu_allocation_context = std::move(context);
}

ScopedGpuAllocationContext::~ScopedGpuAllocationContext() { gpu_allocation_context = std::move(previous_context); }

std::string currentGpuAllocationContext() { return gpu_allocation_context; }

GpuMemoryDiagnosticsPlacementSession::GpuMemoryDiagnosticsPlacementSession(std::string context,
                                                                           std::vector<int32_t> gpu_nums)
    : impl(std::make_unique<Impl>()) {
    impl->context = std::move(context);
    impl->enabled = gpuMemoryDiagnosticsEnabled();
    impl->census_trace = gpuMemoryDiagnosticsTraceEnabled();
    impl->handles_at_start = Stream::libraryHandleCounts();
    previous_allocation_context = std::move(gpu_allocation_context);
    gpu_allocation_context = impl->context;
    impl->gpu_nums = std::move(gpu_nums);
    std::sort(impl->gpu_nums.begin(), impl->gpu_nums.end());
    impl->gpu_nums.erase(std::unique(impl->gpu_nums.begin(), impl->gpu_nums.end()), impl->gpu_nums.end());
    previous_session = active_placement_session;
    if (!impl->enabled) {
        return;
    }
    active_placement_session = this;
    for (const int32_t gpu_num : impl->gpu_nums) {
        const GpuMemorySnapshot snapshot = queryGpuMemorySnapshot(gpu_num);
        impl->start_by_gpu.emplace(gpu_num, snapshot);
        impl->stack_limit_at_start[gpu_num] = queryGpuStackLimitBytes(gpu_num);
        if (snapshot.available) {
            std::printf("INFO Thor GPU memory placement start: context=\"%s\" gpu=%d free=%s total=%s\n",
                        escapedDetail(impl->context).c_str(),
                        gpu_num,
                        formatGpuMemoryBytes(snapshot.free_bytes).c_str(),
                        formatGpuMemoryBytes(snapshot.total_bytes).c_str());
        }
    }
    std::fflush(stdout);
}

GpuMemoryDiagnosticsPlacementSession::~GpuMemoryDiagnosticsPlacementSession() {
    gpu_allocation_context = std::move(previous_allocation_context);
    if (impl == nullptr || !impl->enabled) {
        return;
    }
    active_placement_session = previous_session;

    for (const int32_t gpu_num : impl->gpu_nums) {
        const GpuMemorySnapshot end = queryGpuMemorySnapshot(gpu_num);
        const auto start_it = impl->start_by_gpu.find(gpu_num);
        if (!end.available || start_it == impl->start_by_gpu.end() || !start_it->second.available) {
            continue;
        }
        const GpuMemorySnapshot& start = start_it->second;
        const int64_t net_allocated = static_cast<int64_t>(start.free_bytes) - static_cast<int64_t>(end.free_bytes);
        const auto held_it = impl->census_held_by_gpu.find(gpu_num);
        const uint64_t tensor_held = held_it == impl->census_held_by_gpu.end() ? 0 : held_it->second;
        std::printf("INFO Thor GPU allocation census total: context=\"%s\" gpu=%d tensors_held=%s net_allocated=%s "
                    "not_tensors=%lld\n",
                    escapedDetail(impl->context).c_str(),
                    gpu_num,
                    formatGpuMemoryBytes(tensor_held).c_str(),
                    formatGpuMemoryBytes(net_allocated > 0 ? static_cast<uint64_t>(net_allocated) : 0).c_str(),
                    static_cast<long long>(net_allocated - static_cast<int64_t>(tensor_held)));
        // Some of what is not tensors: library handles and streams this placement created (process-wide counts).
        const Stream::LibraryHandleCounts handles = Stream::libraryHandleCounts();
        std::printf("INFO Thor GPU allocation census handles: context=\"%s\" streams_created=%llu cudnn_handles=%+d "
                    "cublas_handles=%+d cublaslt_handles=%+d (now %d / %d / %d)\n",
                    escapedDetail(impl->context).c_str(),
                    static_cast<unsigned long long>(handles.streamsCreated - impl->handles_at_start.streamsCreated),
                    handles.cudnnHandles - impl->handles_at_start.cudnnHandles,
                    handles.cublasHandles - impl->handles_at_start.cublasHandles,
                    handles.cublasLtHandles - impl->handles_at_start.cublasLtHandles,
                    handles.cudnnHandles,
                    handles.cublasHandles,
                    handles.cublasLtHandles);
        // More of what is not tensors: the local memory the driver reserves for every resident thread at the
        // per-thread stack size, which grows when a kernel needs a deeper stack.
        const uint64_t stack_start = impl->stack_limit_at_start[gpu_num];
        const uint64_t stack_end = queryGpuStackLimitBytes(gpu_num);
        const uint64_t resident_threads = gpuResidentThreadCount(gpu_num);
        std::printf("INFO Thor GPU allocation census local memory: context=\"%s\" gpu=%d stack_per_thread=%llu->%llu "
                    "resident_threads=%llu reservation_estimate=%s growth_estimate=%s\n",
                    escapedDetail(impl->context).c_str(),
                    gpu_num,
                    static_cast<unsigned long long>(stack_start),
                    static_cast<unsigned long long>(stack_end),
                    static_cast<unsigned long long>(resident_threads),
                    formatGpuMemoryBytes(stack_end * resident_threads).c_str(),
                    formatGpuMemoryBytes(stack_end > stack_start ? (stack_end - stack_start) * resident_threads : 0)
                        .c_str());
        std::printf("INFO Thor GPU memory placement summary: context=\"%s\" gpu=%d free_start=%s free_end=%s net_allocated_bytes=%lld workspace_request_count=%llu workspace_requested=%s workspace_released=%s workspace_held=%s\n",
                    escapedDetail(impl->context).c_str(),
                    gpu_num,
                    formatGpuMemoryBytes(start.free_bytes).c_str(),
                    formatGpuMemoryBytes(end.free_bytes).c_str(),
                    static_cast<long long>(net_allocated),
                    static_cast<unsigned long long>(impl->workspace_request_count),
                    formatGpuMemoryBytes(impl->workspace_request_bytes_total).c_str(),
                    formatGpuMemoryBytes(impl->workspace_released_bytes_total).c_str(),
                    formatGpuMemoryBytes(impl->workspace_request_bytes_total -
                                         std::min(impl->workspace_released_bytes_total, impl->workspace_request_bytes_total))
                        .c_str());
    }
    // Kernel modules Thor loaded during the placement: the free-memory drop across each load (all GPUs).
    std::printf("INFO Thor GPU allocation census modules: context=\"%s\" thor_module_loads=%llu thor_module_bytes=%lld\n",
                escapedDetail(impl->context).c_str(),
                static_cast<unsigned long long>(impl->module_loads),
                static_cast<long long>(impl->module_bytes));
    {
        // What is held, by label (the role or category an allocation was made under), largest first.
        struct LabelTotal {
            uint64_t count = 0;
            uint64_t bytes = 0;
        };
        std::map<std::string, LabelTotal> by_label;
        for (const auto& [address, allocation] : impl->census_live) {
            (void)address;
            LabelTotal& total = by_label[allocation.label];
            total.count += 1;
            total.bytes += allocation.bytes;
        }
        std::vector<std::pair<std::string, LabelTotal>> labels(by_label.begin(), by_label.end());
        std::sort(labels.begin(), labels.end(), [](const auto& a, const auto& b) {
            return a.second.bytes != b.second.bytes ? a.second.bytes > b.second.bytes : a.first < b.first;
        });
        for (const auto& [label, total] : labels)
            std::printf("INFO Thor GPU allocation census label: context=\"%s\" label=\"%s\" held_count=%llu held=%s\n",
                        escapedDetail(impl->context).c_str(),
                        label.c_str(),
                        static_cast<unsigned long long>(total.count),
                        formatGpuMemoryBytes(total.bytes).c_str());
    }
    {
        // Largest held groups first.
        std::vector<std::pair<std::string, const Impl::CensusGroup*>> groups;
        for (const auto& [name, group] : impl->census_groups)
            groups.emplace_back(name, &group);
        std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
            const uint64_t heldA = a.second->allocated_bytes - a.second->freed_bytes;
            const uint64_t heldB = b.second->allocated_bytes - b.second->freed_bytes;
            return heldA != heldB ? heldA > heldB : a.first < b.first;
        });
        constexpr size_t kPrintedGroups = 40;
        constexpr size_t kTracedGroups = 15;
        for (size_t i = 0; i < groups.size() && i < kPrintedGroups; ++i) {
            const Impl::CensusGroup& group = *groups[i].second;
            std::printf("INFO Thor GPU allocation census: context=\"%s\" group=\"%s\" count=%llu held_count=%llu "
                        "allocated=%s held=%s\n",
                        escapedDetail(impl->context).c_str(),
                        groups[i].first.c_str(),
                        static_cast<unsigned long long>(group.count),
                        static_cast<unsigned long long>(group.count - group.freed_count),
                        formatGpuMemoryBytes(group.allocated_bytes).c_str(),
                        formatGpuMemoryBytes(group.allocated_bytes - group.freed_bytes).c_str());
            if (impl->census_trace && i < kTracedGroups && group.first_frame_count > 0) {
                char** symbols = backtrace_symbols(group.first_frames.data(), group.first_frame_count);
                if (symbols != nullptr) {
                    // Frames 0-1 are the census and Tensor::allocateMemory.
                    for (int f = 2; f < group.first_frame_count; ++f)
                        std::printf("INFO Thor GPU allocation census frame: group=\"%s\" #%d %s\n",
                                    groups[i].first.c_str(),
                                    f - 2,
                                    demangledFrame(symbols[f]).c_str());
                    std::free(symbols);
                }
            }
        }
        if (groups.size() > kPrintedGroups)
            std::printf("INFO Thor GPU allocation census: context=\"%s\" (%zu smaller groups not printed)\n",
                        escapedDetail(impl->context).c_str(),
                        groups.size() - kPrintedGroups);
    }
    for (const auto& [category, stats] : impl->workspace_by_category) {
        std::printf("INFO Thor GPU workspace category summary: context=\"%s\" category=%s count=%llu requested_total=%s max_single=%s released=%s held=%s\n",
                    escapedDetail(impl->context).c_str(),
                    category.c_str(),
                    static_cast<unsigned long long>(stats.count),
                    formatGpuMemoryBytes(stats.total_bytes).c_str(),
                    formatGpuMemoryBytes(stats.max_bytes).c_str(),
                    formatGpuMemoryBytes(stats.released_bytes).c_str(),
                    formatGpuMemoryBytes(stats.total_bytes - std::min(stats.released_bytes, stats.total_bytes)).c_str());
    }
    std::fflush(stdout);
}

void reportGpuWorkspaceAllocationRequest(std::string_view category,
                                         int gpu_num,
                                         uint64_t requested_bytes,
                                         std::string_view detail) {
    if (requested_bytes == 0) {
        return;
    }
    GpuMemoryDiagnosticsPlacementSession* session = active_placement_session;
    const bool enabled = gpuMemoryDiagnosticsEnabled();
    if (session != nullptr && session->impl != nullptr) {
        session->impl->workspace_request_count += 1;
        session->impl->workspace_request_bytes_total += requested_bytes;
        auto& stats = session->impl->workspace_by_category[std::string(category)];
        stats.count += 1;
        stats.total_bytes += requested_bytes;
        stats.max_bytes = std::max(stats.max_bytes, requested_bytes);
    }
    if (!enabled) {
        return;
    }
    const GpuMemorySnapshot snapshot = queryGpuMemorySnapshot(gpu_num);
    if (snapshot.available) {
        std::printf("INFO Thor GPU workspace allocation: category=%.*s gpu=%d requested=%s free_before=%s total=%s detail=\"%s\"\n",
                    static_cast<int>(category.size()),
                    category.data(),
                    gpu_num,
                    formatGpuMemoryBytes(requested_bytes).c_str(),
                    formatGpuMemoryBytes(snapshot.free_bytes).c_str(),
                    formatGpuMemoryBytes(snapshot.total_bytes).c_str(),
                    escapedDetail(detail).c_str());
    } else {
        std::printf("INFO Thor GPU workspace allocation: category=%.*s gpu=%d requested=%s detail=\"%s\"\n",
                    static_cast<int>(category.size()),
                    category.data(),
                    gpu_num,
                    formatGpuMemoryBytes(requested_bytes).c_str(),
                    escapedDetail(detail).c_str());
    }
    std::fflush(stdout);
}

void reportGpuWorkspaceRelease(std::string_view category, int gpu_num, uint64_t released_bytes) noexcept {
    (void)gpu_num;
    if (released_bytes == 0) {
        return;
    }
    GpuMemoryDiagnosticsPlacementSession* session = active_placement_session;
    if (session == nullptr || session->impl == nullptr) {
        return;
    }
    try {
        session->impl->workspace_released_bytes_total += released_bytes;
        session->impl->workspace_by_category[std::string(category)].released_bytes += released_bytes;
    } catch (...) {
        // Diagnostics only; a failed map insertion must not escape a release path.
    }
}

void reportGpuTensorAllocation(int gpu_num,
                               const void* address,
                               uint64_t bytes,
                               std::string_view element_type,
                               const std::vector<uint64_t>& dimensions) noexcept {
    GpuMemoryDiagnosticsPlacementSession* session = active_placement_session;
    if (session == nullptr || session->impl == nullptr || !session->impl->enabled || address == nullptr)
        return;
    try {
        GpuMemoryDiagnosticsPlacementSession::Impl& impl = *session->impl;
        GpuMemoryDiagnosticsPlacementSession::Impl::CensusAllocation allocation;
        allocation.label = censusLabel(gpu_allocation_context);
        allocation.shape = censusShape(element_type, dimensions);
        std::array<void*, 24> frames{};
        int frame_count = 0;
        if (impl.census_trace) {
            frame_count = backtrace(frames.data(), static_cast<int>(frames.size()));
            allocation.site = censusSite(frames.data(), frame_count);
        }
        allocation.group = allocation.label + allocation.shape + allocation.site;
        allocation.bytes = bytes;
        allocation.gpu_num = gpu_num;
        std::lock_guard<std::mutex> lock(impl.census_mutex);
        auto& stats = impl.census_groups[allocation.group];
        if (stats.count == 0 && frame_count > 0) {
            stats.first_frames = frames;
            stats.first_frame_count = frame_count;
        }
        stats.count += 1;
        stats.allocated_bytes += bytes;
        impl.census_held_by_gpu[gpu_num] += bytes;
        impl.census_live[address] = std::move(allocation);
    } catch (...) {
        // Diagnostics only.
    }
}

void relabelGpuTensor(const void* address, std::string_view context) noexcept {
    GpuMemoryDiagnosticsPlacementSession* session = active_placement_session;
    if (session == nullptr || session->impl == nullptr || !session->impl->enabled || address == nullptr)
        return;
    try {
        GpuMemoryDiagnosticsPlacementSession::Impl& impl = *session->impl;
        const std::string label = censusLabel(context);
        std::lock_guard<std::mutex> lock(impl.census_mutex);
        const auto it = impl.census_live.find(address);
        if (it == impl.census_live.end() || it->second.label == label)
            return;
        GpuMemoryDiagnosticsPlacementSession::Impl::CensusAllocation& allocation = it->second;
        auto& from = impl.census_groups[allocation.group];
        const std::string group = label + allocation.shape + allocation.site;
        auto& to = impl.census_groups[group];
        if (to.count == 0) {
            to.first_frames = from.first_frames;
            to.first_frame_count = from.first_frame_count;
        }
        from.count -= 1;
        from.allocated_bytes -= allocation.bytes;
        to.count += 1;
        to.allocated_bytes += allocation.bytes;
        if (from.count == 0)
            impl.census_groups.erase(allocation.group);
        allocation.label = label;
        allocation.group = group;
    } catch (...) {
    }
}

void reportGpuModuleLoad(int64_t free_memory_drop_bytes) noexcept {
    GpuMemoryDiagnosticsPlacementSession* session = active_placement_session;
    if (session == nullptr || session->impl == nullptr || !session->impl->enabled)
        return;
    std::lock_guard<std::mutex> lock(session->impl->census_mutex);
    session->impl->module_loads += 1;
    session->impl->module_bytes += free_memory_drop_bytes;
}

ScopedGpuModuleLoadMeasurement::ScopedGpuModuleLoadMeasurement() noexcept {
    if (active_placement_session == nullptr || active_placement_session->impl == nullptr ||
        !active_placement_session->impl->enabled)
        return;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    measuring = true;
    free_before = static_cast<uint64_t>(free_bytes);
}

ScopedGpuModuleLoadMeasurement::~ScopedGpuModuleLoadMeasurement() {
    if (!measuring)
        return;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    reportGpuModuleLoad(static_cast<int64_t>(free_before) - static_cast<int64_t>(free_bytes));
}

void reportGpuTensorFree(const void* address) noexcept {
    GpuMemoryDiagnosticsPlacementSession* session = active_placement_session;
    if (session == nullptr || session->impl == nullptr || !session->impl->enabled || address == nullptr)
        return;
    try {
        GpuMemoryDiagnosticsPlacementSession::Impl& impl = *session->impl;
        std::lock_guard<std::mutex> lock(impl.census_mutex);
        const auto it = impl.census_live.find(address);
        if (it == impl.census_live.end())
            return;
        auto& stats = impl.census_groups[it->second.group];
        stats.freed_count += 1;
        stats.freed_bytes += it->second.bytes;
        impl.census_held_by_gpu[it->second.gpu_num] -= it->second.bytes;
        impl.census_live.erase(it);
    } catch (...) {
    }
}

}  // namespace ThorImplementation
