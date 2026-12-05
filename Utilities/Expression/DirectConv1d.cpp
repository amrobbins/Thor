#include "Utilities/Expression/DirectConv1d.h"

#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ThorImplementation {
namespace {

void requireGpuTensor(const Tensor& tensor, int device_num, DataType dtype, uint64_t min_elements, const char* what) {
    if (!tensor.isInitialized()) throw std::invalid_argument(std::string("Direct conv1d ") + what + " is not initialized.");
    const TensorPlacement placement = tensor.getPlacement();
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU || placement.getDeviceNum() != device_num)
        throw std::invalid_argument(std::string("Direct conv1d ") + what + " is not on the kernel's GPU.");
    const TensorDescriptor& descriptor = tensor.getDescriptorRef();
    if (descriptor.getDataType() != dtype) throw std::invalid_argument(std::string("Direct conv1d ") + what + " has the wrong dtype.");
    if (descriptor.getTotalNumElements() < min_elements)
        throw std::invalid_argument(std::string("Direct conv1d ") + what + " is smaller than the launch needs.");
}

}  // namespace

// A compiled and loaded module and what the device says of its kernel; unloaded with the last kernel using it.
struct DirectConv1dModule {
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    uint32_t registers_per_thread = 0;
    uint32_t natural_blocks_per_sm = 0;
    uint32_t sm_count = 0;

    DirectConv1dModule() = default;
    DirectConv1dModule(const DirectConv1dModule&) = delete;
    DirectConv1dModule& operator=(const DirectConv1dModule&) = delete;
    ~DirectConv1dModule() {
        if (module != nullptr) {
            try {
                CU_CHECK(cuModuleUnload(module));
            } catch (...) {
            }
        }
    }
};

namespace {

std::atomic<uint64_t> modules_compiled{0};

// Modules by source, GPU, kernel name, tensor inputs and block size. Weak: a module lives while a kernel uses it, so
// equal layers share one compile and a process does not keep modules nobody runs.
std::mutex module_cache_mutex;
std::unordered_map<std::string, std::weak_ptr<const DirectConv1dModule>>& moduleCache() {
    static auto* cache = new std::unordered_map<std::string, std::weak_ptr<const DirectConv1dModule>>();  // never destroyed
    return *cache;
}

std::shared_ptr<const DirectConv1dModule> loadModule(const std::string& source,
                                                     const std::string& kernel_name,
                                                     uint32_t tensor_inputs,
                                                     int device_num,
                                                     uint32_t threads_per_block,
                                                     bool& compiled) {
    std::string key = std::to_string(device_num) + '/' + std::to_string(tensor_inputs) + '/' + std::to_string(threads_per_block) +
                      '/' + kernel_name + '/';
    key += source;
    compiled = false;
    {
        std::lock_guard<std::mutex> lock(module_cache_mutex);
        auto it = moduleCache().find(key);
        if (it != moduleCache().end()) {
            if (std::shared_ptr<const DirectConv1dModule> cached = it->second.lock()) return cached;
        }
    }

    // Compiled outside the lock: other layers' compiles go on meanwhile. Two threads compiling one source at once both
    // compile; the second keeps the first's module.
    auto loaded = std::make_shared<DirectConv1dModule>();
    ScopedGpu scoped(device_num);
    CUDA_CHECK(cudaFree(nullptr));
    // No fast math: the taps are summed in the order the source writes them.
    const EquationSignature sig = FusedEquation::buildSignature(tensor_inputs, device_num, /*use_fast_math=*/false);
    const std::vector<char> ltoir = EquationCompiler::compileToLtoIr(source, kernel_name, sig);
    const std::vector<char> cubin = EquationCompiler::linkToCubin(ltoir, sig);
    {
        // Lazy loading allocates at cuModuleGetFunction, so the census measures both.
        ScopedGpuModuleLoadMeasurement module_load_measurement;
        CU_CHECK(cuModuleLoadData(&loaded->module, cubin.data()));
        CU_CHECK(cuModuleGetFunction(&loaded->function, loaded->module, kernel_name.c_str()));
    }
    int registers = 0;
    CU_CHECK(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, loaded->function));
    loaded->registers_per_thread = static_cast<uint32_t>(registers);
    int blocks_per_sm = 0;
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, loaded->function, static_cast<int>(threads_per_block), 0));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device_num));
    if (blocks_per_sm <= 0 || properties.multiProcessorCount <= 0)
        throw std::runtime_error("Direct conv1d: the occupancy query returned no resident blocks.");
    loaded->natural_blocks_per_sm = static_cast<uint32_t>(blocks_per_sm);
    loaded->sm_count = static_cast<uint32_t>(properties.multiProcessorCount);
    modules_compiled.fetch_add(1, std::memory_order_relaxed);
    compiled = true;

    std::lock_guard<std::mutex> lock(module_cache_mutex);
    auto& cache = moduleCache();
    for (auto it = cache.begin(); it != cache.end();) it = it->second.expired() ? cache.erase(it) : std::next(it);
    std::weak_ptr<const DirectConv1dModule>& slot = cache[key];
    if (std::shared_ptr<const DirectConv1dModule> raced = slot.lock()) return raced;
    std::shared_ptr<const DirectConv1dModule> shared = std::move(loaded);
    slot = shared;
    return shared;
}

// A kernel of source for device_num: its module from the cache, or compiled (NVRTC) and loaded, with how many of its
// blocks the device keeps resident at once.
DirectConv1dKernel compileKernel(const std::string& source,
                                 const std::string& kernel_name,
                                 uint32_t tensor_inputs,
                                 int device_num,
                                 uint32_t threads_per_block = RaggedDirectConv1dForward::kThreadsPerBlock) {
    const auto start = std::chrono::steady_clock::now();
    DirectConv1dKernel kernel;
    kernel.threads_per_block = threads_per_block;
    kernel.module = loadModule(source, kernel_name, tensor_inputs, device_num, threads_per_block, kernel.compiled);
    kernel.function = kernel.module->function;
    kernel.registers_per_thread = kernel.module->registers_per_thread;
    kernel.sm_count = kernel.module->sm_count;
    kernel.natural_blocks_per_sm = kernel.blocks_per_sm = kernel.module->natural_blocks_per_sm;
    kernel.resident_blocks = static_cast<uint64_t>(kernel.blocks_per_sm) * kernel.sm_count;
    kernel.compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return kernel;
}

void unloadKernel(DirectConv1dKernel& kernel) {
    kernel.module.reset();
    kernel.function = nullptr;
}

// Limits the kernel to at most max_blocks_per_sm resident blocks on an SM (0: no limit) by having launches give each
// block dynamic shared memory it does not use, so that fewer blocks fit. The smallest amount that does it, in steps of
// 256 bytes up to the 48 KiB a block may have without opting in. Where no amount a block may have reaches the cap
// (the kernel's own shared memory counts toward the 48 KiB), the largest amount that still fits a block is used.
void capBlocksPerSm(DirectConv1dKernel& kernel, uint32_t max_blocks_per_sm, int device_num) {
    ScopedGpu scoped(device_num);
    constexpr uint32_t kStep = 256;
    constexpr uint32_t kMaxSteps = 48 * 1024 / kStep;
    // Blocks resident on an SM with `steps` of dynamic shared memory; 0 when a block does not fit.
    const auto blocksWith = [&](uint32_t steps) {
        int blocks = 0;
        // Through the driver API table, as CU_CHECK does: libcuda is loaded at run time, not linked.
        if (CudaDriverApi::instance().cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, kernel.function, static_cast<int>(kernel.threads_per_block), static_cast<size_t>(steps) * kStep) != CUDA_SUCCESS)
            return 0U;
        return static_cast<uint32_t>(std::max(blocks, 0));
    };
    // The first of 1 ... kMaxSteps for which reached(blocks) holds; reached must hold from some step on, kMaxSteps at
    // the latest.
    const auto firstStep = [&](const auto& reached) {
        uint32_t low = 0, high = kMaxSteps;
        while (high - low > 1) {
            const uint32_t middle = low + (high - low) / 2;
            if (reached(blocksWith(middle))) {
                high = middle;
            } else {
                low = middle;
            }
        }
        return high;
    };
    uint32_t steps = 0;
    if (max_blocks_per_sm != 0 && max_blocks_per_sm < kernel.natural_blocks_per_sm) {
        steps = kMaxSteps;
        if (blocksWith(steps) <= max_blocks_per_sm) steps = firstStep([&](uint32_t blocks) { return blocks <= max_blocks_per_sm; });
        // Past what a block may have: back to the last amount that fits one.
        if (blocksWith(steps) == 0) steps = firstStep([](uint32_t blocks) { return blocks == 0; }) - 1;
    }
    kernel.dynamic_shared_bytes = steps * kStep;
    kernel.blocks_per_sm = steps == 0 ? kernel.natural_blocks_per_sm : blocksWith(steps);
    kernel.resident_blocks = static_cast<uint64_t>(kernel.blocks_per_sm) * kernel.sm_count;
}

// Microseconds per run of one batch: `runs` enqueued back to back, timed to the synchronize.
double timeBatch(const std::function<void()>& run, Stream& stream, uint32_t runs) {
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < runs; ++i) run();
    stream.synchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / runs;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// The cap by timing. What is timed first on an idle device looks slow (its clocks come up over the first milliseconds
// of work), and a kernel's time drifts by a few percent over tens of milliseconds, so nothing here compares two times
// taken far apart:
//   - warm up until successive batches agree;
//   - time in rounds, each round one batch uncapped and one at every cap, the order turned round every round; a cap
//     is judged by the median over rounds of its time against the uncapped batch of the same round;
//   - the best cap is then timed against uncapped alone, alternating, and stays only if it wins there too.
DirectConv1dTuning tuneCap(DirectConv1dKernel& kernel, int device_num, const std::function<void()>& run, Stream& stream, double min_gain) {
    if (!run) throw std::invalid_argument("Direct conv1d: tuning needs a run to time.");
    if (!(min_gain >= 0.0 && min_gain < 1.0)) throw std::invalid_argument("Direct conv1d: the tuning gain must be in [0, 1).");
    if (stream.getGpuNum() != device_num) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");
    constexpr double kBatchMicroseconds = 1000.0;  // a batch is about this long ...
    constexpr uint32_t kMinRuns = 2, kMaxRuns = 256;  // ... within these runs
    constexpr double kWarmMinMicroseconds = 10000.0, kWarmMaxMicroseconds = 100000.0;
    constexpr int kRounds = 5, kConfirmRounds = 4;

    capBlocksPerSm(kernel, 0, device_num);
    DirectConv1dTuning tuning;
    tuning.natural_blocks_per_sm = kernel.natural_blocks_per_sm;

    // The caps that can be had (shared memory comes in steps), highest first; candidate 0 is uncapped.
    std::vector<uint32_t> candidates = {0};
    for (uint32_t cap = kernel.natural_blocks_per_sm; cap-- > 2;) {
        capBlocksPerSm(kernel, cap, device_num);
        if (kernel.blocks_per_sm == cap) candidates.push_back(cap);
    }
    capBlocksPerSm(kernel, 0, device_num);

    // Warm up, and size the batches from what a run takes once warm.
    run();
    stream.synchronize();
    const auto warm_start = std::chrono::steady_clock::now();
    const auto warmedFor = [&]() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - warm_start).count(); };
    uint32_t runs = kMinRuns;
    double previous = timeBatch(run, stream, runs);
    for (;;) {
        runs = static_cast<uint32_t>(std::clamp(std::ceil(kBatchMicroseconds / std::max(previous, 1.0e-3)), double(kMinRuns), double(kMaxRuns)));
        const double current = timeBatch(run, stream, runs);
        const bool settled = std::fabs(current - previous) <= 0.02 * previous;
        previous = current;
        if ((settled && warmedFor() >= kWarmMinMicroseconds) || warmedFor() >= kWarmMaxMicroseconds) break;
    }
    tuning.natural_microseconds = tuning.microseconds = previous;
    if (candidates.size() == 1) return tuning;

    const auto timeAt = [&](uint32_t cap) {
        capBlocksPerSm(kernel, cap, device_num);
        run();  // the first run of a launch layout is not timed
        return timeBatch(run, stream, runs);
    };
    // times[c][round]
    std::vector<std::vector<double>> times(candidates.size(), std::vector<double>(kRounds, 0.0));
    for (int round = 0; round < kRounds; ++round) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            const size_t c = round % 2 == 0 ? i : candidates.size() - 1 - i;
            times[c][round] = timeAt(candidates[c]);
        }
    }
    tuning.natural_microseconds = tuning.microseconds = median(times[0]);
    size_t best = 0;
    double best_ratio = 1.0;
    for (size_t c = 1; c < candidates.size(); ++c) {
        std::vector<double> ratios(kRounds);
        for (int round = 0; round < kRounds; ++round) ratios[round] = times[c][round] / times[0][round];
        const double ratio = median(ratios);
        if (ratio < best_ratio) {
            best_ratio = ratio;
            best = c;
        }
    }
    if (best != 0 && best_ratio <= 1.0 - min_gain) {
        // Confirm against uncapped alone.
        std::vector<double> ratios(kConfirmRounds);
        for (int round = 0; round < kConfirmRounds; ++round) {
            double capped = 0.0, uncapped = 0.0;
            if (round % 2 == 0) {
                uncapped = timeAt(0);
                capped = timeAt(candidates[best]);
            } else {
                capped = timeAt(candidates[best]);
                uncapped = timeAt(0);
            }
            ratios[round] = capped / uncapped;
        }
        std::sort(ratios.begin(), ratios.end());
        const double confirmed = ratios[kConfirmRounds / 2];  // the upper of the two middle ones: the cautious side
        if (confirmed <= 1.0 - min_gain) {
            capBlocksPerSm(kernel, candidates[best], device_num);
            tuning.blocks_per_sm = candidates[best];
            tuning.microseconds = tuning.natural_microseconds * confirmed;
            return tuning;
        }
    }
    capBlocksPerSm(kernel, 0, device_num);
    return tuning;
}

// Lanes of `active` values (or batch items), lane_slots threads per lane.
// The most lanes layoutLaunch gives any active count: a lane takes at least active / budget_lanes values.
uint64_t maxLayoutLanes(uint64_t lane_slots, const DirectConv1dKernel& kernel, double resident_grid_multiple) {
    const uint64_t budget_blocks =
        std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(static_cast<double>(kernel.resident_blocks) * resident_grid_multiple)));
    return std::max<uint64_t>(1, budget_blocks * kernel.threads_per_block / lane_slots);
}

DirectConv1dLaunch layoutLaunch(uint64_t active,
                                uint64_t lane_slots,
                                const DirectConv1dKernel& kernel,
                                uint32_t set_min_values_per_lane,
                                double resident_grid_multiple) {
    const uint64_t kThreads = kernel.threads_per_block;
    DirectConv1dLaunch launch;
    if (active == 0) return launch;
    const auto ceilDiv = [](uint64_t a, uint64_t b) { return a / b + (a % b != 0); };
    // One lane per strand slot of the block budget, but lanes no shorter than the minimum.
    const uint64_t budget_blocks =
        std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(static_cast<double>(kernel.resident_blocks) * resident_grid_multiple)));
    const uint64_t budget_lanes = std::max<uint64_t>(1, budget_blocks * kThreads / lane_slots);
    // The minimum: a set one, else the lane length that puts one block on every SM, up to the default floor.
    uint64_t min_values_per_lane = set_min_values_per_lane;
    if (min_values_per_lane == 0) {
        const uint64_t sm_lanes = std::max<uint64_t>(1, static_cast<uint64_t>(kernel.sm_count) * kThreads / lane_slots);
        min_values_per_lane = std::min<uint64_t>(RaggedDirectConv1dForward::kDefaultMinValuesPerLane, ceilDiv(active, sm_lanes));
    }
    const uint64_t values_per_lane = std::max<uint64_t>(min_values_per_lane, ceilDiv(active, budget_lanes));
    if (values_per_lane > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct conv1d: the launch needs more than 2^32 values per lane.");
    launch.values_per_lane = static_cast<uint32_t>(values_per_lane);
    launch.lanes = ceilDiv(active, values_per_lane);
    if (launch.lanes > (1ULL << 62) / lane_slots) throw std::invalid_argument("Direct conv1d: the launch needs too many threads.");
    const uint64_t blocks = ceilDiv(launch.lanes * lane_slots, kThreads);
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("Direct conv1d: the launch needs more than 2^31 blocks.");
    launch.grid_blocks = static_cast<uint32_t>(blocks);
    return launch;
}

void requireGridMultiple(double multiple) {
    if (!(multiple > 0.0) || multiple > 1024.0) throw std::invalid_argument("Direct conv1d: resident grid multiple must be in (0, 1024].");
}

}  // namespace

RaggedDirectConv1dForward::RaggedDirectConv1dForward(const DirectConv1d::RaggedForwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitRaggedForward(spec)),
      device_num_(device_num),
      kernel_(compileKernel(source_.source, source_.kernel_name,
                            static_cast<uint32_t>((spec_.fold ? 2 : 3) + spec_.epilogue.channel_operands.size()), device_num)) {}

void RaggedDirectConv1dForward::run(const Tensor& x,
                                    const Tensor& offsets,
                                    const Tensor& filter,
                                    const std::vector<Tensor>& channel_operands,
                                    Tensor& y,
                                    uint64_t active_values,
                                    uint64_t num_rows,
                                    Stream& stream) const {
    if (spec_.keep_preactivation) throw std::invalid_argument("Direct conv1d: this fold keeps its pre-activation (runKeeping).");
    launch(x, offsets, filter, channel_operands, y, nullptr, active_values, num_rows, stream);
}

void RaggedDirectConv1dForward::runKeeping(const Tensor& x,
                                           const Tensor& offsets,
                                           const std::vector<Tensor>& channel_operands,
                                           Tensor& y,
                                           Tensor& preactivation,
                                           uint64_t active_values,
                                           uint64_t num_rows,
                                           Stream& stream) const {
    if (!spec_.keep_preactivation) throw std::invalid_argument("Direct conv1d: this kernel does not keep a pre-activation.");
    launch(x, offsets, Tensor(), channel_operands, y, &preactivation, active_values, num_rows, stream);
}

RaggedDirectConv1dForward::~RaggedDirectConv1dForward() { unloadKernel(kernel_); }

void RaggedDirectConv1dForward::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void RaggedDirectConv1dForward::setMaxBlocksPerSm(uint32_t blocks) { capBlocksPerSm(kernel_, blocks, device_num_); }

DirectConv1dTuning RaggedDirectConv1dForward::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void RaggedDirectConv1dForward::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

RaggedDirectConv1dForward::Launch RaggedDirectConv1dForward::launchFor(uint64_t active_values) const {
    return layoutLaunch(active_values, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_);
}

void RaggedDirectConv1dForward::launch(const Tensor& x,
                                       const Tensor& offsets,
                                       const Tensor& filter,
                                       const std::vector<Tensor>& channel_operands,
                                       Tensor& y,
                                       Tensor* preactivation,
                                       uint64_t active_values,
                                       uint64_t num_rows,
                                       Stream& stream) const {
    if (active_values == 0) return;
    if (num_rows == 0 || num_rows >= std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct conv1d: active values need 1 ... 2^32 - 2 rows.");
    // A fold's x holds a plane of channels for each tap, and it has no filter.
    const uint64_t planes = spec_.fold ? spec_.kernel_width : 1;
    if (active_values > (1ULL << 62) / (spec_.channels * planes)) throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != spec_.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    const uint64_t active_elements = active_values * spec_.channels;
    requireGpuTensor(x, device_num_, spec_.input_dtype, active_elements * planes, "x");
    requireGpuTensor(y, device_num_, spec_.output_dtype, active_elements, "y");
    requireGpuTensor(offsets, device_num_, spec_.offsets_dtype, num_rows + 1, "offsets");
    if (!spec_.fold) requireGpuTensor(filter, device_num_, spec_.filter_dtype, spec_.channels * spec_.kernel_width, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, spec_.epilogue.channel_operands[i], spec_.channels, "channel operand");
    // Packets are loaded and stored at multiples of their size from the tensor's start.
    if (!x.isAligned(source_.input_packet_bytes) || !y.isAligned(source_.output_packet_bytes))
        throw std::invalid_argument("Direct conv1d: x and y must be aligned to their packet size.");
    if (preactivation != nullptr) {
        requireGpuTensor(*preactivation, device_num_, spec_.output_dtype, active_elements, "pre-activation");
        if (!preactivation->isAligned(source_.output_packet_bytes))
            throw std::invalid_argument("Direct conv1d: the pre-activation must be aligned to its packet size.");
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const Launch launch = launchFor(active_values);

    const void* x_pointer = x.getMemPtr<void>();
    const void* offsets_pointer = offsets.getMemPtr<void>();
    const void* filter_pointer = spec_.fold ? nullptr : filter.getMemPtr<void>();
    void* y_pointer = y.getMemPtr<void>();
    void* z_pointer = preactivation != nullptr ? preactivation->getMemPtr<void>() : nullptr;
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned long long active_argument = active_values;
    unsigned int rows_argument = static_cast<unsigned int>(num_rows);
    unsigned int lane_argument = launch.values_per_lane;

    void* arguments[8 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &offsets_pointer;
    if (!spec_.fold) arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &y_pointer;
    if (spec_.keep_preactivation) arguments[count++] = &z_pointer;
    arguments[count++] = &active_argument;
    arguments[count++] = &rows_argument;
    arguments[count++] = &lane_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, kThreadsPerBlock, 1, 1, kernel_.dynamic_shared_bytes, stream, arguments,
                            nullptr));
}

RaggedDirectConv1dBackward::RaggedDirectConv1dBackward(const DirectConv1d::RaggedBackwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitRaggedBackward(spec)),
      device_num_(device_num),
      kernel_(compileKernel(source_.source, source_.kernel_name,
                            static_cast<uint32_t>(4 + spec_.forward.epilogue.channel_operands.size()), device_num)) {
    if (!source_.finish_source.empty()) {
        try {
            finish_ = compileKernel(source_.finish_source, source_.finish_kernel_name, 1, device_num);
        } catch (...) {
            unloadKernel(kernel_);
            throw;
        }
    }
}

RaggedDirectConv1dBackward::~RaggedDirectConv1dBackward() {
    unloadKernel(kernel_);
    unloadKernel(finish_);
}

void RaggedDirectConv1dBackward::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void RaggedDirectConv1dBackward::setMaxBlocksPerSm(uint32_t blocks) { capBlocksPerSm(kernel_, blocks, device_num_); }

DirectConv1dTuning RaggedDirectConv1dBackward::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void RaggedDirectConv1dBackward::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

RaggedDirectConv1dBackward::Launch RaggedDirectConv1dBackward::launchFor(uint64_t active_values) const {
    return layoutLaunch(active_values, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_);
}

uint64_t RaggedDirectConv1dBackward::sumSets(uint64_t active_values) const {
    if (!spec_.filter_gradient || active_values == 0) return 0;
    const uint64_t lanes = launchFor(active_values).lanes;
    return lanes / source_.lanes_per_sum + (lanes % source_.lanes_per_sum != 0);
}

bool RaggedDirectConv1dBackward::needsFinish(uint64_t active_values) const {
    // A strand's channels are its own: one set of sums has every term of dW and dBias, and the main kernel stores it.
    return sumSets(active_values) > 1;
}

uint64_t RaggedDirectConv1dBackward::scratchElements(uint64_t active_values) const {
    return needsFinish(active_values) ? sumSets(active_values) * source_.scratch_values_per_sum : 0;
}

uint64_t RaggedDirectConv1dBackward::maxScratchElements() const {
    if (!spec_.filter_gradient) return 0;
    const uint64_t lanes = maxLayoutLanes(source_.lane_slots, kernel_, resident_grid_multiple_);
    const uint64_t sets = lanes / source_.lanes_per_sum + (lanes % source_.lanes_per_sum != 0);
    return sets > 1 ? sets * source_.scratch_values_per_sum : 0;
}

void RaggedDirectConv1dBackward::run(const Tensor& x,
                                     const Tensor& dy,
                                     const Tensor& offsets,
                                     const Tensor& filter,
                                     const std::vector<Tensor>& channel_operands,
                                     Tensor& dx,
                                     Tensor& dw,
                                     Tensor& dbias,
                                     Tensor& scratch,
                                     uint64_t active_values,
                                     uint64_t num_rows,
                                     Stream& stream) const {
    if (active_values == 0) return;
    const DirectConv1d::RaggedForwardSpec& forward = spec_.forward;
    if (num_rows == 0 || num_rows >= std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct conv1d: active values need 1 ... 2^32 - 2 rows.");
    if (active_values > (1ULL << 62) / forward.channels) throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != forward.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    const uint64_t active_elements = active_values * forward.channels;
    requireGpuTensor(x, device_num_, forward.input_dtype, active_elements, "x");
    requireGpuTensor(dy, device_num_, forward.output_dtype, active_elements, "dy");
    requireGpuTensor(offsets, device_num_, forward.offsets_dtype, num_rows + 1, "offsets");
    requireGpuTensor(filter, device_num_, forward.filter_dtype, forward.channels * forward.kernel_width, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, forward.epilogue.channel_operands[i], forward.channels, "channel operand");
    if (!x.isAligned(source_.input_packet_bytes) || !dy.isAligned(source_.output_packet_bytes))
        throw std::invalid_argument("Direct conv1d: x and dy must be aligned to their packet size.");
    if (spec_.input_gradient) {
        requireGpuTensor(dx, device_num_, forward.input_dtype, active_elements, "dx");
        if (!dx.isAligned(source_.input_packet_bytes)) throw std::invalid_argument("Direct conv1d: dx must be aligned to its packet size.");
    }
    const Launch launch = launchFor(active_values);
    const uint64_t sets = sumSets(active_values);
    const bool finish_needed = sets > 1;
    if (sets > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: the launch has too many lanes.");
    if (spec_.filter_gradient) {
        requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, forward.channels * forward.kernel_width, "dw");
        if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    }
    if (finish_needed) {
        requireGpuTensor(scratch, device_num_, DataType::FP32, sets * source_.scratch_values_per_sum, "scratch");
        if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const void* x_pointer = x.getMemPtr<void>();
    const void* dy_pointer = dy.getMemPtr<void>();
    const void* offsets_pointer = offsets.getMemPtr<void>();
    const void* filter_pointer = filter.getMemPtr<void>();
    void* dx_pointer = spec_.input_gradient ? dx.getMemPtr<void>() : nullptr;
    void* scratch_pointer = finish_needed ? scratch.getMemPtr<void>() : nullptr;
    void* dw_pointer = spec_.filter_gradient ? dw.getMemPtr<void>() : nullptr;
    void* dbias_pointer = source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr;
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned long long active_argument = active_values;
    unsigned int rows_argument = static_cast<unsigned int>(num_rows);
    unsigned int lane_argument = launch.values_per_lane;

    void* arguments[11 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &dy_pointer;
    arguments[count++] = &offsets_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &dx_pointer;
    arguments[count++] = &scratch_pointer;
    arguments[count++] = &dw_pointer;
    arguments[count++] = &dbias_pointer;
    arguments[count++] = &active_argument;
    arguments[count++] = &rows_argument;
    arguments[count++] = &lane_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, kThreadsPerBlock, 1, 1, kernel_.dynamic_shared_bytes, stream, arguments,
                            nullptr));
    if (!finish_needed) return;

    launchFinish(scratch_pointer, dw_pointer, dbias_pointer, sets, stream);
}

void RaggedDirectConv1dBackward::finish(const Tensor& scratch, Tensor& dw, Tensor& dbias, uint64_t active_values, Stream& stream) const {
    if (!needsFinish(active_values)) throw std::invalid_argument("Direct conv1d: this launch has no finish.");
    const DirectConv1d::RaggedForwardSpec& forward = spec_.forward;
    const uint64_t sets = sumSets(active_values);
    requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, forward.channels * forward.kernel_width, "dw");
    if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    requireGpuTensor(scratch, device_num_, DataType::FP32, sets * source_.scratch_values_per_sum, "scratch");
    if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");
    ScopedGpu scoped(device_num_);
    launchFinish(scratch.getMemPtr<void>(), dw.getMemPtr<void>(), source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr, sets, stream);
}

// One warp per filter tap and per bias: 32 threads each add a run of the sets of sums, then the run sums are added in order.
void RaggedDirectConv1dBackward::launchFinish(const void* scratch_pointer, void* dw_pointer, void* dbias_pointer, uint64_t sets,
                                              Stream& stream) const {
    unsigned int sets_argument = static_cast<unsigned int>(sets);
    void* arguments[] = {&scratch_pointer, &dw_pointer, &dbias_pointer, &sets_argument};
    constexpr uint64_t kRowsPerBlock = kThreadsPerBlock / 32;
    const uint64_t rows = spec_.forward.channels * (spec_.forward.kernel_width + 1ULL);
    const uint32_t blocks = static_cast<uint32_t>(rows / kRowsPerBlock + (rows % kRowsPerBlock != 0));
    CU_CHECK(cuLaunchKernel(finish_.function, blocks, 1, 1, kThreadsPerBlock, 1, 1, 0, stream, arguments, nullptr));
}

RaggedDirectConv1dUnfold::RaggedDirectConv1dUnfold(const DirectConv1d::RaggedUnfoldSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitRaggedUnfold(spec)),
      device_num_(device_num),
      kernel_(compileKernel(source_.source, source_.kernel_name,
                            static_cast<uint32_t>((source_.derivative ? 3 : 2) + spec_.fold.epilogue.channel_operands.size()), device_num)) {
    if (!source_.finish_source.empty()) {
        try {
            finish_ = compileKernel(source_.finish_source, source_.finish_kernel_name, 1, device_num);
        } catch (...) {
            unloadKernel(kernel_);
            throw;
        }
    }
}

RaggedDirectConv1dUnfold::~RaggedDirectConv1dUnfold() {
    unloadKernel(kernel_);
    unloadKernel(finish_);
}

void RaggedDirectConv1dUnfold::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void RaggedDirectConv1dUnfold::setMaxBlocksPerSm(uint32_t blocks) { capBlocksPerSm(kernel_, blocks, device_num_); }

DirectConv1dTuning RaggedDirectConv1dUnfold::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void RaggedDirectConv1dUnfold::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

RaggedDirectConv1dUnfold::Launch RaggedDirectConv1dUnfold::launchFor(uint64_t active_values) const {
    return layoutLaunch(active_values, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_);
}

uint64_t RaggedDirectConv1dUnfold::sumSets(uint64_t active_values) const {
    if (!source_.bias_gradient || active_values == 0) return 0;
    const uint64_t lanes = launchFor(active_values).lanes;
    return lanes / source_.lanes_per_sum + (lanes % source_.lanes_per_sum != 0);
}

bool RaggedDirectConv1dUnfold::needsFinish(uint64_t active_values) const { return sumSets(active_values) > 1; }

uint64_t RaggedDirectConv1dUnfold::scratchElements(uint64_t active_values) const {
    return needsFinish(active_values) ? sumSets(active_values) * source_.scratch_values_per_sum : 0;
}

uint64_t RaggedDirectConv1dUnfold::maxScratchElements() const {
    if (!source_.bias_gradient) return 0;
    const uint64_t lanes = maxLayoutLanes(source_.lane_slots, kernel_, resident_grid_multiple_);
    const uint64_t sets = lanes / source_.lanes_per_sum + (lanes % source_.lanes_per_sum != 0);
    return sets > 1 ? sets * source_.scratch_values_per_sum : 0;
}

void RaggedDirectConv1dUnfold::run(const Tensor& derivative_at,
                                   const Tensor& dy,
                                   const Tensor& offsets,
                                   const std::vector<Tensor>& channel_operands,
                                   Tensor& dp,
                                   Tensor& dbias,
                                   Tensor& scratch,
                                   uint64_t active_values,
                                   uint64_t num_rows,
                                   Stream& stream) const {
    if (active_values == 0) return;
    const DirectConv1d::RaggedForwardSpec& fold = spec_.fold;
    if (num_rows == 0 || num_rows >= std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct conv1d: active values need 1 ... 2^32 - 2 rows.");
    if (active_values > (1ULL << 62) / (fold.channels * fold.kernel_width)) throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != fold.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    const uint64_t active_elements = active_values * fold.channels;
    requireGpuTensor(dy, device_num_, fold.output_dtype, active_elements, "dy");
    requireGpuTensor(offsets, device_num_, fold.offsets_dtype, num_rows + 1, "offsets");
    requireGpuTensor(dp, device_num_, fold.input_dtype, active_elements * fold.kernel_width, "dp");
    if (!dy.isAligned(source_.gradient_packet_bytes) || !dp.isAligned(source_.plane_packet_bytes))
        throw std::invalid_argument("Direct conv1d: dy and dp must be aligned to their packet size.");
    if (source_.derivative) {
        requireGpuTensor(derivative_at, device_num_, fold.output_dtype, active_elements, "what the derivative is taken at");
        if (!derivative_at.isAligned(source_.gradient_packet_bytes))
            throw std::invalid_argument("Direct conv1d: what the derivative is taken at must be aligned to its packet size.");
    }
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, fold.epilogue.channel_operands[i], fold.channels, "channel operand");
    const Launch launch = launchFor(active_values);
    const uint64_t sets = sumSets(active_values);
    const bool finish_needed = sets > 1;
    if (sets > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: the launch has too many lanes.");
    if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, fold.channels, "dbias");
    if (finish_needed) {
        requireGpuTensor(scratch, device_num_, DataType::FP32, sets * source_.scratch_values_per_sum, "scratch");
        if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const void* at_pointer = source_.derivative ? derivative_at.getMemPtr<void>() : nullptr;
    const void* dy_pointer = dy.getMemPtr<void>();
    const void* offsets_pointer = offsets.getMemPtr<void>();
    void* dp_pointer = dp.getMemPtr<void>();
    void* scratch_pointer = finish_needed ? scratch.getMemPtr<void>() : nullptr;
    void* dbias_pointer = source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr;
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned long long active_argument = active_values;
    unsigned int rows_argument = static_cast<unsigned int>(num_rows);
    unsigned int lane_argument = launch.values_per_lane;

    void* arguments[9 + kMaxOperands];
    size_t count = 0;
    if (source_.derivative) arguments[count++] = &at_pointer;
    arguments[count++] = &dy_pointer;
    arguments[count++] = &offsets_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &dp_pointer;
    arguments[count++] = &scratch_pointer;
    arguments[count++] = &dbias_pointer;
    arguments[count++] = &active_argument;
    arguments[count++] = &rows_argument;
    arguments[count++] = &lane_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, kThreadsPerBlock, 1, 1, kernel_.dynamic_shared_bytes, stream, arguments,
                            nullptr));
    if (!finish_needed) return;

    // One warp per channel: 32 threads each add a run of the sets of sums, then the run sums are added in order.
    const void* sums_pointer = scratch_pointer;
    void* no_filter_gradient = nullptr;
    unsigned int sets_argument = static_cast<unsigned int>(sets);
    void* finish_arguments[] = {&sums_pointer, &no_filter_gradient, &dbias_pointer, &sets_argument};
    constexpr uint64_t kRowsPerBlock = kThreadsPerBlock / 32;
    const uint32_t blocks = static_cast<uint32_t>(fold.channels / kRowsPerBlock + (fold.channels % kRowsPerBlock != 0));
    CU_CHECK(cuLaunchKernel(finish_.function, blocks, 1, 1, kThreadsPerBlock, 1, 1, 0, stream, finish_arguments, nullptr));
}

DirectConv1dFilterPlanes::DirectConv1dFilterPlanes(const DirectConv1d::FilterPlanesSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitFilterPlanes(spec)),
      device_num_(device_num),
      kernel_(compileKernel(source_.source, source_.kernel_name, 2, device_num)) {}

DirectConv1dFilterPlanes::~DirectConv1dFilterPlanes() { unloadKernel(kernel_); }

void DirectConv1dFilterPlanes::run(const Tensor& input, Tensor& output, Stream& stream) const {
    requireGpuTensor(input, device_num_, spec_.input_dtype, source_.elements, "filter");
    requireGpuTensor(output, device_num_, spec_.output_dtype, source_.elements, "filter");
    if (input.getMemPtr<void>() == output.getMemPtr<void>()) throw std::invalid_argument("Direct conv1d: the filter cannot be permuted in place.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");
    const void* input_pointer = input.getMemPtr<void>();
    void* output_pointer = output.getMemPtr<void>();
    void* arguments[] = {&input_pointer, &output_pointer};
    const uint64_t blocks = source_.elements / kThreadsPerBlock + (source_.elements % kThreadsPerBlock != 0);
    if (blocks > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: the filter has too many elements.");
    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, static_cast<uint32_t>(blocks), 1, 1, kThreadsPerBlock, 1, 1, 0, stream, arguments, nullptr));
}

DenseDirectConv1dForward::DenseDirectConv1dForward(const DirectConv1d::DenseForwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitDenseForward(spec)),
      device_num_(device_num),
      kernel_(compileKernel(source_.source, source_.kernel_name, static_cast<uint32_t>(2 + spec_.epilogue.channel_operands.size()),
                            device_num)) {}

DenseDirectConv1dForward::~DenseDirectConv1dForward() { unloadKernel(kernel_); }

void DenseDirectConv1dForward::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void DenseDirectConv1dForward::setMaxBlocksPerSm(uint32_t blocks) { capBlocksPerSm(kernel_, blocks, device_num_); }

DirectConv1dTuning DenseDirectConv1dForward::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void DenseDirectConv1dForward::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

DenseDirectConv1dForward::Launch DenseDirectConv1dForward::launchFor(uint64_t active_rows) const {
    return layoutLaunch(active_rows, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_);
}

void DenseDirectConv1dForward::run(const Tensor& x,
                                   const Tensor& filter,
                                   const std::vector<Tensor>& channel_operands,
                                   Tensor& y,
                                   uint64_t active_rows,
                                   Stream& stream) const {
    if (active_rows == 0) return;
    if (active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: too many batch items.");
    if (active_rows > (1ULL << 62) / (std::max(spec_.channels, source_.input_channels) * std::max(spec_.input_width, spec_.output_width)))
        throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != spec_.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    requireGpuTensor(x, device_num_, spec_.input_dtype, active_rows * source_.input_channels * spec_.input_width, "x");
    requireGpuTensor(y, device_num_, spec_.output_dtype, active_rows * spec_.channels * spec_.output_width, "y");
    requireGpuTensor(filter, device_num_, spec_.filter_dtype, spec_.channels * spec_.channels_per_group * spec_.kernel_width, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, spec_.epilogue.channel_operands[i], spec_.channels, "channel operand");
    // Packets are loaded and stored at multiples of their size from the tensor's start.
    if (!x.isAligned(source_.input_packet_bytes) || !y.isAligned(source_.output_packet_bytes))
        throw std::invalid_argument("Direct conv1d: x and y must be aligned to their packet size.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const Launch launch = launchFor(active_rows);

    const void* x_pointer = x.getMemPtr<void>();
    const void* filter_pointer = filter.getMemPtr<void>();
    void* y_pointer = y.getMemPtr<void>();
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned int rows_argument = static_cast<unsigned int>(active_rows);
    unsigned int lane_argument = launch.values_per_lane;

    void* arguments[5 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &y_pointer;
    arguments[count++] = &rows_argument;
    arguments[count++] = &lane_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, kThreadsPerBlock, 1, 1, kernel_.dynamic_shared_bytes, stream, arguments,
                            nullptr));
}

DenseDirectConv1dBackward::DenseDirectConv1dBackward(const DirectConv1d::DenseBackwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitDenseBackward(spec)),
      device_num_(device_num),
      kernel_(compileKernel(source_.source, source_.kernel_name,
                            static_cast<uint32_t>(3 + spec_.forward.epilogue.channel_operands.size()), device_num,
                            source_.threads_per_block)) {
    if (!source_.finish_source.empty()) {
        try {
            finish_ = compileKernel(source_.finish_source, source_.finish_kernel_name, 1, device_num);
        } catch (...) {
            unloadKernel(kernel_);
            throw;
        }
    }
}

DenseDirectConv1dBackward::~DenseDirectConv1dBackward() {
    unloadKernel(kernel_);
    unloadKernel(finish_);
}

void DenseDirectConv1dBackward::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void DenseDirectConv1dBackward::setMaxBlocksPerSm(uint32_t blocks) { capBlocksPerSm(kernel_, blocks, device_num_); }

DirectConv1dTuning DenseDirectConv1dBackward::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void DenseDirectConv1dBackward::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

DenseDirectConv1dBackward::Launch DenseDirectConv1dBackward::launchFor(uint64_t active_rows) const {
    return layoutLaunch(active_rows, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_);
}

bool DenseDirectConv1dBackward::needsFinish(uint64_t active_rows) const {
    if (!spec_.filter_gradient || active_rows == 0) return false;
    return !(source_.one_lane_finishes && launchFor(active_rows).lanes == 1);
}

uint64_t DenseDirectConv1dBackward::scratchElements(uint64_t active_rows) const {
    return needsFinish(active_rows) ? launchFor(active_rows).lanes * source_.scratch_values_per_lane : 0;
}

uint64_t DenseDirectConv1dBackward::maxScratchElements() const {
    if (!spec_.filter_gradient) return 0;
    return maxLayoutLanes(source_.lane_slots, kernel_, resident_grid_multiple_) * source_.scratch_values_per_lane;
}

void DenseDirectConv1dBackward::run(const Tensor& x,
                                    const Tensor& dy,
                                    const Tensor& filter,
                                    const std::vector<Tensor>& channel_operands,
                                    Tensor& dx,
                                    Tensor& dw,
                                    Tensor& dbias,
                                    Tensor& scratch,
                                    uint64_t active_rows,
                                    Stream& stream) const {
    if (active_rows == 0) return;
    const DirectConv1d::DenseForwardSpec& forward = spec_.forward;
    if (active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: too many batch items.");
    if (active_rows > (1ULL << 62) / (std::max(forward.channels, source_.input_channels) * std::max(forward.input_width, forward.output_width)))
        throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != forward.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    const uint64_t in_elements = active_rows * source_.input_channels * forward.input_width;
    const uint64_t filter_elements = forward.channels * source_.filter_taps;  // [C_out, C_in / groups, R]
    const uint64_t out_elements = active_rows * forward.channels * forward.output_width;
    requireGpuTensor(x, device_num_, forward.input_dtype, in_elements, "x");
    requireGpuTensor(dy, device_num_, forward.output_dtype, out_elements, "dy");
    requireGpuTensor(filter, device_num_, forward.filter_dtype, filter_elements, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, forward.epilogue.channel_operands[i], forward.channels, "channel operand");
    if (!x.isAligned(source_.input_packet_bytes) || !dy.isAligned(source_.output_packet_bytes))
        throw std::invalid_argument("Direct conv1d: x and dy must be aligned to their packet size.");
    if (spec_.input_gradient) {
        requireGpuTensor(dx, device_num_, forward.input_dtype, in_elements, "dx");
        if (!dx.isAligned(source_.input_packet_bytes)) throw std::invalid_argument("Direct conv1d: dx must be aligned to its packet size.");
    }
    const Launch launch = launchFor(active_rows);
    // One lane of single-segment rows: the main kernel stores dW and dBias itself.
    const bool finish_needed = spec_.filter_gradient && !(source_.one_lane_finishes && launch.lanes == 1);
    if (spec_.filter_gradient) {
        requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, filter_elements, "dw");
        if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    }
    if (finish_needed) {
        requireGpuTensor(scratch, device_num_, DataType::FP32, launch.lanes * source_.scratch_values_per_lane, "scratch");
        if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const void* x_pointer = x.getMemPtr<void>();
    const void* dy_pointer = dy.getMemPtr<void>();
    const void* filter_pointer = filter.getMemPtr<void>();
    void* dx_pointer = spec_.input_gradient ? dx.getMemPtr<void>() : nullptr;
    void* scratch_pointer = finish_needed ? scratch.getMemPtr<void>() : nullptr;
    void* dw_pointer = spec_.filter_gradient ? dw.getMemPtr<void>() : nullptr;
    void* dbias_pointer = source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr;
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned int rows_argument = static_cast<unsigned int>(active_rows);
    unsigned int lane_argument = launch.values_per_lane;

    void* arguments[9 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &dy_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &dx_pointer;
    arguments[count++] = &scratch_pointer;
    arguments[count++] = &dw_pointer;
    arguments[count++] = &dbias_pointer;
    arguments[count++] = &rows_argument;
    arguments[count++] = &lane_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, source_.threads_per_block, 1, 1, kernel_.dynamic_shared_bytes, stream,
                            arguments, nullptr));
    if (finish_needed) launchFinish(scratch_pointer, dw_pointer, dbias_pointer, launch.lanes, stream);
}

void DenseDirectConv1dBackward::finish(const Tensor& scratch, Tensor& dw, Tensor& dbias, uint64_t active_rows, Stream& stream) const {
    if (!needsFinish(active_rows)) throw std::invalid_argument("Direct conv1d: this launch has no finish.");
    const DirectConv1d::DenseForwardSpec& forward = spec_.forward;
    const Launch launch = launchFor(active_rows);
    requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, forward.channels * source_.filter_taps, "dw");
    if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    requireGpuTensor(scratch, device_num_, DataType::FP32, launch.lanes * source_.scratch_values_per_lane, "scratch");
    if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");
    ScopedGpu scoped(device_num_);
    launchFinish(scratch.getMemPtr<void>(), dw.getMemPtr<void>(), source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr, launch.lanes,
                 stream);
}

// One warp per filter tap and per bias: 32 threads each add a run of the tap's sums, then the run sums are added in
// order. The caller has made the device current.
void DenseDirectConv1dBackward::launchFinish(const void* scratch_pointer, void* dw_pointer, void* dbias_pointer, uint64_t lanes,
                                             Stream& stream) const {
    unsigned int lanes_argument = static_cast<unsigned int>(lanes);
    void* arguments[] = {&scratch_pointer, &dw_pointer, &dbias_pointer, &lanes_argument};
    constexpr uint64_t kRowsPerBlock = kThreadsPerBlock / 32;
    const uint64_t rows = spec_.forward.channels * (source_.filter_taps + 1ULL);
    const uint32_t blocks = static_cast<uint32_t>(rows / kRowsPerBlock + (rows % kRowsPerBlock != 0));
    CU_CHECK(cuLaunchKernel(finish_.function, blocks, 1, 1, kThreadsPerBlock, 1, 1, 0, stream, arguments, nullptr));
}

uint64_t directConv1dModulesCompiled() { return modules_compiled.load(std::memory_order_relaxed); }

}  // namespace ThorImplementation
