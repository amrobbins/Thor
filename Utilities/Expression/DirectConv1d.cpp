#include "Utilities/Expression/DirectConv1d.h"

#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/CudaDriver/LoadedCudaModule.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <set>
#include <sched.h>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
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

uint64_t dtypeBytes(DataType dtype) { return TensorDescriptor::getArraySizeInBytes(1, dtype); }

// A span of `dtype` elements on the kernel's GPU, at least min_elements long and aligned to alignment_bytes: of a
// tensor of that dtype, or of raw bytes (a UINT8 tensor: a stage's scratch), the span then counted in bytes.
void requireGpuSpan(const TensorSpan& span, int device_num, DataType dtype, uint64_t element_bytes, uint64_t min_elements,
                    uint64_t alignment_bytes, const char* what) {
    if (!span.isInitialized()) throw std::invalid_argument(std::string("Direct conv1d ") + what + " is not initialized.");
    const TensorPlacement placement = span.getPlacement();
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU || placement.getDeviceNum() != device_num)
        throw std::invalid_argument(std::string("Direct conv1d ") + what + " is not on the kernel's GPU.");
    span.validate(std::string("Direct conv1d ") + what);
    if (span.getDataType() == dtype) {
        if (span.count < min_elements) throw std::invalid_argument(std::string("Direct conv1d ") + what + " is smaller than the launch needs.");
    } else if (span.getDataType() == DataType::UINT8) {
        if (min_elements > std::numeric_limits<uint64_t>::max() / element_bytes || span.count < min_elements * element_bytes)
            throw std::invalid_argument(std::string("Direct conv1d ") + what + " is smaller than the launch needs.");
    } else {
        throw std::invalid_argument(std::string("Direct conv1d ") + what + " has the wrong dtype.");
    }
    if (alignment_bytes > 1 && (reinterpret_cast<uintptr_t>(span.address()) & static_cast<uintptr_t>(alignment_bytes - 1)) != 0)
        throw std::invalid_argument(std::string("Direct conv1d ") + what + " is not aligned to its packet size.");
}

}  // namespace

// A compiled and loaded module and what the device says of its kernel; unloaded with the last kernel using it.
struct DirectConv1dModule {
    LoadedCudaModule module;
    CUfunction function = nullptr;
    uint32_t registers_per_thread = 0;
    uint32_t untrimmed_registers_per_thread = 0;  // before a register trim; 0: not trimmed
    uint32_t local_bytes_per_thread = 0;
    uint32_t natural_blocks_per_sm = 0;
    uint32_t sm_count = 0;

    DirectConv1dModule() = default;
    DirectConv1dModule(const DirectConv1dModule&) = delete;
    DirectConv1dModule& operator=(const DirectConv1dModule&) = delete;
};

namespace {

// A kernel no block of which fits on an SM at the block size asked (its registers or shared memory are too many).
struct NoResidentBlocks : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::atomic<uint64_t> modules_compiled{0};

// 0: the environment's; else 1 + what a test set.
std::atomic<uint32_t> register_trim_for_tests{0};

// Modules by source, GPU, kernel name, tensor inputs and block size. Weak: a module lives while a kernel uses it, so
// equal layers share one compile and a process does not keep modules nobody runs.
std::mutex module_cache_mutex;
std::unordered_map<std::string, std::weak_ptr<const DirectConv1dModule>>& moduleCache() {
    static auto* cache = new std::unordered_map<std::string, std::weak_ptr<const DirectConv1dModule>>();  // never destroyed
    return *cache;
}

// THOR_DIRECT_CONV1D_KERNEL_DUMP=<directory>: every kernel this file compiles is written there as it is loaded, its
// device code (<kernel>.<hash of what it was compiled from>.cubin, which cuobjdump -sass lists) beside its source
// (.cu) and what the device holds of it (.occupancy: registers a thread, blocks an SM, SMs, threads a block).
// benchmarks/conv1d_kernel_sass.py turns the directory into SASS listings and a summary. For reading what the compiler
// made of a kernel; nothing else reads the files.
// The files' path without its suffix, with the directory made; empty when the variable is not set.
std::string kernelDumpStem(const std::string& kernel_name, const std::string& key) {
    const char* directory = std::getenv("THOR_DIRECT_CONV1D_KERNEL_DUMP");
    if (directory == nullptr || directory[0] == '\0') return {};
    std::filesystem::create_directories(directory);
    char hash[17];
    std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(std::hash<std::string>{}(key)));
    return (std::filesystem::path(directory) / (kernel_name + "." + hash)).string();
}

void writeKernelDump(const std::string& path, const char* data, size_t bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(data, static_cast<std::streamsize>(bytes));
    file.close();
    if (!file) throw std::runtime_error("Direct conv1d: could not write " + path + " (THOR_DIRECT_CONV1D_KERNEL_DUMP).");
}

void dumpKernel(const std::string& kernel_name, const std::string& key, const std::string& source, const std::vector<char>& cubin) {
    const std::string stem = kernelDumpStem(kernel_name, key);
    if (stem.empty()) return;
    writeKernelDump(stem + ".cubin", cubin.data(), cubin.size());
    writeKernelDump(stem + ".cu", source.data(), source.size());
}

// more: further key=value lines (a register trim's, below).
void dumpOccupancy(const std::string& kernel_name,
                   const std::string& key,
                   int registers,
                   int blocks_per_sm,
                   int sm_count,
                   uint32_t threads_per_block,
                   const std::string& more = {}) {
    const std::string stem = kernelDumpStem(kernel_name, key);
    if (stem.empty()) return;
    const std::string text = "registers=" + std::to_string(registers) + "\nblocks_per_sm=" + std::to_string(blocks_per_sm) +
                             "\nsm_count=" + std::to_string(sm_count) + "\nthreads_per_block=" + std::to_string(threads_per_block) + "\n" +
                             more;
    writeKernelDump(stem + ".occupancy", text.data(), text.size());
}

// A cubin loaded, with what the device says of its kernel in blocks of threads_per_block: the module, and the blocks of
// it an SM holds (0 or less: none fits).
std::shared_ptr<DirectConv1dModule> loadedModule(const std::vector<char>& cubin,
                                                 const std::string& kernel_name,
                                                 int device_num,
                                                 uint32_t threads_per_block,
                                                 int& blocks_per_sm) {
    auto loaded = std::make_shared<DirectConv1dModule>();
    {
        // Lazy loading allocates at cuModuleGetFunction, so the census measures both.
        ScopedGpuModuleLoadMeasurement module_load_measurement;
        loaded->module = LoadedCudaModule::load(cubin, device_num);
        loaded->function = loaded->module.function(kernel_name.c_str());
    }
    int registers = 0;
    CU_CHECK(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, loaded->function));
    loaded->registers_per_thread = static_cast<uint32_t>(registers);
    int local_bytes = 0;
    CU_CHECK(cuFuncGetAttribute(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, loaded->function));
    loaded->local_bytes_per_thread = static_cast<uint32_t>(local_bytes);
    blocks_per_sm = 0;
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, loaded->function, static_cast<int>(threads_per_block), 0));
    return loaded;
}

std::shared_ptr<const DirectConv1dModule> loadModule(const std::string& source,
                                                     const std::string& kernel_name,
                                                     uint32_t tensor_inputs,
                                                     int device_num,
                                                     uint32_t threads_per_block,
                                                     bool register_trim,
                                                     uint32_t max_registers,
                                                     bool& compiled) {
    // The register trim is part of what a module is: a kernel compiled with it does not get the module of one compiled
    // without, and a process that changes the setting does not get the other's.
    const uint32_t trim = register_trim ? directConvRegisterTrim() : 0;
    std::string key = std::to_string(device_num) + '/' + std::to_string(tensor_inputs) + '/' + std::to_string(threads_per_block) +
                      '/' + kernel_name + '/';
    if (trim != 0) key += "trim " + std::to_string(trim) + '/';
    if (max_registers != 0) key += "most " + std::to_string(max_registers) + " registers/";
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
    ScopedGpu scoped(device_num);
    CUDA_CHECK(cudaFree(nullptr));
    // No fast math: the taps are summed in the order the source writes them.
    const EquationSignature sig = FusedEquation::buildSignature(tensor_inputs, device_num, /*use_fast_math=*/false);
    const std::vector<char> ltoir = EquationCompiler::compileToLtoIr(source, kernel_name, sig);
    const std::vector<char> cubin = EquationCompiler::linkToCubin(ltoir, sig, max_registers);
    dumpKernel(kernel_name, key, source, cubin);
    int blocks_per_sm = 0;
    std::shared_ptr<DirectConv1dModule> loaded = loadedModule(cubin, kernel_name, device_num, threads_per_block, blocks_per_sm);
    // What the source compiled to, whatever a trim makes of it below.
    const int registers = static_cast<int>(loaded->registers_per_thread);
    const int untrimmed_blocks_per_sm = blocks_per_sm;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device_num));

    // The register trim (DirectConv1d.h): a second link with the registers of the step below as the most, for a kernel
    // within reach of one, kept where the device holds more blocks of it and it took no stack to speak of. The first
    // module's dump says what the model made of it and what the second came to, and a kept second module is dumped
    // beside it, under a name of its own.
    std::string trim_lines;
    if (trim != 0 && blocks_per_sm > 0) {
        const DirectConvRegisterFile file{static_cast<uint32_t>(properties.regsPerMultiprocessor),
                                          static_cast<uint32_t>(properties.warpSize)};
        // The most blocks of this size an SM holds whatever a kernel's registers: the device's most blocks, or what
        // its threads allow where that is fewer. A kernel at it gains nothing from fewer registers.
        const uint32_t warp = static_cast<uint32_t>(properties.warpSize);
        const uint32_t block_threads = warp == 0 ? 0 : (threads_per_block + warp - 1U) / warp * warp;
        uint32_t block_limit = block_threads == 0 ? 0 : static_cast<uint32_t>(properties.maxThreadsPerMultiProcessor) / block_threads;
        if (const uint32_t most = static_cast<uint32_t>(properties.maxBlocksPerMultiProcessor); most != 0 && (block_limit == 0 || most < block_limit))
            block_limit = most;
        trim_lines = "model_blocks_per_sm=" +
                     std::to_string(directConvBlocksByRegisters(file, loaded->registers_per_thread, threads_per_block)) +
                     "\nblock_limit=" + std::to_string(block_limit) + "\n";
        const uint32_t cap = directConvRegisterTrimTarget(file, loaded->registers_per_thread, threads_per_block,
                                                          static_cast<uint32_t>(blocks_per_sm), block_limit, trim);
        if (cap != 0) {
            trim_lines += "trim_cap=" + std::to_string(cap) + "\n";
            try {
                const std::vector<char> capped_cubin = EquationCompiler::linkToCubin(ltoir, sig, cap);
                int capped_blocks_per_sm = 0;
                std::shared_ptr<DirectConv1dModule> capped =
                    loadedModule(capped_cubin, kernel_name, device_num, threads_per_block, capped_blocks_per_sm);
                const bool kept = directConvRegisterTrimKeeps(blocks_per_sm, capped_blocks_per_sm, loaded->local_bytes_per_thread,
                                                              capped->local_bytes_per_thread);
                trim_lines += "trim_registers=" + std::to_string(capped->registers_per_thread) +
                              "\ntrim_blocks_per_sm=" + std::to_string(capped_blocks_per_sm) +
                              "\ntrim_local_bytes=" + std::to_string(capped->local_bytes_per_thread) + "\ntrim_kept=" + (kept ? "1" : "0") +
                              "\n";
                if (kept) {
                    const std::string capped_key = key + "/most " + std::to_string(cap) + " registers";
                    dumpKernel(kernel_name, capped_key, source, capped_cubin);
                    dumpOccupancy(kernel_name, capped_key, static_cast<int>(capped->registers_per_thread), capped_blocks_per_sm,
                                  properties.multiProcessorCount, threads_per_block,
                                  "trimmed_from_registers=" + std::to_string(registers) + "\ntrimmed_from_blocks_per_sm=" +
                                      std::to_string(untrimmed_blocks_per_sm) + "\n");
                    capped->untrimmed_registers_per_thread = loaded->registers_per_thread;
                    loaded = std::move(capped);
                    blocks_per_sm = capped_blocks_per_sm;
                }
            } catch (const std::exception&) {
                // A link that does not fit the kernel in so few registers: the first module stays.
                trim_lines += "trim_failed=1\n";
            }
        }
    }
    dumpOccupancy(kernel_name, key, registers, untrimmed_blocks_per_sm, properties.multiProcessorCount, threads_per_block, trim_lines);
    if (blocks_per_sm <= 0 || properties.multiProcessorCount <= 0)
        throw NoResidentBlocks("Direct conv1d: the occupancy query returned no resident blocks (" + std::to_string(registers) +
                               " registers a thread, blocks of " + std::to_string(threads_per_block) + ").");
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
                                 uint32_t threads_per_block = RaggedDirectConv1dForward::kThreadsPerBlock,
                                 bool register_trim = false,
                                 uint32_t max_registers = 0) {
    const auto start = std::chrono::steady_clock::now();
    DirectConv1dKernel kernel;
    kernel.threads_per_block = threads_per_block;
    kernel.module = loadModule(source, kernel_name, tensor_inputs, device_num, threads_per_block, register_trim, max_registers, kernel.compiled);
    kernel.function = kernel.module->function;
    kernel.registers_per_thread = kernel.module->registers_per_thread;
    kernel.untrimmed_registers_per_thread = kernel.module->untrimmed_registers_per_thread;
    kernel.local_bytes_per_thread = kernel.module->local_bytes_per_thread;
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

// The kernel in blocks of `threads` threads, for a kernel whose threads find their work from blockIdx * blockDim +
// threadIdx alone: the blocks of that size an SM holds, by the driver, and no cap (capBlocksPerSm) from the size
// before. A size no block of fits leaves the kernel as it was and returns false.
bool setKernelThreadsPerBlock(DirectConv1dKernel& kernel, uint32_t threads, int device_num) {
    ScopedGpu scoped(device_num);
    int blocks = 0;
    if (CudaDriverApi::instance().cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel.function, static_cast<int>(threads), 0) !=
            CUDA_SUCCESS ||
        blocks <= 0)
        return false;
    kernel.dynamic_shared_bytes = 0;  // a cap was for the size before
    kernel.threads_per_block = threads;
    kernel.natural_blocks_per_sm = kernel.blocks_per_sm = static_cast<uint32_t>(blocks);
    kernel.resident_blocks = static_cast<uint64_t>(kernel.blocks_per_sm) * kernel.sm_count;
    return true;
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
                                double resident_grid_multiple,
                                uint32_t default_min_values_per_lane = RaggedDirectConv1dForward::kDefaultMinValuesPerLane) {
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
        min_values_per_lane = std::min<uint64_t>(default_min_values_per_lane, ceilDiv(active, sm_lanes));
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

// The most lanes a wide filter gradient's blocks hold: 8, so that a warp's 32 threads are one lane's strands, adjacent
// channels of one chunk, and its loads are contiguous. Measured on an RTX 5090 (zip 1915) with up to 256: 768 channels
// in BF16 took 41.6 us at 65 taps (32 lanes, a warp over 4 of them) and 38.5 at 128 taps (16 lanes, a warp over 2),
// twice the multiply-adds in less time: the kernel is bound by the cache lines its loads touch. 8 is not measured.
constexpr uint64_t kWideGradientLanes = 8;

// The lane length a wide kernel's launch prefers where the values allow it: two of its passes of values_per_step values
// (what a lane has left after its passes goes one value at a time, every tap a load). The usual floor at one value a pass.
uint32_t wideMinValuesPerLane(uint32_t values_per_step) {
    return values_per_step > 1 ? 2 * values_per_step : RaggedDirectConv1dForward::kDefaultMinValuesPerLane;
}

// Walk taps': as the wide kernels', and under a dilation a pass for each of the lane's runs.
uint32_t walkMinValuesPerLane(uint32_t values_per_step, uint32_t dilation) {
    const uint64_t passes = std::min<uint64_t>(static_cast<uint64_t>(values_per_step) * dilation, std::numeric_limits<uint32_t>::max());
    return std::max(wideMinValuesPerLane(values_per_step), static_cast<uint32_t>(passes));
}

uint32_t minValuesPerLane(const DirectConv1d::RaggedForwardSpec& spec, uint32_t values_per_step) {
    if (spec.taps == DirectConv1d::Taps::WALK) return walkMinValuesPerLane(values_per_step, spec.dilation);
    return DirectConv1d::isWide(spec) ? wideMinValuesPerLane(values_per_step) : RaggedDirectConv1dForward::kDefaultMinValuesPerLane;
}

// A kernel that walks (the dense channels-last forward and what is made of its passes): trimmed to a register step it is
// within reach of, and where an SM holds one block of kThreadsPerBlock of it, in blocks of kSmallBlockThreads. Its
// strands find their work from their number in the launch alone.
DirectConv1dKernel compileWalk(const std::string& source, const std::string& kernel_name, uint32_t tensor_inputs, int device_num) {
    DirectConv1dKernel kernel =
        compileKernel(source, kernel_name, tensor_inputs, device_num, RaggedDirectConv1dForward::kThreadsPerBlock, /*register_trim=*/true);
    if (kernel.natural_blocks_per_sm == 1) (void)setKernelThreadsPerBlock(kernel, ChannelsLastDirectConv1dForward::kSmallBlockThreads, device_num);
    return kernel;
}

DirectConv1dKernel compileRaggedForward(const DirectConv1d::RaggedForwardSpec& spec,
                                        const DirectConv1d::RaggedForwardSource& source,
                                        uint32_t tensor_inputs,
                                        int device_num) {
    if (spec.taps == DirectConv1d::Taps::WALK) return compileWalk(source.source, source.kernel_name, tensor_inputs, device_num);
    return compileKernel(source.source, source.kernel_name, tensor_inputs, device_num);
}

void requireGridMultiple(double multiple) {
    if (!(multiple > 0.0) || multiple > 1024.0) throw std::invalid_argument("Direct conv1d: resident grid multiple must be in (0, 1024].");
}

// A wide depthwise filter [C, 1, R] by tap, in FP32: [R, C], what the wide kernels read (DirectConv1d::isWide).
DirectConv1dKernel compileByTap(DataType filter_dtype, uint64_t channels, uint32_t kernel_width, int device_num) {
    DirectConv1d::FilterPlanesSpec spec;
    spec.input_dtype = filter_dtype;
    spec.output_dtype = DataType::FP32;
    spec.input_channels = 1;
    spec.output_channels = channels;
    spec.kernel_width = kernel_width;
    const DirectConv1d::FilterPlanesSource source = DirectConv1d::emitFilterPlanes(spec);
    return compileKernel(source.source, source.kernel_name, 2, device_num);
}

// FP32 elements the filter by tap takes of scratch: whole 16-byte groups, so that what follows it stays aligned.
uint64_t byTapElements(uint64_t channels, uint32_t kernel_width) { return (channels * kernel_width + 3) / 4 * 4; }

// The caller holds the GPU.
void launchByTap(const DirectConv1dKernel& kernel, const void* filter_pointer, void* by_tap_pointer, uint64_t elements, Stream& stream) {
    void* arguments[] = {&filter_pointer, &by_tap_pointer};
    constexpr uint64_t kThreads = RaggedDirectConv1dForward::kThreadsPerBlock;
    const uint64_t blocks = elements / kThreads + (elements % kThreads != 0);
    if (blocks > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: the filter has too many elements.");
    CU_CHECK(cuLaunchKernel(kernel.function, static_cast<uint32_t>(blocks), 1, 1, kThreads, 1, 1, 0, stream, arguments, nullptr));
}

}  // namespace

DirectConv1dKernel compileDirectKernel(const std::string& source,
                                       const std::string& kernel_name,
                                       uint32_t tensor_inputs,
                                       int device_num,
                                       uint32_t threads_per_block,
                                       bool register_trim,
                                       uint32_t max_registers) {
    if (register_trim && max_registers != 0) throw std::invalid_argument("Direct conv1d: a kernel is trimmed or held to a number of registers, not both.");
    return compileKernel(source, kernel_name, tensor_inputs, device_num, threads_per_block, register_trim, max_registers);
}

void releaseDirectKernel(DirectConv1dKernel& kernel) { unloadKernel(kernel); }

uint32_t DirectKernelsCompiledAhead::threads() {
    if (const char* setting = std::getenv("THOR_JIT_COMPILE_THREADS"); setting != nullptr && setting[0] != '\0') {
        char* end = nullptr;
        const unsigned long value = std::strtoul(setting, &end, 10);
        if (end != setting && *end == '\0' && value >= 1) return static_cast<uint32_t>(std::min<unsigned long>(value, 1024));
    }
    // The processors this process may run on, as nproc counts them (a container's or taskset's limit), else the machine's.
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        const int count = CPU_COUNT(&allowed);
        if (count > 0) return static_cast<uint32_t>(count);
    }
    return std::max<uint32_t>(std::thread::hardware_concurrency(), 1);
}

DirectKernelsCompiledAhead::DirectKernelsCompiledAhead(const std::vector<Request>& requests) {
    std::vector<const Request*> distinct;
    std::set<std::tuple<std::string, std::string, uint32_t, int, uint32_t, uint32_t>> seen;
    for (const Request& request : requests)
        if (seen.emplace(request.source, request.kernel_name, request.tensor_inputs, request.device_num, request.threads_per_block, request.max_registers).second)
            distinct.push_back(&request);
    std::vector<std::shared_ptr<const DirectConv1dModule>> modules(distinct.size());
    std::vector<char> now(distinct.size(), 0), failed(distinct.size(), 0);
    std::atomic<size_t> next{0};
    const auto work = [&]() {
        for (size_t i = next.fetch_add(1); i < distinct.size(); i = next.fetch_add(1)) {
            const Request& request = *distinct[i];
            try {
                bool compiled = false;
                modules[i] = loadModule(request.source, request.kernel_name, request.tensor_inputs, request.device_num, request.threads_per_block,
                                        /*register_trim=*/false, request.max_registers, compiled);
                now[i] = compiled ? 1 : 0;
            } catch (...) {
                failed[i] = 1;  // compileDirectKernel throws it again, where it is asked for
            }
        }
    };
    const size_t helpers = std::min<size_t>(threads(), distinct.size()) - (distinct.empty() ? 0 : 1);
    std::vector<std::thread> pool;
    pool.reserve(helpers);
    for (size_t t = 0; t < helpers; ++t) pool.emplace_back(work);
    work();  // the caller's thread is one of them
    for (std::thread& thread : pool) thread.join();
    for (size_t i = 0; i < distinct.size(); ++i) {
        if (modules[i] != nullptr) modules_.push_back(std::move(modules[i]));
        compiled_ += static_cast<size_t>(now[i]);
        failed_ += static_cast<size_t>(failed[i]);
    }
}

void requireDirectKernelTensor(const Tensor& tensor, int device_num, DataType dtype, uint64_t min_elements, const char* what) {
    requireGpuTensor(tensor, device_num, dtype, min_elements, what);
}

RaggedDirectConv1dForward::RaggedDirectConv1dForward(const DirectConv1d::RaggedForwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitRaggedForward(spec)),
      device_num_(device_num),
      kernel_(compileRaggedForward(
          spec_, source_, static_cast<uint32_t>((spec_.fold ? 2 : 3) + (spec_.running_sum ? 1 : 0) + spec_.epilogue.channel_operands.size()),
          device_num)) {
    try {
        // Value operands are the wide backward's (RaggedDirectConv1dBackward launches that kernel itself).
        if (!spec_.epilogue.value_operands.empty()) throw std::invalid_argument("Direct conv1d: run() takes no value operands.");
        if (DirectConv1d::isWide(spec_)) by_tap_ = compileByTap(spec_.filter_dtype, spec_.channels, spec_.kernel_width, device_num);
    } catch (...) {
        unloadKernel(kernel_);
        throw;
    }
}

uint64_t RaggedDirectConv1dForward::scratchBytes() const {
    return DirectConv1d::isWide(spec_) ? byTapElements(spec_.channels, spec_.kernel_width) * sizeof(float) : 0;
}

void RaggedDirectConv1dForward::run(const TensorSpan& x,
                                    const Tensor& offsets,
                                    const Tensor& filter,
                                    const std::vector<Tensor>& channel_operands,
                                    Tensor& y,
                                    uint64_t active_values,
                                    uint64_t num_rows,
                                    Stream& stream,
                                    const Tensor* scratch) const {
    if (spec_.keep_preactivation) throw std::invalid_argument("Direct conv1d: this fold keeps its pre-activation (runKeeping).");
    if (spec_.tap_chunk || spec_.running_sum) throw std::invalid_argument("Direct conv1d: this fold is a chunk of a wider one (runChunk).");
    launch(x, offsets, filter, nullptr, channel_operands, y, nullptr, 0, active_values, num_rows, stream, scratch);
}

void RaggedDirectConv1dForward::runKeeping(const TensorSpan& x,
                                           const Tensor& offsets,
                                           const std::vector<Tensor>& channel_operands,
                                           Tensor& y,
                                           Tensor& preactivation,
                                           uint64_t active_values,
                                           uint64_t num_rows,
                                           Stream& stream) const {
    if (!spec_.keep_preactivation) throw std::invalid_argument("Direct conv1d: this kernel does not keep a pre-activation.");
    if (spec_.tap_chunk || spec_.running_sum) throw std::invalid_argument("Direct conv1d: this fold is a chunk of a wider one (runChunk).");
    launch(x, offsets, Tensor(), nullptr, channel_operands, y, &preactivation, 0, active_values, num_rows, stream);
}

void RaggedDirectConv1dForward::runChunk(const TensorSpan& x,
                                         const Tensor& offsets,
                                         const TensorSpan& running_sum,
                                         const std::vector<Tensor>& channel_operands,
                                         const TensorSpan& y,
                                         Tensor* preactivation,
                                         uint32_t first_tap,
                                         uint64_t active_values,
                                         uint64_t num_rows,
                                         Stream& stream) const {
    if (!spec_.tap_chunk) throw std::invalid_argument("Direct conv1d: this kernel is not a chunk of a wider fold.");
    if (spec_.keep_preactivation != (preactivation != nullptr))
        throw std::invalid_argument("Direct conv1d: a chunk takes a pre-activation exactly when it keeps one.");
    if (first_tap > DirectConv1d::kMaxFoldKernelWidth - spec_.kernel_width)
        throw std::invalid_argument("Direct conv1d: the chunk's taps go past the widest fold.");
    launch(x, offsets, Tensor(), spec_.running_sum ? &running_sum : nullptr, channel_operands, y, preactivation, first_tap, active_values, num_rows,
           stream);
}

RaggedDirectConv1dForward::~RaggedDirectConv1dForward() {
    unloadKernel(kernel_);
    unloadKernel(by_tap_);
}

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
    return layoutLaunch(active_values, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_,
                        minValuesPerLane(spec_, source_.values_per_step));
}

void RaggedDirectConv1dForward::launch(const TensorSpan& x,
                                       const Tensor& offsets,
                                       const Tensor& filter,
                                       const TensorSpan* running_sum,
                                       const std::vector<Tensor>& channel_operands,
                                       const TensorSpan& y,
                                       Tensor* preactivation,
                                       uint32_t first_tap,
                                       uint64_t active_values,
                                       uint64_t num_rows,
                                       Stream& stream,
                                       const Tensor* scratch) const {
    if (active_values == 0) return;
    if (num_rows == 0 || num_rows >= std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct conv1d: active values need 1 ... 2^32 - 2 rows.");
    // A fold's x holds a plane of channels for each tap, and it has no filter.
    const uint64_t planes = spec_.fold ? spec_.kernel_width : 1;
    if (active_values > (1ULL << 62) / (spec_.channels * planes)) throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != spec_.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    const uint64_t active_elements = active_values * spec_.channels;
    // Packets are loaded and stored at multiples of their size from the operand's start.
    requireGpuSpan(x, device_num_, spec_.input_dtype, dtypeBytes(spec_.input_dtype), active_elements * planes, source_.input_packet_bytes, "x");
    requireGpuSpan(y, device_num_, spec_.output_dtype, dtypeBytes(spec_.output_dtype), active_elements, source_.output_packet_bytes, "y");
    requireGpuTensor(offsets, device_num_, spec_.offsets_dtype, num_rows + 1, "offsets");
    if (!spec_.fold) requireGpuTensor(filter, device_num_, spec_.filter_dtype, spec_.channels * spec_.kernel_width, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, spec_.epilogue.channel_operands[i], spec_.channels, "channel operand");
    if (preactivation != nullptr) {
        requireGpuTensor(*preactivation, device_num_, spec_.output_dtype, active_elements, "pre-activation");
        if (!preactivation->isAligned(source_.output_packet_bytes))
            throw std::invalid_argument("Direct conv1d: the pre-activation must be aligned to its packet size.");
    }
    if (running_sum != nullptr) requireGpuSpan(*running_sum, device_num_, DataType::FP32, sizeof(float), active_elements, 16, "running sum");
    // A wide filter is read by tap, from scratch.
    const bool wide = DirectConv1d::isWide(spec_);
    if (wide) {
        if (scratch == nullptr) throw std::invalid_argument("Direct conv1d: a filter this wide is read by tap and needs scratch.");
        requireGpuSpan(TensorSpan(*scratch), device_num_, DataType::FP32, sizeof(float), byTapElements(spec_.channels, spec_.kernel_width), 16,
                       "scratch");
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const Launch launch = launchFor(active_values);

    const void* x_pointer = x.address();
    const void* offsets_pointer = offsets.getMemPtr<void>();
    const void* filter_pointer = spec_.fold ? nullptr : wide ? scratch->getMemPtr<void>() : filter.getMemPtr<void>();
    const void* sum_pointer = running_sum != nullptr ? running_sum->address() : nullptr;
    unsigned int first_tap_argument = first_tap;
    void* y_pointer = y.address();
    void* z_pointer = preactivation != nullptr ? preactivation->getMemPtr<void>() : nullptr;
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned long long active_argument = active_values;
    unsigned int rows_argument = static_cast<unsigned int>(num_rows);
    unsigned int lane_argument = launch.values_per_lane;

    void* arguments[10 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &offsets_pointer;
    if (!spec_.fold) arguments[count++] = &filter_pointer;
    if (spec_.running_sum) arguments[count++] = &sum_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    arguments[count++] = &y_pointer;
    if (spec_.keep_preactivation) arguments[count++] = &z_pointer;
    arguments[count++] = &active_argument;
    arguments[count++] = &rows_argument;
    arguments[count++] = &lane_argument;
    if (spec_.tap_chunk) arguments[count++] = &first_tap_argument;

    ScopedGpu scoped(device_num_);
    if (wide) {
        Tensor by_tap = *scratch;  // the same memory: written here, read by the kernel below
        launchByTap(by_tap_, filter.getMemPtr<void>(), by_tap.getMemPtr<void>(), spec_.channels * spec_.kernel_width, stream);
    }
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, kernel_.threads_per_block, 1, 1, kernel_.dynamic_shared_bytes, stream, arguments,
                            nullptr));
}

RaggedDirectConv1dBackward::RaggedDirectConv1dBackward(const DirectConv1d::RaggedBackwardSpec& spec, int device_num)
    : spec_(spec), device_num_(device_num) {
    if (!DirectConv1d::isWide(spec_.forward) && spec_.forward.taps != DirectConv1d::Taps::WALK) {
        source_ = DirectConv1d::emitRaggedBackward(spec_);
        kernel_ = compileKernel(source_.source, source_.kernel_name, static_cast<uint32_t>(4 + spec_.forward.epilogue.channel_operands.size()),
                                device_num);
        if (!source_.finish_source.empty()) {
            try {
                finish_ = compileKernel(source_.finish_source, source_.finish_kernel_name, 1, device_num);
            } catch (...) {
                unloadKernel(kernel_);
                throw;
            }
        }
        return;
    }

    // A wide filter or walk taps: the plan's kernels.
    const DirectConv1d::RaggedForwardSpec& forward = spec_.forward;
    auto wide = std::make_unique<Wide>();
    wide->plan = DirectConv1d::planRaggedWideBackward(spec_);
    const DirectConv1d::RaggedWideBackwardPlan& plan = wide->plan;
    const uint32_t operands = static_cast<uint32_t>(forward.epilogue.channel_operands.size());
    try {
        if (!plan.walk && (plan.preactivation_gradient || plan.input_gradient)) {
            wide->by_tap = compileByTap(forward.filter_dtype, forward.channels, forward.kernel_width, device_num);
            wide->by_tap_elements = byTapElements(forward.channels, forward.kernel_width);
        }
        if (plan.preactivation_gradient) {
            wide->preactivation_gradient_source = DirectConv1d::emitRaggedForward(plan.preactivation_gradient_spec);
            wide->preactivation_gradient =
                compileRaggedForward(plan.preactivation_gradient_spec, wide->preactivation_gradient_source, 5 + operands, device_num);
        }
        if (plan.input_gradient) {
            wide->input_gradient_source = DirectConv1d::emitRaggedForward(plan.input_gradient_spec);
            wide->input_gradient = compileRaggedForward(plan.input_gradient_spec, wide->input_gradient_source, 4, device_num);
        }
        if (plan.filter_gradient && plan.walk) {
            wide->walk_filter_gradient_source = DirectConv1d::emitRaggedWalkFilterGradient(plan.filter_gradient_spec);
            const DirectConv1d::RaggedWalkFilterGradientSource& walk = wide->walk_filter_gradient_source;
            wide->filter_gradient = compileWalk(walk.source, walk.kernel_name, 6, device_num);
            // The blocks an SM that the dense backward's launch means to fill: a lane more is a set of sums more.
            const uint64_t meant = static_cast<uint64_t>(DirectConv1d::channelsLastBackwardBlocksPerSm(
                                       static_cast<uint32_t>(walk.packet_elements * dtypeBytes(forward.input_dtype)))) *
                                   kThreadsPerBlock / wide->filter_gradient.threads_per_block * wide->filter_gradient.sm_count;
            wide->filter_gradient.resident_blocks = std::min(wide->filter_gradient.resident_blocks, meant);
            finish_ = compileKernel(walk.finish_source, walk.finish_kernel_name, 1, device_num);
        } else if (plan.filter_gradient) {
            wide->filter_gradient_source = DirectConv1d::emitRaggedWideFilterGradient(plan.filter_gradient_spec);
            wide->filter_gradient =
                compileKernel(wide->filter_gradient_source.source, wide->filter_gradient_source.kernel_name, 5, device_num);
        }
    } catch (...) {
        unloadKernel(wide->by_tap);
        unloadKernel(wide->preactivation_gradient);
        unloadKernel(wide->input_gradient);
        unloadKernel(wide->filter_gradient);
        throw;
    }
    // What the accessors report: the first forward-shaped kernel's, or the filter gradient's alone.
    const bool shaped = plan.preactivation_gradient || plan.input_gradient;
    const DirectConv1d::RaggedForwardSource& main = plan.preactivation_gradient ? wide->preactivation_gradient_source : wide->input_gradient_source;
    const DirectConv1d::RaggedWalkFilterGradientSource& walk = wide->walk_filter_gradient_source;
    source_.kernel_name = shaped ? main.kernel_name : plan.walk ? walk.kernel_name : wide->filter_gradient_source.kernel_name;
    source_.source = wide->preactivation_gradient_source.source + wide->input_gradient_source.source + wide->filter_gradient_source.source + walk.source;
    source_.packet_elements = shaped ? main.packet_elements : 1;
    source_.packets_per_row = forward.channels / source_.packet_elements;
    source_.lane_slots = shaped ? main.lane_slots : plan.walk ? walk.lane_slots : wide->filter_gradient_source.slots;
    source_.scratch_values_per_sum = walk.scratch_values_per_sum;
    source_.lanes_per_sum = 1;
    source_.input_loads = forward.kernel_width;
    source_.gradient_loads = 1;
    source_.input_packet_bytes = shaped ? main.input_packet_bytes : 0;
    source_.output_packet_bytes = shaped ? main.output_packet_bytes : 0;
    source_.bias_gradient = plan.filter_gradient && plan.filter_gradient_spec.bias_gradient;
    kernel_ = plan.preactivation_gradient ? wide->preactivation_gradient : plan.input_gradient ? wide->input_gradient : wide->filter_gradient;
    wide_ = std::move(wide);
}

RaggedDirectConv1dBackward::~RaggedDirectConv1dBackward() {
    unloadKernel(kernel_);
    unloadKernel(finish_);
    if (wide_) {
        unloadKernel(wide_->by_tap);
        unloadKernel(wide_->preactivation_gradient);
        unloadKernel(wide_->input_gradient);
        unloadKernel(wide_->filter_gradient);
    }
}

void RaggedDirectConv1dBackward::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void RaggedDirectConv1dBackward::setMaxBlocksPerSm(uint32_t blocks) {
    if (wide_) return;  // several kernels: no one cap
    capBlocksPerSm(kernel_, blocks, device_num_);
}

DirectConv1dTuning RaggedDirectConv1dBackward::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    if (wide_) {
        DirectConv1dTuning tuning;
        tuning.natural_blocks_per_sm = kernel_.natural_blocks_per_sm;
        return tuning;
    }
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void RaggedDirectConv1dBackward::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

RaggedDirectConv1dBackward::Launch RaggedDirectConv1dBackward::launchFor(uint64_t active_values) const {
    if (wide_ && !wide_->plan.preactivation_gradient && !wide_->plan.input_gradient && wide_->plan.walk) return walkGradientLaunch(active_values);
    if (wide_ && !wide_->plan.preactivation_gradient && !wide_->plan.input_gradient) {
        // The filter gradient alone: its blocks hold every lane.
        Launch launch;
        if (active_values == 0) return launch;
        const uint64_t lanes = wideGradientLanes(active_values);
        const uint64_t slots_per_block = kThreadsPerBlock / lanes;
        launch.lanes = lanes;
        launch.values_per_lane = static_cast<uint32_t>(active_values / lanes + (active_values % lanes != 0));
        launch.grid_blocks = static_cast<uint32_t>(wide_->filter_gradient_source.slots / slots_per_block +
                                                   (wide_->filter_gradient_source.slots % slots_per_block != 0));
        return launch;
    }
    if (wide_) {
        const bool dz = wide_->plan.preactivation_gradient;
        const DirectConv1d::RaggedForwardSource& main = dz ? wide_->preactivation_gradient_source : wide_->input_gradient_source;
        return layoutLaunch(active_values, main.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_,
                            minValuesPerLane(dz ? wide_->plan.preactivation_gradient_spec : wide_->plan.input_gradient_spec, main.values_per_step));
    }
    return layoutLaunch(active_values, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_);
}

RaggedDirectConv1dBackward::Launch RaggedDirectConv1dBackward::walkGradientLaunch(uint64_t active_values) const {
    const DirectConv1d::RaggedWalkFilterGradientSource& walk = wide_->walk_filter_gradient_source;
    return layoutLaunch(active_values, walk.lane_slots, wide_->filter_gradient, min_values_per_lane_, resident_grid_multiple_,
                        walkMinValuesPerLane(walk.values_per_step, spec_.forward.dilation));
}

uint32_t RaggedDirectConv1dBackward::wideGradientLanes(uint64_t active_values) const {
    if (!wide_ || wide_->plan.walk || !wide_->plan.filter_gradient || active_values == 0) return 0;
    // As many lanes as the device holds of the kernel's strands at once, each of at least the minimum lane length, and
    // at most kWideGradientLanes; a power of two, so that they divide a block.
    const uint64_t slots = wide_->filter_gradient_source.slots;
    const uint64_t budget_blocks = std::max<uint64_t>(
        1, static_cast<uint64_t>(std::llround(static_cast<double>(wide_->filter_gradient.resident_blocks) * resident_grid_multiple_)));
    const uint64_t by_device = std::max<uint64_t>(1, budget_blocks * kThreadsPerBlock / slots);
    const uint64_t min_values =
        min_values_per_lane_ != 0 ? min_values_per_lane_ : wideMinValuesPerLane(wide_->filter_gradient_source.values_per_step);
    const uint64_t by_values = std::max<uint64_t>(1, active_values / min_values);
    const uint64_t most = std::min<uint64_t>({kWideGradientLanes, by_device, by_values});
    uint32_t lanes = 1;
    while (static_cast<uint64_t>(lanes) * 2 <= most) lanes *= 2;
    return lanes;
}

uint64_t RaggedDirectConv1dBackward::sumSets(uint64_t active_values) const {
    if (!spec_.filter_gradient || active_values == 0) return 0;
    if (wide_ && wide_->plan.walk) return walkGradientLaunch(active_values).lanes;
    if (wide_) return 1;  // a block adds its strands' lanes: one set, stored by the kernel
    const uint64_t lanes = launchFor(active_values).lanes;
    return lanes / source_.lanes_per_sum + (lanes % source_.lanes_per_sum != 0);
}

bool RaggedDirectConv1dBackward::needsFinish(uint64_t active_values) const {
    // A strand's channels are its own: one set of sums has every term of dW and dBias, and the main kernel stores it.
    return sumSets(active_values) > 1;
}

uint64_t RaggedDirectConv1dBackward::sumsOffset(uint64_t active_values) const {
    if (!wide_ || active_values == 0) return 0;
    // The filter by tap, then dZ (whole 16-byte groups).
    const uint64_t dz = wide_->plan.preactivation_gradient ? (active_values * spec_.forward.channels + 3) / 4 * 4 : 0;
    return wide_->by_tap_elements + dz;
}

uint64_t RaggedDirectConv1dBackward::scratchElements(uint64_t active_values) const {
    return sumsOffset(active_values) + (needsFinish(active_values) ? sumSets(active_values) * source_.scratch_values_per_sum : 0);
}

uint64_t RaggedDirectConv1dBackward::maxScratchElements(uint64_t max_active_values) const {
    if (wide_) {
        if (max_active_values == 0 && wide_->plan.preactivation_gradient)
            throw std::invalid_argument("Direct conv1d: a wide backward's scratch holds dZ and is sized by the most active values.");
        if (!wide_->plan.walk) return scratchElements(std::max<uint64_t>(max_active_values, 1));
    }
    const uint64_t offset = sumsOffset(std::max<uint64_t>(max_active_values, 1));
    if (!spec_.filter_gradient) return offset;
    const uint64_t lanes = wide_ ? maxLayoutLanes(wide_->walk_filter_gradient_source.lane_slots, wide_->filter_gradient, resident_grid_multiple_)
                                 : maxLayoutLanes(source_.lane_slots, kernel_, resident_grid_multiple_);
    const uint64_t sets = lanes / source_.lanes_per_sum + (lanes % source_.lanes_per_sum != 0);
    return offset + (sets > 1 ? sets * source_.scratch_values_per_sum : 0);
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
    if (wide_) {
        runWide(x, dy, offsets, filter, channel_operands, dx, dw, dbias, scratch, active_values, num_rows, stream);
        return;
    }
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

// A wide filter's gradients: the filter by tap, dZ where the epilogue has a derivative, dX, then dW with dBias.
void RaggedDirectConv1dBackward::runWide(const Tensor& x,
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
    const DirectConv1d::RaggedForwardSpec& forward = spec_.forward;
    const DirectConv1d::RaggedWideBackwardPlan& plan = wide_->plan;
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
    // The kernels' packets differ; every one is at most 16 bytes.
    if (!x.isAligned(16) || !dy.isAligned(16)) throw std::invalid_argument("Direct conv1d: x and dy must be 16-byte aligned.");
    if (plan.input_gradient) {
        requireGpuTensor(dx, device_num_, forward.input_dtype, active_elements, "dx");
        if (!dx.isAligned(16)) throw std::invalid_argument("Direct conv1d: dx must be 16-byte aligned.");
    }
    if (plan.filter_gradient) {
        requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, forward.channels * forward.kernel_width, "dw");
        if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    }
    const uint64_t scratch_elements = scratchElements(active_values);
    if (scratch_elements > 0) {
        requireGpuTensor(scratch, device_num_, DataType::FP32, scratch_elements, "scratch");
        if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");

    const void* x_pointer = x.getMemPtr<void>();
    const void* dy_pointer = dy.getMemPtr<void>();
    const void* offsets_pointer = offsets.getMemPtr<void>();
    float* const scratch_base = scratch_elements > 0 ? scratch.getMemPtr<float>() : nullptr;
    // The filter as the forward-shaped kernels read it: by tap from scratch, or as it is by walk taps.
    const void* filter_pointer = plan.walk ? filter.getMemPtr<void>() : scratch_base;
    void* dz_pointer = plan.preactivation_gradient ? static_cast<void*>(scratch_base + wide_->by_tap_elements) : nullptr;
    // dZ as dX's and dW's kernels read it: from scratch, or dY itself where the epilogue has no derivative.
    const void* gradient_pointer = plan.preactivation_gradient ? dz_pointer : dy_pointer;
    unsigned long long active_argument = active_values;
    unsigned int rows_argument = static_cast<unsigned int>(num_rows);

    ScopedGpu scoped(device_num_);
    if (!plan.walk && (plan.preactivation_gradient || plan.input_gradient)) {
        launchByTap(wide_->by_tap, filter.getMemPtr<void>(), scratch_base, forward.channels * forward.kernel_width, stream);
    }
    if (plan.preactivation_gradient) {
        const Launch launch = layoutLaunch(active_values, wide_->preactivation_gradient_source.lane_slots, wide_->preactivation_gradient,
                                           min_values_per_lane_, resident_grid_multiple_,
                                           minValuesPerLane(plan.preactivation_gradient_spec, wide_->preactivation_gradient_source.values_per_step));
        unsigned int lane_argument = launch.values_per_lane;
        const void* operand_pointers[kMaxOperands];
        void* arguments[8 + kMaxOperands];
        size_t count = 0;
        arguments[count++] = &x_pointer;
        arguments[count++] = &offsets_pointer;
        arguments[count++] = &filter_pointer;
        for (size_t i = 0; i < channel_operands.size(); ++i) {
            operand_pointers[i] = channel_operands[i].getMemPtr<void>();
            arguments[count++] = &operand_pointers[i];
        }
        arguments[count++] = &dy_pointer;  // value operand 0
        arguments[count++] = &dz_pointer;
        arguments[count++] = &active_argument;
        arguments[count++] = &rows_argument;
        arguments[count++] = &lane_argument;
        CU_CHECK(cuLaunchKernel(wide_->preactivation_gradient.function, launch.grid_blocks, 1, 1, wide_->preactivation_gradient.threads_per_block, 1, 1,
                                wide_->preactivation_gradient.dynamic_shared_bytes, stream, arguments, nullptr));
    }
    if (plan.input_gradient) {
        const Launch launch = layoutLaunch(active_values, wide_->input_gradient_source.lane_slots, wide_->input_gradient, min_values_per_lane_,
                                           resident_grid_multiple_,
                                           minValuesPerLane(plan.input_gradient_spec, wide_->input_gradient_source.values_per_step));
        unsigned int lane_argument = launch.values_per_lane;
        void* dx_pointer = dx.getMemPtr<void>();
        void* arguments[] = {&gradient_pointer, &offsets_pointer, &filter_pointer, &dx_pointer, &active_argument, &rows_argument, &lane_argument};
        CU_CHECK(cuLaunchKernel(wide_->input_gradient.function, launch.grid_blocks, 1, 1, wide_->input_gradient.threads_per_block, 1, 1,
                                wide_->input_gradient.dynamic_shared_bytes, stream, arguments, nullptr));
    }
    if (plan.filter_gradient && plan.walk) {
        const Launch launch = walkGradientLaunch(active_values);
        void* sums_pointer = launch.lanes > 1 ? static_cast<void*>(scratch_base + sumsOffset(active_values)) : nullptr;
        void* dw_pointer = dw.getMemPtr<void>();
        void* dbias_pointer = source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr;
        unsigned int lane_argument = launch.values_per_lane;
        void* arguments[] = {&x_pointer,     &gradient_pointer, &offsets_pointer, &sums_pointer, &dw_pointer,
                             &dbias_pointer, &active_argument,  &rows_argument,   &lane_argument};
        CU_CHECK(cuLaunchKernel(wide_->filter_gradient.function, launch.grid_blocks, 1, 1, wide_->filter_gradient.threads_per_block, 1, 1,
                                wide_->filter_gradient.dynamic_shared_bytes, stream, arguments, nullptr));
        if (launch.lanes > 1) launchFinish(sums_pointer, dw_pointer, dbias_pointer, launch.lanes, stream);
    } else if (plan.filter_gradient) {
        const uint64_t lanes = wideGradientLanes(active_values);
        const uint64_t values_per_lane = active_values / lanes + (active_values % lanes != 0);
        if (values_per_lane > std::numeric_limits<uint32_t>::max())
            throw std::invalid_argument("Direct conv1d: the launch needs more than 2^32 values per lane.");
        const uint64_t slots_per_block = kThreadsPerBlock / lanes;
        const uint64_t slots = wide_->filter_gradient_source.slots;
        const uint64_t blocks = slots / slots_per_block + (slots % slots_per_block != 0);
        if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            throw std::invalid_argument("Direct conv1d: the launch needs more than 2^31 blocks.");
        void* dw_pointer = dw.getMemPtr<void>();
        void* dbias_pointer = source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr;
        unsigned int lane_argument = static_cast<unsigned int>(values_per_lane);
        unsigned int lanes_argument = static_cast<unsigned int>(lanes);
        void* arguments[] = {&x_pointer,       &gradient_pointer, &offsets_pointer, &dw_pointer,     &dbias_pointer,
                             &active_argument, &rows_argument,    &lane_argument,   &lanes_argument};
        // The kernel's shared sums are sized for blocks of 256 threads.
        CU_CHECK(cuLaunchKernel(wide_->filter_gradient.function, static_cast<uint32_t>(blocks), 1, 1, kThreadsPerBlock, 1, 1, 0, stream,
                                arguments, nullptr));
    }
}

void RaggedDirectConv1dBackward::finish(const Tensor& scratch, Tensor& dw, Tensor& dbias, uint64_t active_values, Stream& stream) const {
    if (!needsFinish(active_values)) throw std::invalid_argument("Direct conv1d: this launch has no finish.");
    const DirectConv1d::RaggedForwardSpec& forward = spec_.forward;
    const uint64_t sets = sumSets(active_values);
    requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, forward.channels * forward.kernel_width, "dw");
    if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    requireGpuTensor(scratch, device_num_, DataType::FP32, scratchElements(active_values), "scratch");
    if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");
    ScopedGpu scoped(device_num_);
    launchFinish(scratch.getMemPtr<float>() + sumsOffset(active_values), dw.getMemPtr<void>(),
                 source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr, sets, stream);
}

// One warp per filter tap and per bias: 32 threads each add a run of the sets of sums, then the run sums are added in
// order. Walk taps' finish is the dense backward's.
void RaggedDirectConv1dBackward::launchFinish(const void* scratch_pointer, void* dw_pointer, void* dbias_pointer, uint64_t sets,
                                              Stream& stream) const {
    unsigned int sets_argument = static_cast<unsigned int>(sets);
    void* arguments[] = {&scratch_pointer, &dw_pointer, &dbias_pointer, &sets_argument};
    constexpr uint64_t kRowsPerBlock = kThreadsPerBlock / 32;
    const uint64_t rows = wide_ ? wide_->walk_filter_gradient_source.finish_threads / 32 : spec_.forward.channels * (spec_.forward.kernel_width + 1ULL);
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
                                   const TensorSpan& dp,
                                   Tensor& dbias,
                                   const TensorSpan& scratch,
                                   uint64_t active_values,
                                   uint64_t num_rows,
                                   Stream& stream,
                                   uint32_t first_tap) const {
    if (active_values == 0) return;
    const DirectConv1d::RaggedForwardSpec& fold = spec_.fold;
    if (fold.tap_chunk ? first_tap > DirectConv1d::kMaxFoldKernelWidth - fold.kernel_width : first_tap != 0)
        throw std::invalid_argument("Direct conv1d: a first tap is a chunk's, within the widest fold.");
    if (num_rows == 0 || num_rows >= std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Direct conv1d: active values need 1 ... 2^32 - 2 rows.");
    if (active_values > (1ULL << 62) / (fold.channels * fold.kernel_width)) throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != fold.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    const uint64_t active_elements = active_values * fold.channels;
    requireGpuTensor(dy, device_num_, fold.output_dtype, active_elements, "dy");
    requireGpuTensor(offsets, device_num_, fold.offsets_dtype, num_rows + 1, "offsets");
    requireGpuSpan(dp, device_num_, fold.input_dtype, dtypeBytes(fold.input_dtype), active_elements * fold.kernel_width, source_.plane_packet_bytes,
                   "dp");
    if (!dy.isAligned(source_.gradient_packet_bytes)) throw std::invalid_argument("Direct conv1d: dy must be aligned to its packet size.");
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
    if (finish_needed) requireGpuSpan(scratch, device_num_, DataType::FP32, sizeof(float), sets * source_.scratch_values_per_sum, 16, "scratch");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const void* at_pointer = source_.derivative ? derivative_at.getMemPtr<void>() : nullptr;
    const void* dy_pointer = dy.getMemPtr<void>();
    const void* offsets_pointer = offsets.getMemPtr<void>();
    void* dp_pointer = dp.address();
    void* scratch_pointer = finish_needed ? scratch.address() : nullptr;
    void* dbias_pointer = source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr;
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned long long active_argument = active_values;
    unsigned int rows_argument = static_cast<unsigned int>(num_rows);
    unsigned int lane_argument = launch.values_per_lane;
    unsigned int first_tap_argument = first_tap;

    void* arguments[10 + kMaxOperands];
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
    if (fold.tap_chunk) arguments[count++] = &first_tap_argument;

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

ChannelsLastDirectConv1dForward::ChannelsLastDirectConv1dForward(const DirectConv1d::ChannelsLastForwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitChannelsLastForward(spec)),
      device_num_(device_num),
      kernel_(compileWalk(source_.source, source_.kernel_name,
                          static_cast<uint32_t>(2 + spec_.epilogue.channel_operands.size() + spec_.epilogue.value_operands.size()), device_num)) {}

ChannelsLastDirectConv1dForward::~ChannelsLastDirectConv1dForward() { unloadKernel(kernel_); }

void ChannelsLastDirectConv1dForward::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void ChannelsLastDirectConv1dForward::setMaxBlocksPerSm(uint32_t blocks) { capBlocksPerSm(kernel_, blocks, device_num_); }

void ChannelsLastDirectConv1dForward::setThreadsPerBlock(uint32_t threads) {
    if (threads == 0 || threads % 32 != 0 || threads > 1024)
        throw std::invalid_argument("Direct conv1d: a block is whole warps, at most 1024 threads.");
    if (!setKernelThreadsPerBlock(kernel_, threads, device_num_))
        throw std::invalid_argument("Direct conv1d: the device holds no block of " + std::to_string(threads) + " threads of this kernel.");
}

DirectConv1dTuning ChannelsLastDirectConv1dForward::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void ChannelsLastDirectConv1dForward::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

ChannelsLastDirectConv1dForward::Launch ChannelsLastDirectConv1dForward::launchFor(uint64_t active_rows) const {
    Launch launch;
    if (active_rows == 0) return launch;
    const uint64_t phase_steps = source_.walk.phase_steps;
    if (active_rows > (1ULL << 62) / (source_.walk.phases * phase_steps)) throw std::invalid_argument("Direct conv1d: too many active elements.");
    // The lane length of an even split of every phase's steps (each as long as the longest), a pass at least; then a
    // lane is that many steps of one phase of one row.
    const Launch even = layoutLaunch(active_rows * source_.walk.phases * phase_steps, source_.lane_slots, kernel_, min_values_per_lane_,
                                     resident_grid_multiple_,
                                     std::max<uint32_t>(RaggedDirectConv1dForward::kDefaultMinValuesPerLane, source_.values_per_step));
    uint64_t steps = std::max<uint64_t>(1, std::min<uint64_t>(even.values_per_lane, phase_steps));
    // The rule's lanes stay within the block budget and end with a pass; a set lane length is taken as it is.
    if (min_values_per_lane_ == 0) steps = DirectConv1d::channelsLastLaneSteps(phase_steps, steps, steps, source_.values_per_step, 0);
    const uint64_t segments = phase_steps / steps + (phase_steps % steps != 0);
    if (active_rows > (1ULL << 62) / (source_.walk.phases * segments) ||
        active_rows * source_.walk.phases * segments > (1ULL << 62) / source_.lane_slots)
        throw std::invalid_argument("Direct conv1d: the launch needs too many threads.");
    launch.values_per_lane = static_cast<uint32_t>(steps);
    launch.lanes = active_rows * source_.walk.phases * segments;
    const uint64_t threads = launch.lanes * source_.lane_slots;
    const uint64_t blocks = threads / kernel_.threads_per_block + (threads % kernel_.threads_per_block != 0);
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("Direct conv1d: the launch needs more than 2^31 blocks.");
    launch.grid_blocks = static_cast<uint32_t>(blocks);
    return launch;
}

void ChannelsLastDirectConv1dForward::run(const TensorSpan& x,
                                          const Tensor& filter,
                                          const std::vector<Tensor>& channel_operands,
                                          const TensorSpan& y,
                                          uint64_t active_rows,
                                          Stream& stream,
                                          const std::vector<Tensor>& value_operands) const {
    if (active_rows == 0) return;
    if (active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: too many batch items.");
    if (active_rows > (1ULL << 62) / (spec_.channels * std::max(spec_.input_width, spec_.output_width)))
        throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != spec_.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    if (value_operands.size() != spec_.epilogue.value_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue value operands.");
    const uint64_t output_elements = active_rows * spec_.output_width * spec_.channels;
    // Packets are loaded and stored at multiples of their size from the tensor's start.
    requireGpuSpan(x, device_num_, spec_.input_dtype, dtypeBytes(spec_.input_dtype), active_rows * spec_.input_width * spec_.channels,
                   source_.input_packet_bytes, "x");
    requireGpuSpan(y, device_num_, spec_.output_dtype, dtypeBytes(spec_.output_dtype), output_elements, source_.output_packet_bytes, "y");
    requireGpuTensor(filter, device_num_, spec_.filter_dtype, spec_.channels * spec_.kernel_width, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, spec_.epilogue.channel_operands[i], spec_.channels, "channel operand");
    for (size_t i = 0; i < value_operands.size(); ++i) {
        const DataType dtype = spec_.epilogue.value_operands[i];
        requireGpuTensor(value_operands[i], device_num_, dtype, output_elements, "value operand");
        if (!value_operands[i].isAligned(source_.packet_elements * dtypeBytes(dtype)))
            throw std::invalid_argument("Direct conv1d: a value operand must be aligned to its packet size.");
    }
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const Launch launch = launchFor(active_rows);

    const void* x_pointer = x.address();
    const void* filter_pointer = filter.getMemPtr<void>();
    void* y_pointer = y.address();
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() + value_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned int rows_argument = static_cast<unsigned int>(active_rows);
    unsigned int steps_argument = launch.values_per_lane;

    void* arguments[5 + kMaxOperands];
    size_t count = 0;
    arguments[count++] = &x_pointer;
    arguments[count++] = &filter_pointer;
    for (size_t i = 0; i < channel_operands.size(); ++i) {
        operand_pointers[i] = channel_operands[i].getMemPtr<void>();
        arguments[count++] = &operand_pointers[i];
    }
    for (size_t i = 0; i < value_operands.size(); ++i) {
        const void*& pointer = operand_pointers[channel_operands.size() + i];
        pointer = value_operands[i].getMemPtr<void>();
        arguments[count++] = &pointer;
    }
    arguments[count++] = &y_pointer;
    arguments[count++] = &rows_argument;
    arguments[count++] = &steps_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, kernel_.threads_per_block, 1, 1, kernel_.dynamic_shared_bytes, stream, arguments,
                            nullptr));
}

ChannelsLastDirectConv1dBackward::ChannelsLastDirectConv1dBackward(const DirectConv1d::ChannelsLastBackwardSpec& spec, int device_num)
    : spec_(spec),
      source_(DirectConv1d::emitChannelsLastBackward(spec)),
      device_num_(device_num),
      launch_blocks_per_sm_(source_.launch_blocks_per_sm) {
    kernel_ = compileKernel(source_.source, source_.kernel_name, static_cast<uint32_t>(3 + spec_.forward.epilogue.channel_operands.size()),
                            device_num);
    if (!source_.finish_source.empty()) {
        try {
            finish_ = compileKernel(source_.finish_source, source_.finish_kernel_name, 1, device_num);
        } catch (...) {
            unloadKernel(kernel_);
            throw;
        }
    }
}

ChannelsLastDirectConv1dBackward::~ChannelsLastDirectConv1dBackward() {
    unloadKernel(kernel_);
    unloadKernel(finish_);
}

void ChannelsLastDirectConv1dBackward::setMinValuesPerLane(uint32_t values) { min_values_per_lane_ = values; }

void ChannelsLastDirectConv1dBackward::setMaxBlocksPerSm(uint32_t blocks) { capBlocksPerSm(kernel_, blocks, device_num_); }

DirectConv1dTuning ChannelsLastDirectConv1dBackward::tuneBlocksPerSm(const std::function<void()>& run, Stream& stream, double min_gain) {
    return tuneCap(kernel_, device_num_, run, stream, min_gain);
}

void ChannelsLastDirectConv1dBackward::setResidentGridMultiple(double multiple) {
    requireGridMultiple(multiple);
    resident_grid_multiple_ = multiple;
}

void ChannelsLastDirectConv1dBackward::setLaunchBlocksPerSm(uint32_t blocks) { launch_blocks_per_sm_ = blocks; }

ChannelsLastDirectConv1dBackward::Launch ChannelsLastDirectConv1dBackward::launchFor(uint64_t active_rows) const {
    Launch launch;
    if (active_rows == 0) return launch;
    const uint64_t phase_steps = source_.steps.steps;
    if (active_rows > (1ULL << 62) / (source_.phases * phase_steps)) throw std::invalid_argument("Direct conv1d: too many active elements.");
    // The lane length of an even split of every step; then a lane is that many steps of one phase of one row.
    const uint64_t active_steps = active_rows * source_.phases * phase_steps;
    const uint32_t floor_steps = std::max(RaggedDirectConv1dForward::kDefaultMinValuesPerLane, source_.values_per_pass);
    const Launch even = layoutLaunch(active_steps, source_.lane_slots, kernel_, min_values_per_lane_, resident_grid_multiple_, floor_steps);
    uint64_t steps = std::max<uint64_t>(1, std::min<uint64_t>(even.values_per_lane, phase_steps));
    // The rule's lanes stay within the block budget, are those of the blocks an SM the launch means to fill where those
    // are fewer (whole lanes to a run: DirectConv1d::channelsLastPreferredLane), and end with a pass; a set lane length
    // is taken as it is.
    if (min_values_per_lane_ == 0) {
        uint64_t preferred = steps;
        const uint64_t budget_blocks =
            std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(static_cast<double>(kernel_.resident_blocks) * resident_grid_multiple_)));
        const uint64_t meant_blocks = static_cast<uint64_t>(kernel_.sm_count) * launch_blocks_per_sm_;
        if (meant_blocks != 0 && meant_blocks < budget_blocks) {
            const uint64_t meant_lanes = std::max<uint64_t>(1, meant_blocks * kernel_.threads_per_block / source_.lane_slots);
            preferred = DirectConv1d::channelsLastPreferredLane(phase_steps, active_rows * source_.phases, meant_lanes);
        }
        steps = DirectConv1d::channelsLastLaneSteps(phase_steps, steps, preferred, source_.values_per_pass, source_.warm_up_steps);
    }
    const uint64_t segments = phase_steps / steps + (phase_steps % steps != 0);
    if (active_rows > (1ULL << 62) / (source_.phases * segments) ||
        active_rows * source_.phases * segments > (1ULL << 62) / source_.lane_slots)
        throw std::invalid_argument("Direct conv1d: the launch needs too many threads.");
    launch.values_per_lane = static_cast<uint32_t>(steps);
    launch.lanes = active_rows * source_.phases * segments;
    const uint64_t threads = launch.lanes * source_.lane_slots;
    const uint64_t blocks = threads / kThreadsPerBlock + (threads % kThreadsPerBlock != 0);
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("Direct conv1d: the launch needs more than 2^31 blocks.");
    launch.grid_blocks = static_cast<uint32_t>(blocks);
    return launch;
}

uint64_t ChannelsLastDirectConv1dBackward::sumSets(uint64_t active_rows) const {
    if (!spec_.filter_gradient || active_rows == 0) return 0;
    const uint64_t lanes = launchFor(active_rows).lanes;
    return lanes / source_.lanes_per_sum + (lanes % source_.lanes_per_sum != 0);
}

bool ChannelsLastDirectConv1dBackward::needsFinish(uint64_t active_rows) const {
    // A strand's channels are its own: one set has every term of dW and dBias, and the main kernel stores them.
    return sumSets(active_rows) > 1;
}

uint64_t ChannelsLastDirectConv1dBackward::scratchElements(uint64_t active_rows) const {
    const uint64_t sets = sumSets(active_rows);
    if (sets <= 1) return 0;
    if (sets > (1ULL << 62) / source_.scratch_values_per_sum) throw std::invalid_argument("Direct conv1d: the launch needs too much scratch.");
    return sets * source_.scratch_values_per_sum;
}

void ChannelsLastDirectConv1dBackward::run(const Tensor& x,
                                           const TensorSpan& dy,
                                           const Tensor& filter,
                                           const std::vector<Tensor>& channel_operands,
                                           Tensor& dx,
                                           Tensor& dw,
                                           Tensor& dbias,
                                           const TensorSpan& scratch,
                                           uint64_t active_rows,
                                           Stream& stream) const {
    if (active_rows == 0) return;
    const DirectConv1d::ChannelsLastForwardSpec& forward = spec_.forward;
    if (active_rows >= std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: too many batch items.");
    if (active_rows > (1ULL << 62) / (forward.channels * std::max(forward.input_width, forward.output_width)))
        throw std::invalid_argument("Direct conv1d: too many active elements.");
    if (channel_operands.size() != forward.epilogue.channel_operands.size())
        throw std::invalid_argument("Direct conv1d: wrong number of epilogue channel operands.");
    const uint64_t input_elements = active_rows * forward.input_width * forward.channels;
    requireGpuTensor(x, device_num_, forward.input_dtype, input_elements, "x");
    // Packets are loaded and stored at multiples of their size from the tensor's start.
    requireGpuSpan(dy, device_num_, forward.output_dtype, dtypeBytes(forward.output_dtype), active_rows * forward.output_width * forward.channels,
                   source_.output_packet_bytes, "dy");
    requireGpuTensor(filter, device_num_, forward.filter_dtype, forward.channels * forward.kernel_width, "filter");
    for (size_t i = 0; i < channel_operands.size(); ++i)
        requireGpuTensor(channel_operands[i], device_num_, forward.epilogue.channel_operands[i], forward.channels, "channel operand");
    if (!x.isAligned(source_.input_packet_bytes)) throw std::invalid_argument("Direct conv1d: x must be aligned to its packet size.");
    if (spec_.input_gradient) {
        requireGpuTensor(dx, device_num_, forward.input_dtype, input_elements, "dx");
        if (!dx.isAligned(source_.input_packet_bytes)) throw std::invalid_argument("Direct conv1d: dx must be aligned to its packet size.");
    }
    const Launch launch = launchFor(active_rows);
    const uint64_t sets = spec_.filter_gradient ? launch.lanes / source_.lanes_per_sum + (launch.lanes % source_.lanes_per_sum != 0) : 0;
    const bool finish_needed = sets > 1;
    if (sets > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("Direct conv1d: the launch has too many sets of sums.");
    if (spec_.filter_gradient) {
        requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, forward.channels * forward.kernel_width, "dw");
        if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    }
    if (finish_needed) requireGpuSpan(scratch, device_num_, DataType::FP32, sizeof(float), sets * source_.scratch_values_per_sum, 16, "scratch");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");

    const void* x_pointer = x.getMemPtr<void>();
    const void* dy_pointer = dy.address();
    const void* filter_pointer = filter.getMemPtr<void>();
    void* dx_pointer = spec_.input_gradient ? dx.getMemPtr<void>() : nullptr;
    void* scratch_pointer = finish_needed ? scratch.address() : nullptr;
    void* dw_pointer = spec_.filter_gradient ? dw.getMemPtr<void>() : nullptr;
    void* dbias_pointer = source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr;
    constexpr size_t kMaxOperands = 8;
    if (channel_operands.size() > kMaxOperands) throw std::invalid_argument("Direct conv1d: at most 8 epilogue channel operands.");
    const void* operand_pointers[kMaxOperands];
    unsigned int rows_argument = static_cast<unsigned int>(active_rows);
    unsigned int steps_argument = launch.values_per_lane;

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
    arguments[count++] = &steps_argument;

    ScopedGpu scoped(device_num_);
    CU_CHECK(cuLaunchKernel(kernel_.function, launch.grid_blocks, 1, 1, kThreadsPerBlock, 1, 1, kernel_.dynamic_shared_bytes, stream, arguments,
                            nullptr));
    if (finish_needed) launchFinish(scratch_pointer, dw_pointer, dbias_pointer, sets, stream);
}

void ChannelsLastDirectConv1dBackward::finish(const Tensor& scratch, Tensor& dw, Tensor& dbias, uint64_t active_rows, Stream& stream) const {
    if (!needsFinish(active_rows)) throw std::invalid_argument("Direct conv1d: this launch has no finish.");
    const DirectConv1d::ChannelsLastForwardSpec& forward = spec_.forward;
    const uint64_t sets = sumSets(active_rows);
    requireGpuTensor(dw, device_num_, spec_.filter_gradient_dtype, forward.channels * forward.kernel_width, "dw");
    if (source_.bias_gradient) requireGpuTensor(dbias, device_num_, spec_.bias_gradient_dtype, forward.channels, "dbias");
    requireGpuTensor(scratch, device_num_, DataType::FP32, sets * source_.scratch_values_per_sum, "scratch");
    if (!scratch.isAligned(16)) throw std::invalid_argument("Direct conv1d: scratch must be 16-byte aligned.");
    if (stream.getGpuNum() != device_num_) throw std::invalid_argument("Direct conv1d: the stream is on another GPU.");
    ScopedGpu scoped(device_num_);
    launchFinish(scratch.getMemPtr<void>(), dw.getMemPtr<void>(), source_.bias_gradient ? dbias.getMemPtr<void>() : nullptr, sets, stream);
}

// The finish adds the sets in order; the emitter says how many threads it takes (DirectConv1d::ChannelsLastBackwardSpec).
// The caller has made the device current.
void ChannelsLastDirectConv1dBackward::launchFinish(const void* scratch_pointer, void* dw_pointer, void* dbias_pointer, uint64_t sets,
                                                    Stream& stream) const {
    unsigned int sets_argument = static_cast<unsigned int>(sets);
    void* arguments[] = {&scratch_pointer, &dw_pointer, &dbias_pointer, &sets_argument};
    const uint64_t blocks = source_.finish_threads / kThreadsPerBlock + (source_.finish_threads % kThreadsPerBlock != 0);
    if (blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw std::invalid_argument("Direct conv1d: the finish has too many blocks.");
    CU_CHECK(cuLaunchKernel(finish_.function, static_cast<uint32_t>(blocks), 1, 1, kThreadsPerBlock, 1, 1, 0, stream, arguments, nullptr));
}

ChannelsLastDirectConv1dBackwardKernels::ChannelsLastDirectConv1dBackwardKernels(const DirectConv1d::ChannelsLastBackwardSpec& spec,
                                                                                 int device_num,
                                                                                 std::optional<bool> split) {
    const DirectConv1d::ChannelsLastBackwardPlan plan = DirectConv1d::planChannelsLastBackward(spec, split);
    if (plan.preactivation_gradient.has_value()) {
        preactivation_gradient_ = std::make_unique<ChannelsLastDirectConv1dForward>(plan.preactivation_gradient.value(), device_num);
        source_ += preactivation_gradient_->source();
    }
    if (plan.input_gradient.has_value()) {
        input_gradient_ = std::make_unique<ChannelsLastDirectConv1dForward>(plan.input_gradient.value(), device_num);
        source_ += input_gradient_->source();
    }
    for (const DirectConv1d::ChannelsLastBackwardSpec& gradient : plan.gradients) {
        gradients_.push_back(std::make_unique<ChannelsLastDirectConv1dBackward>(gradient, device_num));
        source_ += gradients_.back()->source();
    }
}

uint64_t ChannelsLastDirectConv1dBackwardKernels::preactivationGradientElements(uint64_t active_rows) const {
    if (!preactivation_gradient_) return 0;
    const DirectConv1d::ChannelsLastForwardSpec& dz = preactivation_gradient_->spec();
    if (active_rows > (1ULL << 60) / (dz.channels * dz.output_width)) throw std::invalid_argument("Direct conv1d: too many active elements.");
    return (active_rows * dz.output_width * dz.channels + 3) / 4 * 4;  // the sums behind it start on 16 bytes
}

uint64_t ChannelsLastDirectConv1dBackwardKernels::scratchElements(uint64_t active_rows) const {
    uint64_t sums = 0;  // one kernel's at a time
    for (const auto& gradient : gradients_) sums = std::max(sums, gradient->scratchElements(active_rows));
    return preactivationGradientElements(active_rows) + sums;
}

void ChannelsLastDirectConv1dBackwardKernels::run(const Tensor& x,
                                                  const Tensor& dy,
                                                  const Tensor& filter,
                                                  const std::vector<Tensor>& channel_operands,
                                                  Tensor& dx,
                                                  Tensor& dw,
                                                  Tensor& dbias,
                                                  const TensorSpan& scratch,
                                                  uint64_t active_rows,
                                                  Stream& stream) const {
    if (active_rows == 0) return;
    TensorSpan dz = dy, sums = scratch;
    if (const uint64_t elements = preactivationGradientElements(active_rows); elements != 0) {
        if (!scratch.isInitialized() || scratch.getDataType() != DataType::FP32 || scratch.count < scratchElements(active_rows))
            throw std::invalid_argument("Direct conv1d: scratch is smaller than the backward's kernels need.");
        dz = TensorSpan(scratch.tensor, scratch.offset, elements);
        sums = TensorSpan(scratch.tensor, scratch.offset + elements, scratch.count - elements);
        preactivation_gradient_->run(x, filter, channel_operands, dz, active_rows, stream, {dy});
    }
    if (input_gradient_) input_gradient_->run(dz, filter, {}, dx, active_rows, stream);
    for (const auto& gradient : gradients_) gradient->run(x, dz, filter, channel_operands, dx, dw, dbias, sums, active_rows, stream);
}

DenseDirectConv1dBackward::DenseDirectConv1dBackward(const DirectConv1d::DenseBackwardSpec& spec, int device_num)
    : spec_(spec), source_(DirectConv1d::emitDenseBackward(spec)), device_num_(device_num) {
    const auto compileMain = [&]() {
        return compileKernel(source_.source, source_.kernel_name, static_cast<uint32_t>(3 + spec_.forward.epilogue.channel_operands.size()),
                             device_num, source_.threads_per_block);
    };
    try {
        kernel_ = compileMain();
    } catch (const NoResidentBlocks&) {
        // A whole row of up to 512 strands is one block, which leaves a thread 128 registers; many taps in FP32 need
        // more (63 taps at 2048 wide, found by benchmarks/ConvolutionProductionBenchmark.cpp). Split rows into blocks
        // of 256 then, keeping the neighbours' form where it still exists.
        if (source_.threads_per_block <= 256) throw;
        spec_.max_block_threads = 256;
        if (spec_.neighbors == DirectConv1d::Neighbors::SHARED && !DirectConv1d::sharedNeighborsApply(spec_))
            spec_.neighbors = DirectConv1d::Neighbors::RECOMPUTE;
        source_ = DirectConv1d::emitDenseBackward(spec_);
        kernel_ = compileMain();
    }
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

uint32_t directConvRegisterTrim() {
    const uint32_t set = register_trim_for_tests.load();
    if (set != 0) return set - 1U;
    static const uint32_t from_environment = parseDirectConvRegisterTrim(std::getenv("THOR_DIRECT_CONV_REGISTER_TRIM"));
    return from_environment;
}

void setDirectConvRegisterTrimForTests(std::optional<uint32_t> reach) {
    if (reach.has_value() && reach.value() > kDirectConvRegisterTrimMaxReach)
        throw std::invalid_argument("A direct kernel's register trim reaches 0 ... 16.");
    register_trim_for_tests.store(reach.has_value() ? 1U + reach.value() : 0U);
}

}  // namespace ThorImplementation
