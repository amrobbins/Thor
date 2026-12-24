#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"

#include "Utilities/Common/DeviceMathSource.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSource.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaSourceEmitter.h"
#include "Utilities/Expression/FusedEquation.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace std;

namespace ThorImplementation {

namespace {

void enforceFusedFastPathGate(std::string_view path, std::optional<uint32_t> required, uint32_t selected) {
    if (!required.has_value() || selected >= required.value()) {
        return;
    }
    throw std::runtime_error(
        "Fused fast-path gate: ordinary eligible " + std::string(path) + " stage requires at least " +
        std::to_string(required.value()) + " elements/thread, but dispatch selected " + std::to_string(selected) +
        ". Update the fast path or explicitly narrow the gate only with benchmark evidence.");
}

}  // namespace

#define NVRTC_CHECK(call)                                                                                                      \
    do {                                                                                                                       \
        nvrtcResult err__ = (call);                                                                                            \
        if (err__ != NVRTC_SUCCESS) {                                                                                          \
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + #call + " failed with " + \
                                     nvrtcGetErrorString(err__) + " (" + std::to_string(static_cast<int>(err__)) + ")");       \
        }                                                                                                                      \
    } while (0)

static std::string getNvrtcProgramLog(nvrtcProgram prog) {
    size_t log_size = 0;
    nvrtcResult size_res = nvrtcGetProgramLogSize(prog, &log_size);
    if (size_res != NVRTC_SUCCESS) {
        return std::string("<failed to query NVRTC log size: ") + nvrtcGetErrorString(size_res) + ">";
    }

    if (log_size <= 1) {
        return "";
    }

    std::string log(log_size, '\0');
    nvrtcResult log_res = nvrtcGetProgramLog(prog, log.data());
    if (log_res != NVRTC_SUCCESS) {
        return std::string("<failed to fetch NVRTC log: ") + nvrtcGetErrorString(log_res) + ">";
    }

    return log;
}

static nvrtcResult nvrtcCompileProgramChecked(
    nvrtcProgram prog, int num_options, const char* const* options, const char* call_text, const char* file, int line) {
    nvrtcResult res = nvrtcCompileProgram(prog, num_options, options);
    if (res == NVRTC_SUCCESS) {
        return res;
    }

    const std::string log = getNvrtcProgramLog(prog);

    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + call_text + " failed with " +
                             nvrtcGetErrorString(res) + " (" + std::to_string(static_cast<int>(res)) + ")" +
                             (log.empty() ? "" : "\n" + log));
}

#define NVRTC_COMPILE_CHECK(prog, num_options, options) \
    nvrtcCompileProgramChecked(                         \
        (prog), (num_options), (options), "nvrtcCompileProgram(" #prog ", " #num_options ", " #options ")", __FILE__, __LINE__)

// The fused-kernel cache. A kernel is identified by what NVRTC compiles and where it is loaded: its emitted source,
// the target arch, the compile flags and the device. Nothing about the graph it came from (value ids, node indices,
// input names) is part of the key, so the same stage in every layer compiles once per device.
namespace {
struct FusedKernelCacheKey {
    std::string cuda_src;
    int sm_major = 0;
    int sm_minor = 0;
    int device_num = 0;
    bool use_fast_math = false;
    unsigned int stochastic_rounding = 0;

    bool operator==(const FusedKernelCacheKey& other) const = default;
};

struct FusedKernelCacheKeyHash {
    std::size_t operator()(const FusedKernelCacheKey& k) const noexcept {
        std::size_t h = std::hash<std::string>{}(k.cuda_src);
        hashCombine(h, std::hash<int>{}(k.sm_major));
        hashCombine(h, std::hash<int>{}(k.sm_minor));
        hashCombine(h, std::hash<int>{}(k.device_num));
        hashCombine(h, std::hash<bool>{}(k.use_fast_math));
        hashCombine(h, std::hash<unsigned int>{}(k.stochastic_rounding));
        return h;
    }
};
}  // namespace

static LruCacheThreadSafe<FusedKernelCacheKey, shared_ptr<const FusedKernelBinary>, FusedKernelCacheKeyHash> fusedKernelCache(10'000);

#ifndef THOR_CUDA_CCCL_INCLUDE_DIR
#define THOR_CUDA_CCCL_INCLUDE_DIR ""
#endif

#ifndef THOR_NVRTC_BUNDLED_HEADERS_DIR
#define THOR_NVRTC_BUNDLED_HEADERS_DIR ""
#endif

string EquationCompiler::getCudaIncludeDir() {
    if (const char* p = std::getenv("THOR_CUDA_INCLUDE_DIR")) {
        if (*p)
            return std::string(p);
    }

    if (std::string(THOR_CUDA_INCLUDE_DIR).empty() == false) {
        return THOR_CUDA_INCLUDE_DIR;  // compile-time fallback from CMake
    }

    if (const char* p = std::getenv("CUDA_HOME")) {
        return std::string(p) + "/include";
    }

    if (const char* p = std::getenv("CUDA_PATH")) {
        return std::string(p) + "/include";
    }

    return "";
}

vector<string> EquationCompiler::getCudaIncludeDirs() {
    vector<string> include_dirs;

    auto add_unique = [&include_dirs](const string& dir) {
        if (dir.empty())
            return;
        if (std::find(include_dirs.begin(), include_dirs.end(), dir) == include_dirs.end())
            include_dirs.push_back(dir);
    };

    add_unique(getCudaIncludeDir());

    if (const char* p = std::getenv("THOR_CUDA_CCCL_INCLUDE_DIR")) {
        if (*p)
            add_unique(std::string(p));
    }

    add_unique(THOR_CUDA_CCCL_INCLUDE_DIR);  // compile-time fallback from CMake

    return include_dirs;
}

string EquationCompiler::getNvrtcBundledHeadersDir() {
    if (const char* p = std::getenv("THOR_NVRTC_BUNDLED_HEADERS_DIR")) {
        if (*p)
            return std::string(p);
    }

    if (std::string(THOR_NVRTC_BUNDLED_HEADERS_DIR).empty() == false) {
        return THOR_NVRTC_BUNDLED_HEADERS_DIR;
    }

    return "";
}

void ensureCudaContextCurrent(int device_num) {
    CU_CHECK(cuInit(0));

    CUdevice device;
    CU_CHECK(cuDeviceGet(&device, device_num));

    CUcontext ctx = nullptr;
    CU_CHECK(cuCtxGetCurrent(&ctx));

    if (ctx == nullptr) {
        CUcontext primary;
        CU_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
        CU_CHECK(cuCtxSetCurrent(primary));
        ScopedGpu::noteCurrentDevice(device_num);
        return;
    }

    CUdevice currentDevice;
    CU_CHECK(cuCtxGetDevice(&currentDevice));
    if ((int)currentDevice != device_num) {
        CUcontext primary;
        CU_CHECK(cuDevicePrimaryCtxRetain(&primary, device));
        CU_CHECK(cuCtxSetCurrent(primary));
        ScopedGpu::noteCurrentDevice(device_num);
    }
}

// THOR_FUSED_KERNEL_DUMP=<directory>: every fused kernel compiled is written there as it is loaded: its source
// (<kernel>.<hash>.cu), its device code (.cubin, which cuobjdump -sass lists) and what the device holds of it
// (.occupancy: registers a thread, local bytes, blocks of 256 threads an SM holds, SMs). The hash is of what the kernel
// was compiled from. benchmarks/fused_kernel_sass.py turns the directory into SASS listings and a summary. For reading
// what the compiler made of a kernel; nothing else reads the files.
static void dumpFusedKernel(const string& cuda_src,
                            const string& kernel_name,
                            const EquationSignature& sig,
                            const vector<char>& cubin,
                            CUfunction kernel) {
    const char* directory = std::getenv("THOR_FUSED_KERNEL_DUMP");
    if (directory == nullptr || directory[0] == '\0')
        return;
    std::filesystem::create_directories(directory);
    char hash[17];
    const string key = cuda_src + "|sm" + std::to_string(sig.sm_major) + std::to_string(sig.sm_minor) +
                       (sig.use_fast_math ? "|fast" : "") + (sig.stochastic_rounding ? "|sr" : "");
    std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(std::hash<string>{}(key)));
    const string stem = (std::filesystem::path(directory) / (kernel_name + "." + hash)).string();
    auto write = [](const string& path, const char* data, size_t bytes) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(data, static_cast<std::streamsize>(bytes));
        file.close();
        if (!file)
            throw std::runtime_error("Could not write " + path + " (THOR_FUSED_KERNEL_DUMP).");
    };
    write(stem + ".cu", cuda_src.data(), cuda_src.size());
    write(stem + ".cubin", cubin.data(), cubin.size());
    int registers = 0;
    int local_bytes = 0;
    int blocks_per_sm = 0;
    int sm_count = 0;
    CU_CHECK(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));
    CU_CHECK(cuFuncGetAttribute(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, 256, 0));
    CUdevice device;
    CU_CHECK(cuDeviceGet(&device, sig.device_num));
    CU_CHECK(cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
    const string occupancy = "registers=" + std::to_string(registers) + "\nlocal_bytes=" + std::to_string(local_bytes) +
                             "\nblocks_per_sm=" + std::to_string(blocks_per_sm) + "\nsm_count=" + std::to_string(sm_count) +
                             "\nthreads_per_block=256\n";
    write(stem + ".occupancy", occupancy.data(), occupancy.size());
}

shared_ptr<const FusedKernelBinary> EquationCompiler::loadFusedKernel(const string& cuda_src,
                                                                     const string& kernel_name,
                                                                     const EquationSignature& sig) {
    FusedKernelCacheKey key{cuda_src, sig.sm_major, sig.sm_minor, sig.device_num, sig.use_fast_math, sig.stochastic_rounding};
    optional<shared_ptr<const FusedKernelBinary>> hit = fusedKernelCache.get(key);
    if (hit.has_value()) {
        return hit.value();
    }

    vector<char> ltoir = compileToLtoIr(cuda_src, kernel_name, sig);
    vector<char> cubin = linkToCubin(ltoir, sig);
    auto binary = make_shared<FusedKernelBinary>();
    {
        // Lazy loading allocates at cuModuleGetFunction, so the census measures both.
        ThorImplementation::ScopedGpuModuleLoadMeasurement moduleLoadMeasurement;
        binary->module = LoadedCudaModule::load(cubin, sig.device_num);
        binary->kernel = binary->module.function(kernel_name.c_str());
    }
    dumpFusedKernel(cuda_src, kernel_name, sig, cubin, binary->kernel);
    shared_ptr<const FusedKernelBinary> loaded = std::move(binary);
    fusedKernelCache.put(std::move(key), loaded);
    return loaded;
}

// A stage's compiled equation: its own launch metadata around a (possibly shared) loaded kernel.
static shared_ptr<CompiledEquation> makeCompiledEquation(shared_ptr<const FusedKernelBinary> binary,
                                                         const string& kernel_name,
                                                         std::vector<NamedInput::Kind> input_kinds,
                                                         const std::vector<DataType>& input_dtypes,
                                                         const std::vector<DataType>& output_dtypes,
                                                         int device_num) {
    auto out = make_shared<CompiledEquation>();
    out->kernel = binary->kernel;
    out->binary = std::move(binary);
    out->kernel_name = kernel_name;
    out->input_kinds = std::move(input_kinds);
    out->input_dtypes = input_dtypes;
    out->output_dtypes = output_dtypes;
    out->deviceNum = device_num;
    return out;
}

// The launch a kernel form needs (CudaSourceEmitter::select*Form), copied onto the stage's compiled equation.
static void applyKernelFormLaunch(CompiledEquation& compiled, const FusedKernelFormSelection& selection) {
    compiled.launch_kind = selection.launch_kind;
    compiled.elements_per_thread = selection.elements_per_thread;
    compiled.num_broadcast_groups = selection.num_broadcast_groups;
    compiled.tiled_transpose_pack_scalars = selection.tiled_transpose_pack_scalars;
    compiled.uses_uint32_numel_arg = selection.uses_uint32_numel_arg;
    compiled.uses_uint32_tiled_transpose_index_math = selection.uses_uint32_tiled_transpose_index_math;
}

static std::vector<DataType> collectCompiledInputDTypes(const PhysicalExpression& expr) {
    std::vector<DataType> input_dtypes(expr.numInputs(), DataType::FP32);
    std::vector<uint8_t> seen(expr.numInputs(), 0);

    for (const ExprNode& node : expr.nodes) {
        if (!isInputOp(node.op)) {
            continue;
        }
        if (!node.input_tensor_dtype.has_value()) {
            throw runtime_error("Fused stage input node is missing resolved input_tensor_dtype.");
        }
        if (node.input_slot >= input_dtypes.size()) {
            throw runtime_error("Input slot out of range while collecting compiled input dtypes.");
        }

        const DataType dtype = node.input_tensor_dtype.value();
        if (seen[node.input_slot]) {
            if (input_dtypes[node.input_slot] != dtype) {
                throw runtime_error("Inconsistent fused stage input dtype for local input slot.");
            }
        } else {
            input_dtypes[node.input_slot] = dtype;
            seen[node.input_slot] = 1;
        }
    }

    for (uint32_t slot = 0; slot < input_dtypes.size(); ++slot) {
        if (!seen[slot]) {
            throw runtime_error("Unused or unresolved fused stage input slot.");
        }
    }

    return input_dtypes;
}

static std::vector<DataType> collectCompiledOutputDTypes(const PhysicalExecutionStage& stage) {
    std::vector<DataType> output_dtypes;
    output_dtypes.reserve(stage.outputs.size());

    for (const CompiledStageOutput& output : stage.outputs) {
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw runtime_error("Stage output local_node_idx out of range while collecting output dtypes.");
        }
        const ExprNode& node = stage.expr.nodes[output.local_node_idx];
        if (!node.output_dtype.has_value()) {
            throw runtime_error("Fused stage output node is missing resolved output_dtype.");
        }
        output_dtypes.push_back(node.output_dtype.value());
    }

    return output_dtypes;
}

static bool stageHasTransposedMaterializedOutput(const std::vector<CompiledStageOutput>& outputs) {
    return std::any_of(outputs.begin(), outputs.end(), [](const CompiledStageOutput& output) {
        return output.materialized_layout == MaterializedTensorLayout::Transposed;
    });
}

// The JIT's target for a device: compute_<major><minor> / sm_<major><minor>, with the arch-specific "a" suffix where it
// adds instructions Thor uses (Rounding.h's cvt.rs on B200 / B300), so JIT kernels take the hardware path there.
static string jitArchitecture(const EquationSignature& sig) {
    string arch = to_string(sig.sm_major) + to_string(sig.sm_minor);
    if (thor::rounding::architectureHasStochasticRounding(sig.sm_major, sig.sm_minor))
        arch += "a";
    return arch;
}

vector<char> EquationCompiler::linkToCubin(const vector<char>& ltoir, const EquationSignature& sig, uint32_t max_registers) {
    string arch = "-arch=sm_" + jitArchitecture(sig);
    const string register_cap = "-maxrregcount=" + to_string(max_registers);

    vector<const char*> opts = {arch.c_str(), "-lto", "-O3"};
    if (max_registers != 0)
        opts.push_back(register_cap.c_str());

    nvJitLinkHandle handle;
    NVJITLINK_CHECK(handle, nvJitLinkCreate(&handle, static_cast<uint32_t>(opts.size()), opts.data()));

    NVJITLINK_CHECK(handle, nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, (void*)ltoir.data(), ltoir.size(), "fused.ltoir"));

    NVJITLINK_CHECK(handle, nvJitLinkComplete(handle));

    size_t cubin_size = 0;
    NVJITLINK_CHECK(handle, nvJitLinkGetLinkedCubinSize(handle, &cubin_size));
    vector<char> cubin(cubin_size);
    NVJITLINK_CHECK(handle, nvJitLinkGetLinkedCubin(handle, cubin.data()));

    nvJitLinkDestroy(&handle);
    return cubin;
}

constexpr bool PRINT_KERNELS = false;

vector<char> EquationCompiler::compileToLtoIr(const string& src, const string& kernel_name, const EquationSignature& sig) {
    if (PRINT_KERNELS) {
        printf("%s\n", src.c_str());
        fflush(stdout);
    }

    // Every JIT program can #include "thor/Rounding.h" and "thor/Math.h": the compiled kernels' rounding rules and device
    // math functions, embedded at build time.
    nvrtcProgram prog;
    const char* headerSources[] = {thor::rounding::kHeaderSource, thor::math::kHeaderSource};
    const char* headerNames[] = {thor::rounding::kHeaderIncludeName, thor::math::kHeaderIncludeName};
    NVRTC_CHECK(nvrtcCreateProgram(&prog, src.c_str(), "fused.cu", 2, headerSources, headerNames));

    string arch = "--gpu-architecture=compute_" + jitArchitecture(sig);

    vector<string> option_strings = {arch, "-dlto", "--std=c++23", "-fmad=true"};

    // Thor's stochastic-rounding setting, as the signature holds it, for thor/Rounding.h's to*Stochastic functions.
    option_strings.emplace_back("-DTHOR_STOCHASTIC_ROUNDING_SETTING=1");
    const auto stochasticOption = [&](const char* name, unsigned int bit) {
        option_strings.emplace_back(std::string("-DTHOR_STOCHASTIC_ROUNDING_") + name + "=" + ((sig.stochastic_rounding & bit) != 0 ? "1" : "0"));
    };
    stochasticOption("BF16", thor::rounding::kStochasticRoundingBf16);
    stochasticOption("FP16", thor::rounding::kStochasticRoundingFp16);
    stochasticOption("E4M3", thor::rounding::kStochasticRoundingE4m3);
    stochasticOption("E5M2", thor::rounding::kStochasticRoundingE5m2);

    const string bundled_headers_dir = getNvrtcBundledHeadersDir();
    if (!bundled_headers_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(bundled_headers_dir, ec);
        if (ec) {
            throw runtime_error("Failed to create NVRTC bundled CUDA headers directory " + bundled_headers_dir + ": " + ec.message());
        }
        option_strings.emplace_back("--use-bundled-headers=" + bundled_headers_dir);
    } else {
        const vector<string> cuda_include_dirs = getCudaIncludeDirs();
        for (const string& include_dir : cuda_include_dirs)
            option_strings.emplace_back(std::string("--include-path=") + include_dir);
    }

    if (sig.use_fast_math)
        option_strings.emplace_back("--use_fast_math");

    vector<const char*> opts;
    opts.reserve(option_strings.size());
    for (const string& option : option_strings)
        opts.push_back(option.c_str());

    NVRTC_COMPILE_CHECK(prog, (int)opts.size(), opts.data());

    size_t lto_size = 0;
    NVRTC_CHECK(nvrtcGetLTOIRSize(prog, &lto_size));
    vector<char> ltoir(lto_size);
    NVRTC_CHECK(nvrtcGetLTOIR(prog, ltoir.data()));

    NVRTC_CHECK(nvrtcDestroyProgram(&prog));
    return ltoir;
}

static void stampDeviceRuntimeExtentOccupancyGrid(const std::shared_ptr<CompiledEquation>& compiled) {
    if (!compiled->uses_device_runtime_extent || compiled->launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose) {
        return;
    }
    if (compiled->kernel == nullptr) {
        throw std::runtime_error("Cannot stamp ragged fused occupancy grid without a loaded CUDA kernel.");
    }

    constexpr int FLAT_BLOCK_THREADS = 256;
    int active_blocks_per_sm = 0;
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm, compiled->kernel, FLAT_BLOCK_THREADS, 0));
    if (active_blocks_per_sm <= 0) {
        throw std::runtime_error("Ragged fused occupancy query returned no active blocks per multiprocessor.");
    }

    int multiprocessor_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, compiled->deviceNum));
    if (multiprocessor_count <= 0) {
        throw std::runtime_error("CUDA reported no multiprocessors while stamping ragged fused occupancy grid.");
    }

    const uint64_t grid_blocks =
        static_cast<uint64_t>(active_blocks_per_sm) * static_cast<uint64_t>(multiprocessor_count);
    if (grid_blocks == 0 || grid_blocks > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("Ragged fused occupancy grid exceeds the supported launch range.");
    }
    compiled->device_runtime_extent_occupancy_grid_blocks = static_cast<uint32_t>(grid_blocks);
}

static std::optional<RaggedRuntimeExtentSource> expressionDeviceRaggedRuntimeExtentSource(
    const PhysicalExpression& expr) {
    std::optional<RaggedRuntimeExtentSource> source;
    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT ||
            node.ragged_runtime_extent_source == RaggedRuntimeExtentSource::HOST_EXTENT) {
            continue;
        }
        if (!source.has_value()) {
            source = node.ragged_runtime_extent_source;
        } else if (source.value() != node.ragged_runtime_extent_source) {
            throw std::runtime_error(
                "one fused kernel cannot combine different ragged runtime-extent physical sources.");
        }
    }
    return source;
}

shared_ptr<CompiledEquation> EquationCompiler::compileFusedStage(const PhysicalExecutionStage& stage,
                                                                 const EquationSignature& sig,
                                                                 bool use_uint32_index_math) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw runtime_error("compileFusedStage called on non-fused stage.");
    }

    ensureCudaContextCurrent(sig.device_num);

    const FusedKernelFormSelection selection = CudaSourceEmitter::selectFlatForm(stage, use_uint32_index_math);
    enforceFusedFastPathGate("flat", CudaSourceEmitter::fusedGateRequiredFlatElementsPerThread(stage), selection.elements_per_thread);

    std::vector<NamedInput::Kind> input_kinds;
    input_kinds.reserve(stage.expr.inputs.size());
    for (const NamedInput& input : stage.expr.inputs) {
        input_kinds.push_back(input.kind);
    }
    const std::vector<DataType> input_dtypes = collectCompiledInputDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectCompiledOutputDTypes(stage);

    const std::optional<RaggedRuntimeExtentSource> device_ragged_runtime_extent_source =
        expressionDeviceRaggedRuntimeExtentSource(stage.expr);
    const bool uses_device_ragged_runtime_extent = device_ragged_runtime_extent_source.has_value();

    // RoPE/logical-index operations and an internally fused STRIDED_VIEW need runtime
    // output dimensions to compute logical coordinates, so they are launched through
    // the specialized-broadcast path.  Ragged runtime extent remains unsupported for
    // the general index-aware family, but a STRIDED_VIEW-only shape mapping is safe:
    // emitIndexMappedSpecializedBroadcast applies the view's affine index mapping while
    // the ragged runtime extent limits the launch to the authoritative active prefix.
    if (selection.compiled_at_stamp) {
        if (uses_device_ragged_runtime_extent && expressionNeedsOutputCoordinates(stage.expr)) {
            throw std::runtime_error(
                "ragged runtime extent is not supported with index-aware fused operations other than strided views.");
        }
        // No kernel yet: the stamp compiles it with the output dimensions (compileSpecializedBroadcastStage).
        auto compiled = std::make_shared<CompiledEquation>();
        compiled->kernel_name = "fused_kernel";
        compiled->deviceNum = sig.device_num;
        compiled->input_kinds = std::move(input_kinds);
        compiled->input_dtypes = input_dtypes;
        compiled->output_dtypes = output_dtypes;
        compiled->launch_kind = CompiledEquation::LaunchKind::BroadcastGrouped;
        compiled->elements_per_thread = 1;
        compiled->uses_uint32_numel_arg = false;
        compiled->uses_device_runtime_extent = uses_device_ragged_runtime_extent;
        if (device_ragged_runtime_extent_source.has_value())
            compiled->device_runtime_extent_source = device_ragged_runtime_extent_source.value();
        return compiled;
    }

    string kernel_name = "fused_kernel";
    const std::string cuda_src = CudaSourceEmitter::emitFlat(stage, selection, kernel_name);
    auto compiled = makeCompiledEquation(loadFusedKernel(cuda_src, kernel_name, sig),
                                         kernel_name,
                                         std::move(input_kinds),
                                         input_dtypes,
                                         output_dtypes,
                                         sig.device_num);
    applyKernelFormLaunch(*compiled, selection);
    compiled->uses_device_runtime_extent = uses_device_ragged_runtime_extent;
    if (device_ragged_runtime_extent_source.has_value())
        compiled->device_runtime_extent_source = device_ragged_runtime_extent_source.value();
    stampDeviceRuntimeExtentOccupancyGrid(compiled);
    return compiled;
}

// One launch per broadcast group (CompiledEquation::group_launches): each group's outputs compiled as a stage of their
// own, over the same expression and inputs.
static shared_ptr<CompiledEquation> compileOneLaunchPerBroadcastGroup(const CompiledExecutionStage& stage,
                                                                      const EquationSignature& sig,
                                                                      const std::vector<SpecializedBroadcastGroup>& groups) {
    auto compiled = std::make_shared<CompiledEquation>();
    compiled->kernel_name = "fused_kernel_groups";
    compiled->deviceNum = sig.device_num;
    for (const NamedInput& input : stage.expr.inputs) {
        compiled->input_kinds.push_back(input.kind);
    }
    compiled->input_dtypes = collectCompiledInputDTypes(stage.expr);
    for (const CompiledStageOutput& output : stage.outputs) {
        if (output.local_node_idx >= stage.expr.nodes.size() || !stage.expr.nodes[output.local_node_idx].output_dtype.has_value()) {
            throw std::runtime_error("A per-group launch's stage output has no resolved output dtype.");
        }
        compiled->output_dtypes.push_back(stage.expr.nodes[output.local_node_idx].output_dtype.value());
    }
    compiled->launch_kind = CompiledEquation::LaunchKind::BroadcastGrouped;
    compiled->num_broadcast_groups = static_cast<uint32_t>(groups.size());
    for (const SpecializedBroadcastGroup& group : groups) {
        std::vector<CompiledStageOutput> group_outputs;
        SpecializedBroadcastGroup own_group = group;
        own_group.output_indices.clear();
        for (uint32_t output_idx : group.output_indices) {
            own_group.output_indices.push_back(static_cast<uint32_t>(group_outputs.size()));
            group_outputs.push_back(stage.outputs.at(output_idx));
        }
        CompiledExecutionStage group_stage(stage.expr, std::shared_ptr<CompiledEquation>(), stage.input_value_ids, std::move(group_outputs),
                                           stage.parameter_fan_overrides, stage.logical_node_multiplicities);
#ifdef THOR_DEBUG
        group_stage.execution_provenance = stage.execution_provenance;
#endif
        compiled->group_launches.push_back(CompiledEquation::GroupLaunch{
            .equation = EquationCompiler::compileSpecializedBroadcastStage(group_stage, sig, {own_group}),
            .output_indices = group.output_indices,
        });
    }
    return compiled;
}

shared_ptr<CompiledEquation> EquationCompiler::compileSpecializedBroadcastStage(const CompiledExecutionStage& stage,
                                                                                const EquationSignature& sig,
                                                                                const std::vector<SpecializedBroadcastGroup>& groups) {
    if (stage.kind != CompiledExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("compileSpecializedBroadcastStage called on non-fused stage.");
    }
    if (groups.empty()) {
        throw std::runtime_error("compileSpecializedBroadcastStage requires at least one broadcast group.");
    }
    if (CudaSourceEmitter::broadcastGroupsNeedSeparateLaunches(stage, groups)) {
        return compileOneLaunchPerBroadcastGroup(stage, sig, groups);
    }

    const std::optional<RaggedRuntimeExtentSource> device_ragged_runtime_extent_source =
        expressionDeviceRaggedRuntimeExtentSource(stage.expr);
    const bool uses_device_ragged_runtime_extent = device_ragged_runtime_extent_source.has_value();

    ensureCudaContextCurrent(sig.device_num);

    const FusedKernelFormSelection selection = CudaSourceEmitter::selectBroadcastForm(stage, groups);
    enforceFusedFastPathGate("specialized broadcast",
                             CudaSourceEmitter::fusedGateRequiredSpecializedBroadcastElementsPerThread(stage, groups),
                             selection.elements_per_thread);

    const std::string kernel_name = "fused_kernel";
    const std::string cuda_src = CudaSourceEmitter::emitSpecializedBroadcast(stage, groups, selection, kernel_name);

    std::vector<NamedInput::Kind> input_kinds;
    input_kinds.reserve(stage.expr.inputs.size());
    for (const NamedInput& input : stage.expr.inputs) {
        input_kinds.push_back(input.kind);
    }
    const std::vector<DataType> input_dtypes = collectCompiledInputDTypes(stage.expr);
    std::vector<DataType> output_dtypes;
    output_dtypes.reserve(stage.outputs.size());
    for (const CompiledStageOutput& output : stage.outputs) {
        if (output.local_node_idx >= stage.expr.nodes.size()) {
            throw std::runtime_error("Stage output local_node_idx out of range.");
        }
        const ExprNode& node = stage.expr.nodes[output.local_node_idx];
        if (!node.output_dtype.has_value()) {
            throw std::runtime_error("Specialized broadcast output node missing resolved output_dtype.");
        }
        output_dtypes.push_back(node.output_dtype.value());
    }

    shared_ptr<CompiledEquation> compiled = makeCompiledEquation(loadFusedKernel(cuda_src, kernel_name, sig),
                                                                 kernel_name,
                                                                 std::move(input_kinds),
                                                                 input_dtypes,
                                                                 output_dtypes,
                                                                 sig.device_num);
    applyKernelFormLaunch(*compiled, selection);
    compiled->uses_device_runtime_extent = uses_device_ragged_runtime_extent;
    if (device_ragged_runtime_extent_source.has_value())
        compiled->device_runtime_extent_source = device_ragged_runtime_extent_source.value();
    if (selection.form == FusedKernelForm::BroadcastTiledLogicalTransposeConsumer) {
        // Test metadata for the consumer lowering; the launcher does not read it.
        compiled->uses_tiled_logical_transpose_consumer = true;
        compiled->tiled_logical_transpose_slot_bytes = CudaSourceEmitter::tiledLogicalTransposeConsumerSlotBytes(stage, groups);
        compiled->tiled_logical_transpose_dense_packed_input_load_count =
            CudaSourceEmitter::tiledLogicalTransposeConsumerDensePackedInputLoadCount(stage, groups);
        compiled->tiled_logical_transpose_vectorized_output_count =
            CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(stage, groups);
    }

    stampDeviceRuntimeExtentOccupancyGrid(compiled);
    return compiled;
}

}  // namespace ThorImplementation
