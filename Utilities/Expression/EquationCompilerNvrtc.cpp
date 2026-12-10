#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"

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
        "FUSED-GATE: ordinary eligible " + std::string(path) + " stage requires at least " +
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

// Structural canonicalization below is an implementation-cache key only. Planner
// runtime value identity is established separately from PhysicalExpression node ids
// and must never be inferred from cache-key equality.
static LruCacheThreadSafe<EquationCacheKey, shared_ptr<CompiledEquation>> compiledEquationCache(10'000);

static shared_ptr<CompiledEquation> cacheLookup(const EquationCacheKey& key) {
    optional<shared_ptr<CompiledEquation>> hit = compiledEquationCache.get(key);
    if (hit.has_value()) {
        return hit.value();
    }
    return nullptr;
}

static void cacheInsert(const EquationCacheKey& key, shared_ptr<CompiledEquation>& compiledEquation) {
    compiledEquationCache.put(key, compiledEquation);
}

// static unordered_map<std::string, shared_ptr<CompiledEquation>> specializedBroadcastCache;
static LruCacheThreadSafe<std::string, shared_ptr<CompiledEquation>> specializedBroadcastCache(10'000);

static std::string makeSpecializedBroadcastCacheKey(const std::string& cuda_src, const EquationSignature& sig) {
    std::string key;
    key.reserve(cuda_src.size() + 128);
    key += "|sm=" + std::to_string(sig.sm_major) + std::to_string(sig.sm_minor);
    key += "|dev=" + std::to_string(sig.device_num);
    key += "|fast=" + std::to_string(sig.use_fast_math ? 1 : 0);
    key += "|sr=" + std::to_string(sig.stochastic_rounding);
    key += "|src=";
    key += cuda_src;
    return key;
}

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

static bool expressionHasIndexAwareOps(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return node.op == ExprOp::ROPE || node.op == ExprOp::TRANSPOSE || node.op == ExprOp::TAKE_ALONG_AXIS;
    });
}

static bool expressionHasStridedViewOp(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return node.op == ExprOp::STRIDED_VIEW;
    });
}

shared_ptr<CompiledEquation> EquationCompiler::loadCubin(const EquationCacheKey& key,
                                                         const vector<char>& cubin,
                                                         const string& kernel_name,
                                                         const std::vector<NamedInput::Kind>& input_kinds,
                                                         const std::vector<DataType>& input_dtypes,
                                                         const std::vector<DataType>& output_dtypes,
                                                         int device_num) {
    CUmodule module;
    CUfunction fn;

    {
        // Lazy loading allocates at cuModuleGetFunction, so the census measures both.
        ThorImplementation::ScopedGpuModuleLoadMeasurement moduleLoadMeasurement;
        CU_CHECK(cuModuleLoadData(&module, cubin.data()));
        CU_CHECK(cuModuleGetFunction(&fn, module, kernel_name.c_str()));
    }

    auto out = make_shared<CompiledEquation>();
    out->key = key;
    out->module = module;
    out->kernel = fn;
    out->kernel_name = kernel_name;
    out->input_kinds = input_kinds;
    out->input_dtypes = input_dtypes;
    out->output_dtypes = output_dtypes;
    out->deviceNum = device_num;

    return out;
}

static std::vector<DataType> collectCompiledInputDTypes(const PhysicalExpression& expr) {
    std::vector<DataType> input_dtypes(expr.numInputs(), DataType::FP32);
    std::vector<uint8_t> seen(expr.numInputs(), 0);

    for (const ExprNode& node : expr.nodes) {
        if (node.op != ExprOp::INPUT && node.op != ExprOp::RUNTIME_SCALAR && node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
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

vector<char> EquationCompiler::linkToCubin(const vector<char>& ltoir, const EquationSignature& sig) {
    string arch = "-arch=sm_" + jitArchitecture(sig);

    const char* opts[] = {arch.c_str(), "-lto", "-O3"};

    nvJitLinkHandle handle;
    NVJITLINK_CHECK(handle, nvJitLinkCreate(&handle, 3, opts));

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

    // Every JIT program can #include "thor/Rounding.h": the compiled kernels' rounding rules, embedded at build time.
    nvrtcProgram prog;
    const char* headerSources[] = {thor::rounding::kHeaderSource};
    const char* headerNames[] = {thor::rounding::kHeaderIncludeName};
    NVRTC_CHECK(nvrtcCreateProgram(&prog, src.c_str(), "fused.cu", 1, headerSources, headerNames));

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

    cudaDeviceProp device_properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&device_properties, compiled->deviceNum));
    const int multiprocessor_count = device_properties.multiProcessorCount;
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

    const uint32_t selected_flat_elements_per_thread =
        stageHasTransposedMaterializedOutput(stage.outputs) ? 1u : CudaSourceEmitter::flatElementsPerThread(stage);
    enforceFusedFastPathGate(
        "flat", CudaSourceEmitter::fusedGateRequiredFlatElementsPerThread(stage), selected_flat_elements_per_thread);

    EquationCacheKey key(canonicalize(stage), sig, use_uint32_index_math);
    shared_ptr<CompiledEquation> hit = cacheLookup(key);
    if (hit)
        return hit;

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
    const bool has_general_index_aware_ops = expressionHasIndexAwareOps(stage.expr);
    const bool has_strided_view = expressionHasStridedViewOp(stage.expr);
    if (has_general_index_aware_ops || has_strided_view) {
        if (uses_device_ragged_runtime_extent && has_general_index_aware_ops) {
            throw std::runtime_error(
                "ragged runtime extent is not supported with index-aware fused operations other than strided views.");
        }
        auto compiled = std::make_shared<CompiledEquation>();
        compiled->key = key;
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
        cacheInsert(key, compiled);
        return compiled;
    }

    string kernel_name = "fused_kernel";
    const std::string cuda_src = CudaSourceEmitter::emitFlat(stage, kernel_name, use_uint32_index_math);

    vector<char> ltoir = compileToLtoIr(cuda_src, kernel_name, sig);
    vector<char> cubin = linkToCubin(ltoir, sig);
    auto compiled = loadCubin(key, cubin, kernel_name, input_kinds, input_dtypes, output_dtypes, sig.device_num);
    if (stageHasTransposedMaterializedOutput(stage.outputs)) {
        compiled->launch_kind = CompiledEquation::LaunchKind::FusedTiledTranspose;
        compiled->elements_per_thread = 1;
        compiled->tiled_transpose_pack_scalars = CudaSourceEmitter::tiledTransposePackScalars(stage);
        compiled->uses_uint32_numel_arg = false;
        compiled->uses_uint32_tiled_transpose_index_math = use_uint32_index_math;
    } else {
        compiled->elements_per_thread = selected_flat_elements_per_thread;
        compiled->uses_uint32_numel_arg = use_uint32_index_math;
    }
    compiled->uses_device_runtime_extent = uses_device_ragged_runtime_extent;
    if (device_ragged_runtime_extent_source.has_value())
        compiled->device_runtime_extent_source = device_ragged_runtime_extent_source.value();
    stampDeviceRuntimeExtentOccupancyGrid(compiled);

    cacheInsert(key, compiled);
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

    const std::optional<RaggedRuntimeExtentSource> device_ragged_runtime_extent_source =
        expressionDeviceRaggedRuntimeExtentSource(stage.expr);
    const bool uses_device_ragged_runtime_extent = device_ragged_runtime_extent_source.has_value();

    ensureCudaContextCurrent(sig.device_num);

    const uint32_t selected_specialized_elements_per_thread =
        CudaSourceEmitter::specializedBroadcastElementsPerThread(stage, groups);
    enforceFusedFastPathGate(
        "specialized broadcast",
        CudaSourceEmitter::fusedGateRequiredSpecializedBroadcastElementsPerThread(stage, groups),
        selected_specialized_elements_per_thread);

    const std::string kernel_name = "fused_kernel";
    const std::string cuda_src = CudaSourceEmitter::emitSpecializedBroadcast(stage, groups, kernel_name);

    const std::string cache_key = makeSpecializedBroadcastCacheKey(cuda_src, sig);
    optional<shared_ptr<CompiledEquation>> hit = specializedBroadcastCache.get(cache_key);
    if (hit.has_value()) {
        return hit.value();
    }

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

    std::vector<char> ltoir = compileToLtoIr(cuda_src, kernel_name, sig);
    std::vector<char> cubin = linkToCubin(ltoir, sig);

    shared_ptr<CompiledEquation> compiled = loadCubin(EquationCacheKey(canonicalize(stage.expr), sig),
                                                      cubin,
                                                      kernel_name,
                                                      input_kinds,
                                                      input_dtypes,
                                                      output_dtypes,
                                                      sig.device_num);
    compiled->uses_uint32_numel_arg = false;
    compiled->uses_device_runtime_extent = uses_device_ragged_runtime_extent;
    if (device_ragged_runtime_extent_source.has_value())
        compiled->device_runtime_extent_source = device_ragged_runtime_extent_source.value();

    if (stageHasTransposedMaterializedOutput(stage.outputs)) {
        compiled->launch_kind = CompiledEquation::LaunchKind::FusedTiledTranspose;
        compiled->elements_per_thread = 1u;
        compiled->tiled_transpose_pack_scalars = CudaSourceEmitter::tiledTransposePackScalars(stage);
        compiled->uses_uint32_tiled_transpose_index_math = CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath(groups);
    } else if (CudaSourceEmitter::specializedBroadcastUsesTiledLogicalTransposeConsumerLaunch(stage, groups)) {
        compiled->launch_kind = CompiledEquation::LaunchKind::FusedTiledTranspose;
        compiled->elements_per_thread = 1u;
        compiled->tiled_transpose_pack_scalars = CudaSourceEmitter::tiledLogicalTransposeConsumerPackScalars(stage, groups);
        compiled->uses_uint32_tiled_transpose_index_math = CudaSourceEmitter::specializedBroadcastUsesUInt32IndexMath(groups);
        compiled->uses_tiled_logical_transpose_consumer = true;
        compiled->tiled_logical_transpose_slot_bytes = CudaSourceEmitter::tiledLogicalTransposeConsumerSlotBytes(stage, groups);
        compiled->tiled_logical_transpose_dense_packed_input_load_count =
            CudaSourceEmitter::tiledLogicalTransposeConsumerDensePackedInputLoadCount(stage, groups);
        compiled->tiled_logical_transpose_vectorized_output_count =
            CudaSourceEmitter::tiledLogicalTransposeConsumerVectorizedOutputCount(stage, groups);
    } else {
        compiled->elements_per_thread = selected_specialized_elements_per_thread;

        if (groups.size() > 1) {
            compiled->launch_kind = CompiledEquation::LaunchKind::BroadcastGrouped;
            compiled->num_broadcast_groups = static_cast<uint32_t>(groups.size());
        }
    }

    stampDeviceRuntimeExtentOccupancyGrid(compiled);
    specializedBroadcastCache.put(cache_key, compiled);
    return compiled;
}

}  // namespace ThorImplementation
