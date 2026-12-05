#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#define THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/ExpressionTestHooks.h"
#undef THOR_EXPRESSION_TEST_HOOKS_IMPLEMENTATION
#include "Utilities/Expression/CudaKernelExpression.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/TensorOperations/Reduction/SegmentedReducer.h"
#include "Utilities/TensorOperations/Scan/ScanMinMaxBackward.h"
#include "Utilities/TensorOperations/Scan/SegmentedScan.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"
#include "Utilities/TensorOperations/Ragged/RaggedConv1dWidthCapacity.h"

#include "CudaSourceEmitter.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/RoundingSource.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

namespace ThorImplementation {

namespace {

bool experimentalCudnnAttentionSupportSurfaceProbeEnabled() {
    const char* value = std::getenv("THOR_EXPERIMENTAL_CUDNN_ATTENTION_SUPPORT_SURFACE");
    return value != nullptr && std::string_view(value) == "1";
}

bool experimentalCudnnRaggedBiasBackwardProbeEnabled() {
    const char* value = std::getenv("THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD");
    return (value != nullptr && std::string_view(value) == "1") || experimentalCudnnAttentionSupportSurfaceProbeEnabled();
}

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

static bool isThorCudnnConvolutionFloatingDType(DataType dtype) {
    switch (dtype) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
            return true;
        default:
            return false;
    }
}

static const char* thorCudnnConvolutionFloatingDTypesMessage() {
    return "supported Thor/cuDNN convolution floating dtypes are FP8_E4M3, FP8_E5M2, FP16, BF16, and FP32";
}

static bool convolutionComputeDTypeIsCompatibleWithTensorDTypes(const std::vector<DataType>& tensor_dtypes, DataType compute_dtype) {
    if (compute_dtype == DataType::TF32) {
        // TF32 is a compute-only opt-in for FP32 convolution tensors. It is not a
        // storage dtype and must not be used as a generic replacement for FP32
        // accumulation on FP16/BF16/FP8 inputs.
        return std::all_of(tensor_dtypes.begin(), tensor_dtypes.end(), [](DataType dtype) { return dtype == DataType::FP32; });
    }

    bool requires_fp32_compute = false;
    for (DataType dtype : tensor_dtypes) {
        if (dtype == DataType::FP32 || dtype == DataType::BF16 || dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2) {
            requires_fp32_compute = true;
            break;
        }
    }

    if (requires_fp32_compute) {
        return compute_dtype == DataType::FP32;
    }
    return compute_dtype == DataType::FP16 || compute_dtype == DataType::FP32;
}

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
static std::atomic<uint64_t> compiledEquationBuildCounterForTests{0};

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

static void ensureCudaContextCurrent(int device_num) {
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

struct StageNodeKey {
    ExprOp op = ExprOp::INPUT;
    uint32_t lhs = UINT32_MAX;
    uint32_t rhs = UINT32_MAX;
    uint32_t aux = UINT32_MAX;
    uint32_t input_slot = UINT32_MAX;
    uint64_t scalar_bits = 0;
    uint64_t alpha_bits = 0;
    uint64_t beta_bits = 0;
    uint32_t alpha_node = UINT32_MAX;
    uint32_t beta_node = UINT32_MAX;
    bool transpose_lhs = false;
    bool transpose_rhs = false;
    bool transpose_aux = false;
    ConvolutionSpatial2d conv_spatial_2d{};
    ConvolutionSpatial3d conv_spatial_3d{};
    uint64_t conv_groups = 1;
    uint32_t rope_sequence_axis = 2;
    uint32_t rope_head_dim_axis = 3;
    uint64_t rope_rotary_dim = 0;
    uint64_t rope_base_bits = 0;
    int64_t rope_position_offset = 0;
    bool rope_interleaved = false;
    bool rope_inverse = false;
    int32_t rope_scaling_kind = 0;
    uint64_t rope_scaling_factor_bits = 0;
    uint64_t rope_original_max_position_embeddings = 0;
    uint64_t rope_attention_factor_bits = 0;
    uint64_t rope_yarn_beta_fast_bits = 0;
    uint64_t rope_yarn_beta_slow_bits = 0;
    uint64_t rope_llama3_low_freq_factor_bits = 0;
    uint64_t rope_llama3_high_freq_factor_bits = 0;
    std::vector<uint64_t> rope_long_rope_short_factor_bits;
    std::vector<uint64_t> rope_long_rope_long_factor_bits;
    uint32_t rope_effective_sequence_length_node = UINT32_MAX;
    uint32_t rope_position_ids_node = UINT32_MAX;
    bool rope_allow_in_place_materialization = false;
    bool attention_use_bias = false;
    uint64_t attention_dropout_probability_bits = 0;
    int32_t input_tensor_dtype = -1;
    int32_t output_dtype = -1;
    int32_t compute_dtype = -1;
    int32_t backward_output_dtype = -1;
    int32_t backward_compute_dtype = -1;
    std::vector<uint64_t> reduction_axes;
    std::vector<uint64_t> reshape_dims;
    std::vector<uint64_t> squeeze_axes;
    std::vector<uint64_t> unsqueeze_axes;
    std::vector<uint64_t> fill_dims;
    std::vector<uint64_t> broadcast_dims;
    std::vector<uint64_t> view_dims;
    std::vector<uint64_t> view_strides;
    uint64_t view_element_offset = 0;
    uint32_t ragged_runtime_offsets_input_slot = UINT32_MAX;
    int32_t ragged_runtime_extent_source = static_cast<int32_t>(RaggedRuntimeExtentSource::DEVICE_OFFSETS);
    uint64_t ragged_runtime_batch_size = 0;
    uint64_t ragged_runtime_max_active_values = 0;
    uint64_t ragged_runtime_elements_per_value = 1;
    bool segmented_broadcast_normalize_by_length = false;
    uint64_t rms_norm_normalized_feature_count = 0;
    uint64_t rms_norm_epsilon_bits = 0;
    int32_t rms_norm_fused_activation = 0;
    uint64_t rms_norm_packed_row_capacity = 0;
    uint64_t layer_norm_normalized_feature_count = 0;
    uint64_t layer_norm_epsilon_bits = 0;
    uint64_t layer_norm_packed_row_capacity = 0;

    bool operator==(const StageNodeKey& other) const = default;
};

struct StageNodeKeyHash {
    size_t operator()(const StageNodeKey& k) const noexcept {
        size_t h = std::hash<int>{}(static_cast<int>(k.op));
        hashCombine(h, std::hash<uint32_t>{}(k.lhs));
        hashCombine(h, std::hash<uint32_t>{}(k.rhs));
        hashCombine(h, std::hash<uint32_t>{}(k.aux));
        hashCombine(h, std::hash<uint32_t>{}(k.input_slot));
        hashCombine(h, std::hash<uint64_t>{}(k.scalar_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.alpha_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.beta_bits));
        hashCombine(h, std::hash<uint32_t>{}(k.alpha_node));
        hashCombine(h, std::hash<uint32_t>{}(k.beta_node));
        hashCombine(h, std::hash<bool>{}(k.transpose_lhs));
        hashCombine(h, std::hash<bool>{}(k.transpose_rhs));
        hashCombine(h, std::hash<bool>{}(k.transpose_aux));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.stride_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.stride_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.dilation_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.dilation_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.pre_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.post_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.pre_padding_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_2d.post_padding_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.stride_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.stride_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.stride_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.dilation_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.dilation_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.dilation_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.pre_padding_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.post_padding_d));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.pre_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.post_padding_h));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.pre_padding_w));
        hashCombine(h, std::hash<int32_t>{}(k.conv_spatial_3d.post_padding_w));
        hashCombine(h, std::hash<uint64_t>{}(k.conv_groups));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_sequence_axis));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_head_dim_axis));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_rotary_dim));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_base_bits));
        hashCombine(h, std::hash<int64_t>{}(k.rope_position_offset));
        hashCombine(h, std::hash<bool>{}(k.rope_interleaved));
        hashCombine(h, std::hash<bool>{}(k.rope_inverse));
        hashCombine(h, std::hash<int32_t>{}(k.rope_scaling_kind));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_scaling_factor_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_original_max_position_embeddings));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_attention_factor_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_yarn_beta_fast_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_yarn_beta_slow_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_llama3_low_freq_factor_bits));
        hashCombine(h, std::hash<uint64_t>{}(k.rope_llama3_high_freq_factor_bits));
        hashCombine(h, std::hash<size_t>{}(k.rope_long_rope_short_factor_bits.size()));
        for (uint64_t factor_bits : k.rope_long_rope_short_factor_bits)
            hashCombine(h, std::hash<uint64_t>{}(factor_bits));
        hashCombine(h, std::hash<size_t>{}(k.rope_long_rope_long_factor_bits.size()));
        for (uint64_t factor_bits : k.rope_long_rope_long_factor_bits)
            hashCombine(h, std::hash<uint64_t>{}(factor_bits));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_effective_sequence_length_node));
        hashCombine(h, std::hash<uint32_t>{}(k.rope_position_ids_node));
        hashCombine(h, std::hash<bool>{}(k.rope_allow_in_place_materialization));
        hashCombine(h, std::hash<bool>{}(k.attention_use_bias));
        hashCombine(h, std::hash<uint64_t>{}(k.attention_dropout_probability_bits));
        hashCombine(h, std::hash<int32_t>{}(k.input_tensor_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.output_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.compute_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.backward_output_dtype));
        hashCombine(h, std::hash<int32_t>{}(k.backward_compute_dtype));
        hashCombine(h, std::hash<size_t>{}(k.reduction_axes.size()));
        for (uint64_t axis : k.reduction_axes)
            hashCombine(h, std::hash<uint64_t>{}(axis));
        hashCombine(h, std::hash<size_t>{}(k.reshape_dims.size()));
        for (uint64_t dim : k.reshape_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.squeeze_axes.size()));
        for (uint64_t axis : k.squeeze_axes)
            hashCombine(h, std::hash<uint64_t>{}(axis));
        hashCombine(h, std::hash<size_t>{}(k.unsqueeze_axes.size()));
        for (uint64_t axis : k.unsqueeze_axes)
            hashCombine(h, std::hash<uint64_t>{}(axis));
        hashCombine(h, std::hash<size_t>{}(k.fill_dims.size()));
        for (uint64_t dim : k.fill_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.broadcast_dims.size()));
        for (uint64_t dim : k.broadcast_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.view_dims.size()));
        for (uint64_t dim : k.view_dims)
            hashCombine(h, std::hash<uint64_t>{}(dim));
        hashCombine(h, std::hash<size_t>{}(k.view_strides.size()));
        for (uint64_t stride : k.view_strides)
            hashCombine(h, std::hash<uint64_t>{}(stride));
        hashCombine(h, std::hash<uint64_t>{}(k.view_element_offset));
        hashCombine(h, std::hash<uint32_t>{}(k.ragged_runtime_offsets_input_slot));
        if (k.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            hashCombine(h, std::hash<int32_t>{}(k.ragged_runtime_extent_source));
        }
        if (k.op == ExprOp::RAGGED_VALUEWISE_EXTENT || k.op == ExprOp::SEGMENTED_BROADCAST ||
            k.op == ExprOp::SEGMENTED_REDUCE_SUM || k.op == ExprOp::SEGMENTED_REDUCE_MIN ||
            k.op == ExprOp::SEGMENTED_REDUCE_MAX || k.op == ExprOp::SEGMENTED_REDUCE_MEAN ||
            k.op == ExprOp::MATMUL || k.op == ExprOp::RMSNORM || k.op == ExprOp::LAYERNORM) {
            hashCombine(h, std::hash<uint64_t>{}(k.ragged_runtime_batch_size));
            hashCombine(h, std::hash<uint64_t>{}(k.ragged_runtime_max_active_values));
            hashCombine(h, std::hash<uint64_t>{}(k.ragged_runtime_elements_per_value));
            hashCombine(h, std::hash<bool>{}(k.segmented_broadcast_normalize_by_length));
        }
        if (k.op == ExprOp::RMSNORM) {
            hashCombine(h, std::hash<uint64_t>{}(k.rms_norm_normalized_feature_count));
            hashCombine(h, std::hash<uint64_t>{}(k.rms_norm_epsilon_bits));
            hashCombine(h, std::hash<int32_t>{}(k.rms_norm_fused_activation));
            hashCombine(h, std::hash<uint64_t>{}(k.rms_norm_packed_row_capacity));
        } else if (k.op == ExprOp::LAYERNORM) {
            hashCombine(h, std::hash<uint64_t>{}(k.layer_norm_normalized_feature_count));
            hashCombine(h, std::hash<uint64_t>{}(k.layer_norm_epsilon_bits));
            hashCombine(h, std::hash<uint64_t>{}(k.layer_norm_packed_row_capacity));
        }
        return h;
    }
};

// Stage-local CSE is an implementation optimization, not expression identity.
// Keep its eligibility explicit: adding a new fusable operation must not silently
// opt it into structural deduplication before all codegen-relevant semantics are
// represented by StageNodeKey.
static bool isStageLocalCseEligibleOp(ExprOp op) {
    switch (op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
        case ExprOp::SCALAR_FP:
        case ExprOp::FILL:

        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::POW:
        case ExprOp::EQUAL:
        case ExprOp::NOT_EQUAL:
        case ExprOp::LESS:
        case ExprOp::LESS_EQUAL:
        case ExprOp::GREATER:
        case ExprOp::GREATER_EQUAL:
        case ExprOp::LOGICAL_AND:
        case ExprOp::LOGICAL_OR:
        case ExprOp::MIN:
        case ExprOp::MAX:
        case ExprOp::MIN_GRAD_LEFT:
        case ExprOp::MIN_GRAD_RIGHT:
        case ExprOp::MAX_GRAD_LEFT:
        case ExprOp::MAX_GRAD_RIGHT:
        case ExprOp::STOCHASTIC_ROUND_BF16:
        case ExprOp::STOCHASTIC_ROUND_FP16:
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:

        case ExprOp::NEG:
        case ExprOp::ABS:
        case ExprOp::CEIL:
        case ExprOp::FLOOR:
        case ExprOp::ROUND:
        case ExprOp::TRUNC:
        case ExprOp::SIN:
        case ExprOp::COS:
        case ExprOp::TAN:
        case ExprOp::ASIN:
        case ExprOp::ACOS:
        case ExprOp::ATAN:
        case ExprOp::SINH:
        case ExprOp::COSH:
        case ExprOp::ASINH:
        case ExprOp::ACOSH:
        case ExprOp::ATANH:
        case ExprOp::ERF:
        case ExprOp::ERFC:
        case ExprOp::ERFCX:
        case ExprOp::ERFINV:
        case ExprOp::ERFCINV:
        case ExprOp::TGAMMA:
        case ExprOp::LGAMMA:
        case ExprOp::DIGAMMA:
        case ExprOp::EXP:
        case ExprOp::EXPM1:
        case ExprOp::EXP2:
        case ExprOp::EXP10:
        case ExprOp::LN:
        case ExprOp::LOG1P:
        case ExprOp::LOG2:
        case ExprOp::LOG10:
        case ExprOp::SQRT:
        case ExprOp::TANH:
        case ExprOp::NORMCDF:
        case ExprOp::LOGICAL_NOT:
        case ExprOp::CAST:

        case ExprOp::WHERE:
        case ExprOp::ROPE:
        case ExprOp::RESHAPE:
        case ExprOp::STRIDED_VIEW:
        case ExprOp::STRIDED_VIEW_BACKWARD:
        case ExprOp::UNSQUEEZE:
        case ExprOp::SQUEEZE:
        case ExprOp::TRANSPOSE:
        case ExprOp::TAKE_ALONG_AXIS:
        case ExprOp::BROADCAST_TO:
            return true;

        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            // This marker carries partition-source/runtime-extent semantics and
            // intentionally remains identity-preserving inside a fused stage.
            return false;

        default:
            return false;
    }
}

static bool isCommutativeStageOp(ExprOp op) {
    return op == ExprOp::ADD || op == ExprOp::MUL || op == ExprOp::MIN || op == ExprOp::MAX || op == ExprOp::EQUAL ||
           op == ExprOp::NOT_EQUAL || op == ExprOp::LOGICAL_AND || op == ExprOp::LOGICAL_OR;
}

static uint64_t scalarBits(double x) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(x));
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static int32_t optionalDTypeTag(const std::optional<DataType>& dtype) {
    return dtype.has_value() ? static_cast<int32_t>(dtype.value()) : -1;
}

static StageNodeKey makeStageNodeKey(const ExprNode& n) {
    StageNodeKey key;
    key.op = n.op;
    key.input_tensor_dtype = optionalDTypeTag(n.input_tensor_dtype);
    key.output_dtype = optionalDTypeTag(n.output_dtype);
    key.compute_dtype = optionalDTypeTag(n.compute_dtype);
    key.backward_output_dtype = optionalDTypeTag(n.backward_output_dtype);
    key.backward_compute_dtype = optionalDTypeTag(n.backward_compute_dtype);
    key.transpose_lhs = n.transpose_lhs;
    key.transpose_rhs = n.transpose_rhs;
    key.transpose_aux = n.transpose_aux;
    key.conv_spatial_2d = n.conv_spatial_2d;
    key.conv_spatial_3d = n.conv_spatial_3d;
    key.conv_groups = n.conv_groups;
    key.alpha_bits = scalarBits(n.alpha_fp);
    key.beta_bits = scalarBits(n.beta_fp);
    key.alpha_node = n.alpha_node;
    key.beta_node = n.beta_node;
    key.rope_sequence_axis = n.rope_sequence_axis;
    key.rope_head_dim_axis = n.rope_head_dim_axis;
    key.rope_rotary_dim = n.rope_rotary_dim;
    key.rope_base_bits = scalarBits(n.rope_base);
    key.rope_position_offset = n.rope_position_offset;
    key.rope_interleaved = n.rope_interleaved;
    key.rope_inverse = n.rope_inverse;
    key.rope_scaling_kind = static_cast<int32_t>(n.rope_scaling_kind);
    key.rope_scaling_factor_bits = scalarBits(n.rope_scaling_factor);
    key.rope_original_max_position_embeddings = n.rope_original_max_position_embeddings;
    key.rope_attention_factor_bits = scalarBits(n.rope_attention_factor);
    key.rope_yarn_beta_fast_bits = scalarBits(n.rope_yarn_beta_fast);
    key.rope_yarn_beta_slow_bits = scalarBits(n.rope_yarn_beta_slow);
    key.rope_llama3_low_freq_factor_bits = scalarBits(n.rope_llama3_low_freq_factor);
    key.rope_llama3_high_freq_factor_bits = scalarBits(n.rope_llama3_high_freq_factor);
    key.rope_long_rope_short_factor_bits.reserve(n.rope_long_rope_short_factors.size());
    for (double factor : n.rope_long_rope_short_factors)
        key.rope_long_rope_short_factor_bits.push_back(scalarBits(factor));
    key.rope_long_rope_long_factor_bits.reserve(n.rope_long_rope_long_factors.size());
    for (double factor : n.rope_long_rope_long_factors)
        key.rope_long_rope_long_factor_bits.push_back(scalarBits(factor));
    key.rope_effective_sequence_length_node = n.rope_effective_sequence_length_node;
    key.rope_position_ids_node = n.rope_position_ids_node;
    key.rope_allow_in_place_materialization = n.rope_allow_in_place_materialization;
    key.attention_use_bias = n.attention_use_bias;
    key.attention_dropout_probability_bits = scalarBits(n.attention_dropout_probability);
    key.ragged_runtime_offsets_input_slot = n.ragged_runtime_offsets_input_slot;
    key.ragged_runtime_extent_source = static_cast<int32_t>(n.ragged_runtime_extent_source);
    if (n.op == ExprOp::RAGGED_VALUEWISE_EXTENT || n.op == ExprOp::SEGMENTED_BROADCAST ||
        n.op == ExprOp::SEGMENTED_REDUCE_SUM || n.op == ExprOp::SEGMENTED_REDUCE_MIN ||
        n.op == ExprOp::SEGMENTED_REDUCE_MAX || n.op == ExprOp::SEGMENTED_REDUCE_MEAN ||
        n.op == ExprOp::MATMUL || n.op == ExprOp::RMSNORM || n.op == ExprOp::LAYERNORM) {
        key.ragged_runtime_batch_size = n.ragged_runtime_batch_size;
        key.ragged_runtime_max_active_values = n.ragged_runtime_max_active_values;
        key.ragged_runtime_elements_per_value = n.ragged_runtime_elements_per_value;
        key.segmented_broadcast_normalize_by_length = n.segmented_broadcast_normalize_by_length;
    }
    if (n.op == ExprOp::RMSNORM) {
        key.rms_norm_normalized_feature_count = n.rms_norm_normalized_feature_count;
        key.rms_norm_epsilon_bits = scalarBits(n.rms_norm_epsilon);
        key.rms_norm_fused_activation = static_cast<int32_t>(n.rms_norm_fused_activation);
        key.rms_norm_packed_row_capacity = n.rms_norm_packed_row_capacity;
    } else if (n.op == ExprOp::LAYERNORM) {
        key.layer_norm_normalized_feature_count = n.layer_norm_normalized_feature_count;
        key.layer_norm_epsilon_bits = scalarBits(n.layer_norm_epsilon);
        key.layer_norm_packed_row_capacity = n.layer_norm_packed_row_capacity;
    }

    switch (n.op) {
        case ExprOp::INPUT:
        case ExprOp::RUNTIME_SCALAR:
        case ExprOp::TENSOR_RUNTIME_SCALAR:
            key.input_slot = n.input_slot;
            break;

        case ExprOp::SCALAR_FP:
            key.scalar_bits = scalarBits(n.scalar_fp);
            break;

        case ExprOp::FILL:
            key.scalar_bits = scalarBits(n.scalar_fp);
            key.fill_dims = n.fill_dims;
            break;

        default:
            if (!Expression::isLeafOp(n.op)) {
                key.lhs = n.lhs;
            }
            if (Expression::isBinaryOp(n.op)) {
                key.rhs = n.rhs;
                if (isCommutativeStageOp(n.op) && key.lhs > key.rhs) {
                    std::swap(key.lhs, key.rhs);
                }
            }
            if (Expression::isTernaryOp(n.op)) {
                key.rhs = n.rhs;
                key.aux = n.aux;
            }
            key.reduction_axes = n.reduction_axes;
            key.reshape_dims = n.reshape_dims;
            key.fill_dims = n.fill_dims;
            key.broadcast_dims = n.broadcast_dims;
            key.view_dims = n.view_dims;
            key.view_strides = n.view_strides;
            key.view_element_offset = n.view_element_offset;
            key.squeeze_axes = n.squeeze_axes;
            key.unsqueeze_axes = n.unsqueeze_axes;
            break;
    }

    return key;
}

static void deduplicateFusedStageExpr(PhysicalExpression& stage_expr,
                                        std::vector<CompiledStageOutput>& stage_outputs,
                                        std::vector<uint32_t>& logical_node_multiplicities) {
    if (stage_outputs.empty()) {
        throw std::runtime_error("deduplicateFusedStageExpr requires at least one stage output.");
    }

    std::vector<ExprNode> dedup_nodes;
    dedup_nodes.reserve(stage_expr.nodes.size());
    logical_node_multiplicities.clear();
    logical_node_multiplicities.reserve(stage_expr.nodes.size());

    std::unordered_map<StageNodeKey, uint32_t, StageNodeKeyHash> key_to_new_idx;
    std::vector<uint32_t> old_to_new(stage_expr.nodes.size(), UINT32_MAX);

    std::function<uint32_t(uint32_t)> remapNode = [&](uint32_t old_idx) -> uint32_t {
        if (old_idx >= stage_expr.nodes.size()) {
            throw std::runtime_error("deduplicateFusedStageExpr saw node index out of range.");
        }

        if (old_to_new[old_idx] != UINT32_MAX) {
            return old_to_new[old_idx];
        }

        ExprNode n = stage_expr.nodes[old_idx];

        if (!Expression::isLeafOp(n.op)) {
            n.lhs = remapNode(n.lhs);
        }

        if (Expression::isBinaryOp(n.op)) {
            n.rhs = remapNode(n.rhs);
        }
        if (n.op == ExprOp::ROPE && n.rope_effective_sequence_length_node != UINT32_MAX) {
            n.rope_effective_sequence_length_node = remapNode(n.rope_effective_sequence_length_node);
        }
        if (n.op == ExprOp::ROPE && n.rope_position_ids_node != UINT32_MAX) {
            n.rope_position_ids_node = remapNode(n.rope_position_ids_node);
        }
        if (Expression::isTernaryOp(n.op)) {
            n.rhs = remapNode(n.rhs);
            n.aux = remapNode(n.aux);
            if (n.alpha_node != UINT32_MAX) {
                n.alpha_node = remapNode(n.alpha_node);
            }
            if (n.beta_node != UINT32_MAX) {
                n.beta_node = remapNode(n.beta_node);
            }
        }

        if (isCommutativeStageOp(n.op) && Expression::isBinaryOp(n.op) && n.lhs > n.rhs) {
            std::swap(n.lhs, n.rhs);
        }

        if (isStageLocalCseEligibleOp(n.op)) {
            StageNodeKey key = makeStageNodeKey(n);
            auto it = key_to_new_idx.find(key);
            if (it != key_to_new_idx.end()) {
                if (logical_node_multiplicities.at(it->second) == std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("Fused-stage logical node multiplicity overflow.");
                }
                ++logical_node_multiplicities[it->second];
                old_to_new[old_idx] = it->second;
                return it->second;
            }

            uint32_t new_idx = static_cast<uint32_t>(dedup_nodes.size());
            dedup_nodes.push_back(std::move(n));
            logical_node_multiplicities.push_back(1);
            key_to_new_idx.emplace(std::move(key), new_idx);
            old_to_new[old_idx] = new_idx;
            return new_idx;
        }

        // Conservative default: unknown/new operations retain stage-local node
        // identity until their complete codegen semantics are audited into the key.
        uint32_t new_idx = static_cast<uint32_t>(dedup_nodes.size());
        dedup_nodes.push_back(std::move(n));
        logical_node_multiplicities.push_back(1);
        old_to_new[old_idx] = new_idx;
        return new_idx;
    };

    for (CompiledStageOutput& output : stage_outputs) {
        output.local_node_idx = remapNode(output.local_node_idx);
    }

    stage_expr.nodes = std::move(dedup_nodes);
    stage_expr.output_node = stage_outputs.front().local_node_idx;
}

static void compactFusedStageInputs(PhysicalExpression& stage_expr, std::vector<uint32_t>& stage_input_value_ids) {
    if (stage_expr.inputs.size() != stage_input_value_ids.size()) {
        throw std::runtime_error("Fused stage input metadata mismatch while compacting deduplicated stage inputs.");
    }

    std::vector<uint8_t> slot_used(stage_expr.inputs.size(), 0);
    for (const ExprNode& node : stage_expr.nodes) {
        if (node.op != ExprOp::INPUT && node.op != ExprOp::RUNTIME_SCALAR && node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            continue;
        }

        if (node.input_slot >= slot_used.size()) {
            throw std::runtime_error("Leaf input slot out of range while compacting deduplicated fused stage inputs.");
        }

        slot_used[node.input_slot] = 1;
    }

    bool needs_compaction = false;
    for (uint32_t slot = 0; slot < slot_used.size(); ++slot) {
        if (!slot_used[slot]) {
            needs_compaction = true;
            break;
        }
    }

    if (!needs_compaction) {
        return;
    }

    std::vector<uint32_t> old_to_new_slot(stage_expr.inputs.size(), UINT32_MAX);

    std::vector<NamedInput> compacted_inputs;
    compacted_inputs.reserve(stage_expr.inputs.size());

    std::vector<uint32_t> compacted_input_value_ids;
    compacted_input_value_ids.reserve(stage_input_value_ids.size());

    for (uint32_t old_slot = 0; old_slot < stage_expr.inputs.size(); ++old_slot) {
        if (!slot_used[old_slot]) {
            continue;
        }

        uint32_t new_slot = static_cast<uint32_t>(compacted_inputs.size());
        old_to_new_slot[old_slot] = new_slot;

        NamedInput input = stage_expr.inputs[old_slot];
        input.slot = new_slot;
        compacted_inputs.push_back(std::move(input));
        compacted_input_value_ids.push_back(stage_input_value_ids[old_slot]);
    }

    for (ExprNode& node : stage_expr.nodes) {
        if (node.op != ExprOp::INPUT && node.op != ExprOp::RUNTIME_SCALAR && node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            continue;
        }

        if (node.input_slot >= old_to_new_slot.size() || old_to_new_slot[node.input_slot] == UINT32_MAX) {
            throw std::runtime_error("Encountered unresolved leaf input slot while compacting deduplicated fused stage inputs.");
        }

        node.input_slot = old_to_new_slot[node.input_slot];
    }

    stage_expr.inputs = std::move(compacted_inputs);
    stage_input_value_ids = std::move(compacted_input_value_ids);
}

static bool isArgMinMaxOp(ExprOp op) { return op == ExprOp::REDUCE_ARGMIN || op == ExprOp::REDUCE_ARGMAX; }
static bool isMatmulOp(ExprOp op) { return op == ExprOp::MATMUL || op == ExprOp::GEMM; }
static bool isConvolutionForwardOp(ExprOp op) { return op == ExprOp::CONV2D || op == ExprOp::CONV3D; }
static bool isConvolutionBackwardOp(ExprOp op) {
    return op == ExprOp::CONV2D_BACKWARD_DATA || op == ExprOp::CONV2D_BACKWARD_FILTER || op == ExprOp::CONV3D_BACKWARD_DATA ||
           op == ExprOp::CONV3D_BACKWARD_FILTER;
}
static bool isConvolutionOp(ExprOp op) { return isConvolutionForwardOp(op) || isConvolutionBackwardOp(op); }
static bool isReduceMinMaxBackwardOp(ExprOp op) {
    return op == ExprOp::REDUCE_MIN_BACKWARD || op == ExprOp::REDUCE_MAX_BACKWARD ||
           op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
}
static bool isScanMinMaxBackwardOp(ExprOp op) {
    return op == ExprOp::SCAN_MIN_BACKWARD || op == ExprOp::SCAN_MAX_BACKWARD ||
           op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
}
static bool isScanOp(ExprOp op) { return op == ExprOp::SCAN || op == ExprOp::SEGMENTED_SCAN; }
static bool isSegmentedReduceOp(ExprOp op) {
    return op == ExprOp::SEGMENTED_REDUCE_SUM || op == ExprOp::SEGMENTED_REDUCE_MIN ||
           op == ExprOp::SEGMENTED_REDUCE_MAX || op == ExprOp::SEGMENTED_REDUCE_MEAN;
}
static bool isSegmentedBroadcastOp(ExprOp op) { return op == ExprOp::SEGMENTED_BROADCAST; }
static bool isRaggedConv1dCausalOp(ExprOp op) { return op == ExprOp::RAGGED_CONV1D_CAUSAL; }
static bool isRaggedConv1dCausalBackwardDataOp(ExprOp op) {
    return op == ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_DATA;
}
static bool isRaggedConv1dCausalBackwardFilterOp(ExprOp op) {
    return op == ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_FILTER;
}
static bool isRmsNormOp(ExprOp op) { return op == ExprOp::RMSNORM; }
static bool isLayerNormOp(ExprOp op) { return op == ExprOp::LAYERNORM; }
static bool isDirectConv1dOp(ExprOp op) { return op == ExprOp::DIRECT_CONV1D; }
static bool isDirectConv1dBackwardOp(ExprOp op) {
    return op == ExprOp::DIRECT_CONV1D_BACKWARD_X || op == ExprOp::DIRECT_CONV1D_BACKWARD_FILTER ||
           op == ExprOp::DIRECT_CONV1D_BACKWARD_BIAS;
}
static bool isLayerNormBackwardOp(ExprOp op) {
    return op == ExprOp::LAYERNORM_BACKWARD_X || op == ExprOp::LAYERNORM_BACKWARD_SCALE ||
           op == ExprOp::LAYERNORM_BACKWARD_BIAS;
}
static bool isRmsNormBackwardOp(ExprOp op) {
    return op == ExprOp::RMSNORM_BACKWARD_X || op == ExprOp::RMSNORM_BACKWARD_SCALE;
}
static bool isEmbeddingLookupOp(ExprOp op) { return op == ExprOp::EMBEDDING_LOOKUP; }
static bool isAttentionOp(ExprOp op) { return op == ExprOp::ATTENTION; }
static bool isAttentionBackwardOp(ExprOp op) {
    return op == ExprOp::ATTENTION_BACKWARD_Q || op == ExprOp::ATTENTION_BACKWARD_K || op == ExprOp::ATTENTION_BACKWARD_V ||
           op == ExprOp::ATTENTION_BACKWARD_BIAS;
}

static bool expressionHasIndexAwareOps(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return node.op == ExprOp::ROPE || node.op == ExprOp::TRANSPOSE || node.op == ExprOp::TAKE_ALONG_AXIS;
    });
}
static bool isTransposeOp(ExprOp op) { return op == ExprOp::TRANSPOSE; }

static bool isStageBoundaryOp(ExprOp op) { return isExpressionCompilerStageBoundaryOp(op); }

static bool expressionHasStridedViewOp(const PhysicalExpression& expr) {
    return std::any_of(expr.nodes.begin(), expr.nodes.end(), [](const ExprNode& node) {
        return node.op == ExprOp::STRIDED_VIEW;
    });
}

static bool isRaggedPartitionAwareStageOp(ExprOp op) {
    return op == ExprOp::SEGMENTED_SCAN || isSegmentedReduceOp(op) ||
           op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD ||
           op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
}

static uint32_t raggedPartitionOffsetsNode(const ExprNode& node) {
    if (node.op == ExprOp::SEGMENTED_SCAN || isSegmentedReduceOp(node.op)) {
        return node.rhs;
    }
    if (node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD ||
        node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD) {
        return node.aux;
    }
    return UINT32_MAX;
}

static std::optional<uint32_t> directInputSlot(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& node = expr.nodes[node_idx];
    if (node.op != ExprOp::INPUT) {
        return std::nullopt;
    }
    return node.input_slot;
}

struct DirectRaggedRuntimeExtent {
    uint32_t values_node = UINT32_MAX;
    uint32_t offsets_node = UINT32_MAX;
    uint32_t offsets_input_slot = UINT32_MAX;
    RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
    uint64_t batch_size = 0;
    uint64_t max_active_values = 0;
    uint64_t elements_per_value = 0;
};

static std::optional<DirectRaggedRuntimeExtent> directRaggedRuntimeExtent(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx == UINT32_MAX || node_idx >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& marker = expr.nodes[node_idx];
    if (marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
        return std::nullopt;
    }
    if (marker.lhs == UINT32_MAX || marker.lhs >= expr.nodes.size() || marker.rhs == UINT32_MAX || marker.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RAGGED_VALUEWISE_EXTENT is missing values or offsets input.");
    }
    const ExprNode& offsets = expr.nodes[marker.rhs];
    if (offsets.op != ExprOp::INPUT || offsets.input_slot >= expr.inputs.size()) {
        throw std::runtime_error("Ragged stage-boundary runtime extent requires canonical direct-input offsets.");
    }
    if (marker.ragged_runtime_batch_size == 0 || marker.ragged_runtime_max_active_values == 0 ||
        marker.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("RAGGED_VALUEWISE_EXTENT is missing runtime partition metadata.");
    }
    return DirectRaggedRuntimeExtent{
        .values_node = marker.lhs,
        .offsets_node = marker.rhs,
        .offsets_input_slot = offsets.input_slot,
        .source = marker.ragged_runtime_extent_source,
        .batch_size = marker.ragged_runtime_batch_size,
        .max_active_values = marker.ragged_runtime_max_active_values,
        .elements_per_value = marker.ragged_runtime_elements_per_value,
    };
}

static void validateRaggedRuntimeExtentConsumers(const PhysicalExpression& expr) {
    std::vector<bool> depends_on_ragged_extent(expr.nodes.size(), false);
    std::vector<std::optional<uint32_t>> ragged_offsets_input_slot(expr.nodes.size(), std::nullopt);
    std::vector<bool> ambiguous_ragged_partition(expr.nodes.size(), false);

    for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::RAGGED_VALUEWISE_EXTENT) {
            depends_on_ragged_extent[node_idx] = true;
            ragged_offsets_input_slot[node_idx] = directInputSlot(expr, node.rhs);
            ambiguous_ragged_partition[node_idx] = !ragged_offsets_input_slot[node_idx].has_value();
            continue;
        }

        bool depends = false;
        std::optional<uint32_t> dependency_offsets_slot;
        bool ambiguous_partition = false;
        auto merge_parent = [&](uint32_t parent_idx) {
            if (parent_idx == UINT32_MAX) {
                return;
            }
            if (parent_idx >= depends_on_ragged_extent.size()) {
                throw std::runtime_error("ragged runtime extent consumer references an out-of-range parent node.");
            }
            if (!depends_on_ragged_extent[parent_idx]) {
                return;
            }

            depends = true;
            if (ambiguous_ragged_partition[parent_idx] || !ragged_offsets_input_slot[parent_idx].has_value()) {
                ambiguous_partition = true;
                return;
            }
            const uint32_t parent_offsets_slot = ragged_offsets_input_slot[parent_idx].value();
            if (!dependency_offsets_slot.has_value()) {
                dependency_offsets_slot = parent_offsets_slot;
            } else if (dependency_offsets_slot.value() != parent_offsets_slot) {
                ambiguous_partition = true;
            }
        };

        merge_parent(node.lhs);
        merge_parent(node.rhs);
        merge_parent(node.aux);
        merge_parent(node.alpha_node);
        merge_parent(node.beta_node);
        merge_parent(node.matmul_epilogue_aux);
        merge_parent(node.rope_effective_sequence_length_node);
        merge_parent(node.rope_position_ids_node);
        merge_parent(node.attention_seq_len_q_node);
        merge_parent(node.attention_seq_len_kv_node);
        merge_parent(node.attention_ragged_offset_q_node);
        merge_parent(node.attention_ragged_offset_kv_node);
        merge_parent(node.attention_page_table_k_node);
        merge_parent(node.attention_page_table_v_node);
        merge_parent(node.attention_dropout_seed_node);
        merge_parent(node.attention_dropout_offset_node);
        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                merge_parent(input_node);
            }
        }

        depends_on_ragged_extent[node_idx] = depends;
        ragged_offsets_input_slot[node_idx] = dependency_offsets_slot;
        ambiguous_ragged_partition[node_idx] = ambiguous_partition;

        // RAGGED_SOFTMAX_BACKWARD carries its partition explicitly through the
        // structural offsets operand. Validate that contract even when Y and
        // dY no longer retain a marker dependency of their own.
        if (node.op == ExprOp::RAGGED_SOFTMAX_BACKWARD) {
            if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
                throw std::runtime_error("ragged Softmax backward requires canonical offsets.");
            }
            const std::optional<uint32_t> aux_offsets_slot = directInputSlot(expr, node.aux);
            if (!aux_offsets_slot.has_value() || node.ragged_runtime_batch_size == 0 ||
                node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error("ragged Softmax backward is missing canonical row-partition metadata.");
            }
            if (depends && (ambiguous_partition || !dependency_offsets_slot.has_value() ||
                            dependency_offsets_slot.value() != aux_offsets_slot.value())) {
                throw std::runtime_error("ragged Softmax backward dY carries a different or ambiguous row partition.");
            }
            if (node.softmax_mode != CUDNN_SOFTMAX_MODE_CHANNEL) {
                throw std::runtime_error("ragged Softmax backward requires CHANNEL mode.");
            }
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (!depends) {
            if (isRaggedConv1dCausalBackwardFilterOp(node.op)) {
                throw std::runtime_error(
                    "ragged Conv1D backward-filter requires retained ragged extents on both X and dY.");
            }
            continue;
        }

        if (node.op == ExprOp::SOFTMAX) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (extent.has_value()) {
                if (ambiguous_partition || !dependency_offsets_slot.has_value() ||
                    extent->offsets_input_slot != dependency_offsets_slot.value()) {
                    throw std::runtime_error("ragged Softmax received ambiguous row-partition metadata.");
                }
                if (node.softmax_mode != CUDNN_SOFTMAX_MODE_CHANNEL) {
                    throw std::runtime_error("ordinary ragged Softmax must normalize the final trailing dimension in CHANNEL mode.");
                }
                depends_on_ragged_extent[node_idx] = false;
                ragged_offsets_input_slot[node_idx] = std::nullopt;
                ambiguous_ragged_partition[node_idx] = false;
                continue;
            }
        }

        if (isMatmulOp(node.op)) {
            if (node.matmul_packed_row_binding == MatmulPackedRowBinding::None || node.matmul_packed_row_capacity == 0) {
                throw std::runtime_error(
                    "an expression carrying ragged runtime extent reached a non-packed MATMUL/GEMM stage.");
            }
            if (ambiguous_partition || !dependency_offsets_slot.has_value()) {
                throw std::runtime_error("packed MATMUL received ambiguous ragged row-partition metadata.");
            }

            const std::optional<DirectRaggedRuntimeExtent> lhs_extent = directRaggedRuntimeExtent(expr, node.lhs);
            const std::optional<DirectRaggedRuntimeExtent> rhs_extent = directRaggedRuntimeExtent(expr, node.rhs);
            const bool missing_required_extent =
                (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsA && !lhs_extent.has_value()) ||
                (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsB && !rhs_extent.has_value()) ||
                (node.matmul_packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB &&
                 !lhs_extent.has_value() && !rhs_extent.has_value());
            if (missing_required_extent) {
                throw std::runtime_error(
                    "packed MATMUL must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT operand.");
            }
            const DirectRaggedRuntimeExtent& extent = lhs_extent.has_value() ? lhs_extent.value() : rhs_extent.value();
            if (extent.offsets_input_slot != dependency_offsets_slot.value() ||
                extent.max_active_values != node.matmul_packed_row_capacity) {
                throw std::runtime_error("packed MATMUL row-partition metadata does not match its packed row capacity.");
            }
            if (lhs_extent.has_value() && rhs_extent.has_value() &&
                (lhs_extent->offsets_input_slot != rhs_extent->offsets_input_slot ||
                 lhs_extent->source != rhs_extent->source ||
                 lhs_extent->batch_size != rhs_extent->batch_size ||
                 lhs_extent->max_active_values != rhs_extent->max_active_values)) {
                throw std::runtime_error("packed MATMUL operands carry different row partitions.");
            }

            // MATMUL consumes the runtime extent for host bucket dispatch. Its result is
            // an ordinary dense-capacity tensor unless the caller explicitly re-wraps it.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRmsNormOp(node.op)) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "packed RMSNorm must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT feature operand.");
            }
            if (node.rms_norm_packed_row_capacity == 0 ||
                extent->max_active_values != node.rms_norm_packed_row_capacity) {
                throw std::runtime_error("packed RMSNorm row-partition metadata does not match its packed row capacity.");
            }

            // RMSNorm likewise consumes the runtime extent at this stage boundary.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isDirectConv1dOp(node.op) || isDirectConv1dBackwardOp(node.op)) {
            // A ragged direct Conv1D (and its gradients) reads its row partition through x's direct extent marker, over
            // device offsets. dY, when it carries the extent, carries the same one.
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (node.ragged_runtime_max_active_values == 0 || !extent.has_value() || ambiguous_partition ||
                !dependency_offsets_slot.has_value() || extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "ragged direct Conv1D must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT input operand.");
            }
            // A fold's gradients read the partition through the fold's output, where the derivative is taken.
            const uint64_t marked_channels = node.direct_conv1d_fold && isDirectConv1dBackwardOp(node.op)
                                                 ? node.ragged_conv1d_output_channels
                                                 : node.ragged_conv1d_input_channels;
            if (extent->source != RaggedRuntimeExtentSource::DEVICE_OFFSETS ||
                extent->max_active_values != node.ragged_runtime_max_active_values ||
                extent->batch_size != node.ragged_runtime_batch_size || extent->elements_per_value != marked_channels) {
                throw std::runtime_error("ragged direct Conv1D row-partition metadata does not match its input's.");
            }
            // The stage consumes the runtime extent; its output is re-wrapped by RaggedExpression.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isLayerNormOp(node.op)) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "packed LayerNorm must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT feature operand.");
            }
            if (node.layer_norm_packed_row_capacity == 0 ||
                extent->max_active_values != node.layer_norm_packed_row_capacity) {
                throw std::runtime_error("packed LayerNorm row-partition metadata does not match its packed row capacity.");
            }

            // LayerNorm consumes the runtime extent at this stage boundary.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isLayerNormBackwardOp(node.op) && node.layer_norm_packed_row_capacity != 0) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value() ||
                extent->max_active_values != node.layer_norm_packed_row_capacity) {
                throw std::runtime_error("Packed LayerNorm backward requires its original direct HOST_EXTENT x carrier.");
            }
            // The future physical backward stage owns the active extent. Do not
            // insert a second partition requirement on its result.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRmsNormBackwardOp(node.op) && node.rms_norm_packed_row_capacity != 0) {
            const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
            if (!extent.has_value() || ambiguous_partition || !dependency_offsets_slot.has_value() ||
                extent->offsets_input_slot != dependency_offsets_slot.value()) {
                throw std::runtime_error(
                    "packed RMSNorm backward must receive its row partition through a direct RAGGED_VALUEWISE_EXTENT x operand.");
            }
            if (extent->max_active_values != node.rms_norm_packed_row_capacity) {
                throw std::runtime_error("packed RMSNorm backward row-partition metadata does not match its packed row capacity.");
            }

            // The bucketed cuDNN backward stage consumes the runtime extent. dY is
            // sanitized immediately before the physical read; dX slack is undefined.
            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRaggedConv1dCausalBackwardDataOp(node.op)) {
            // Ragged Conv1D dgrad is an explicit consumer of the output-gradient row domain.
            // Its cuDNN backend reads a selected padded width, so the consumer
            // sanitizes dY immediately before the physical read. The incoming
            // ragged extent therefore terminates at this stage boundary and dX is
            // re-wrapped explicitly by autodiff with its own RAGGED_VALUEWISE_EXTENT.
            const auto nodeCarriesRaggedExtent = [&](uint32_t parent_idx) {
                return parent_idx != UINT32_MAX && parent_idx < depends_on_ragged_extent.size() &&
                       depends_on_ragged_extent[parent_idx];
            };
            const bool filter_carries_extent = nodeCarriesRaggedExtent(node.lhs);
            const bool dy_carries_extent = nodeCarriesRaggedExtent(node.rhs);
            const bool offsets_carry_extent = nodeCarriesRaggedExtent(node.aux);
            const std::optional<uint32_t> stage_offsets_slot = directInputSlot(expr, node.aux);
            const std::optional<uint32_t> dy_offsets_slot =
                dy_carries_extent ? ragged_offsets_input_slot.at(node.rhs) : std::nullopt;
            const bool dy_partition_ambiguous =
                dy_carries_extent && ambiguous_ragged_partition.at(node.rhs);
            if (filter_carries_extent || offsets_carry_extent || !dy_carries_extent ||
                dy_partition_ambiguous || !dy_offsets_slot.has_value() || !stage_offsets_slot.has_value() ||
                dy_offsets_slot.value() != stage_offsets_slot.value()) {
                throw std::runtime_error(
                    "ragged Conv1D backward-data dY must be the only implicit ragged extent and must carry the same "
                    "row partition as the explicit offsets input.");
            }

            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRaggedConv1dCausalBackwardFilterOp(node.op)) {
            // Ragged Conv1D wgrad is a tail-observing consumer of both saved X and dY.
            // Both numeric operands must carry the same unambiguous canonical
            // row partition as the explicit offsets input. The dense dW output
            // does not carry a ragged runtime extent.
            const auto nodeCarriesRaggedExtent = [&](uint32_t parent_idx) {
                return parent_idx != UINT32_MAX && parent_idx < depends_on_ragged_extent.size() &&
                       depends_on_ragged_extent[parent_idx];
            };
            const bool x_carries_extent = nodeCarriesRaggedExtent(node.lhs);
            const bool dy_carries_extent = nodeCarriesRaggedExtent(node.rhs);
            const bool offsets_carry_extent = nodeCarriesRaggedExtent(node.aux);
            const std::optional<uint32_t> stage_offsets_slot = directInputSlot(expr, node.aux);
            const std::optional<uint32_t> x_offsets_slot =
                x_carries_extent ? ragged_offsets_input_slot.at(node.lhs) : std::nullopt;
            const std::optional<uint32_t> dy_offsets_slot =
                dy_carries_extent ? ragged_offsets_input_slot.at(node.rhs) : std::nullopt;
            const bool x_partition_ambiguous = x_carries_extent && ambiguous_ragged_partition.at(node.lhs);
            const bool dy_partition_ambiguous = dy_carries_extent && ambiguous_ragged_partition.at(node.rhs);
            if (!x_carries_extent || !dy_carries_extent || offsets_carry_extent || x_partition_ambiguous ||
                dy_partition_ambiguous || !x_offsets_slot.has_value() || !dy_offsets_slot.has_value() ||
                !stage_offsets_slot.has_value() || x_offsets_slot.value() != stage_offsets_slot.value() ||
                dy_offsets_slot.value() != stage_offsets_slot.value()) {
                throw std::runtime_error(
                    "ragged Conv1D backward-filter X and dY must both carry the same unambiguous row partition as "
                    "the explicit offsets input.");
            }

            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (isRaggedPartitionAwareStageOp(node.op)) {
            if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
                node.ragged_runtime_elements_per_value == 0) {
                throw std::runtime_error(
                    "a segmented operation consuming ragged valuewise output is missing ragged runtime-extent metadata.");
            }
            const std::optional<uint32_t> stage_offsets_slot = directInputSlot(expr, raggedPartitionOffsetsNode(node));
            if (ambiguous_partition || !dependency_offsets_slot.has_value() || !stage_offsets_slot.has_value() ||
                dependency_offsets_slot.value() != stage_offsets_slot.value()) {
                throw std::runtime_error(
                    "a ragged segmented operation received values carrying a different or non-canonical row partition.");
            }
            if (isSegmentedReduceOp(node.op)) {
                // A segmented reduction consumes the ragged extent and returns one dense value per row.
                depends_on_ragged_extent[node_idx] = false;
                ragged_offsets_input_slot[node_idx] = std::nullopt;
                ambiguous_ragged_partition[node_idx] = false;
            }
            continue;
        }

        if (isAttentionBackwardOp(node.op) && node.attention_use_ragged_offsets) {
            // dO is in the query/output row domain.  In the ragged-query training path it can
            // legitimately arrive through active-aware valuewise/reshape stages carrying the
            // query row partition.  cuDNN Attention backward already consumes that same query
            // partition explicitly and therefore does not require producer-side tail
            // canonicalization. Keep this consumer contract narrow: only dO may bring an
            // implicit extent to this boundary; q/k/v continue to use the Attention
            // node's explicit q/kv row-partition inputs.
            const auto nodeCarriesRaggedExtent = [&](uint32_t parent_idx) {
                return parent_idx != UINT32_MAX && parent_idx < depends_on_ragged_extent.size() &&
                       depends_on_ragged_extent[parent_idx];
            };
            const bool non_do_operand_carries_extent =
                nodeCarriesRaggedExtent(node.lhs) || nodeCarriesRaggedExtent(node.rhs) || nodeCarriesRaggedExtent(node.aux) ||
                (node.attention_use_bias && nodeCarriesRaggedExtent(node.beta_node));
            const bool do_carries_extent = nodeCarriesRaggedExtent(node.alpha_node);
            const std::optional<uint32_t> query_offsets_slot =
                directInputSlot(expr, node.attention_ragged_offset_q_node);
            const std::optional<uint32_t> do_offsets_slot =
                do_carries_extent ? ragged_offsets_input_slot.at(node.alpha_node) : std::nullopt;
            const bool do_partition_ambiguous =
                do_carries_extent && ambiguous_ragged_partition.at(node.alpha_node);
            if (non_do_operand_carries_extent || !do_carries_extent || do_partition_ambiguous ||
                !do_offsets_slot.has_value() || !query_offsets_slot.has_value() ||
                do_offsets_slot.value() != query_offsets_slot.value()) {
                throw std::runtime_error(
                    "ragged Attention backward dO must be the only implicit ragged extent and must carry the same row partition as the query/output domain.");
            }

            depends_on_ragged_extent[node_idx] = false;
            ragged_offsets_input_slot[node_idx] = std::nullopt;
            ambiguous_ragged_partition[node_idx] = false;
            continue;
        }

        if (node.op == ExprOp::BROADCAST_TO) {
            throw std::runtime_error(
                "BROADCAST_TO may not consume a value carrying ragged runtime extent; "
                "use SEGMENTED_BROADCAST for ragged row-wise expansion.");
        }

        if (isStageBoundaryOp(node.op) || node.op == ExprOp::ROPE || node.op == ExprOp::TRANSPOSE ||
            node.op == ExprOp::TAKE_ALONG_AXIS) {
            throw std::runtime_error(
                "an expression carrying ragged runtime extent reached an unsupported operation " +
                opName(node.op) + " (node " + std::to_string(node_idx) +
                "); use an explicit ragged operation or adapter.");
        }
    }
}

static uint32_t peelExplicitTransposeChain(const PhysicalExpression& expr, uint32_t node_idx, bool& transpose_toggled) {
    transpose_toggled = false;
    uint32_t current = node_idx;
    while (current != UINT32_MAX && current < expr.nodes.size() && expr.nodes[current].op == ExprOp::TRANSPOSE) {
        const ExprNode& transpose = expr.nodes[current];
        if (transpose.lhs == UINT32_MAX || transpose.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Transpose node missing valid lhs input while peeling matmul/gemm transpose dependency.");
        }
        transpose_toggled = !transpose_toggled;
        current = transpose.lhs;
    }
    return current;
}

static void collectExternalValueIds(const PhysicalExpression& expr,
                                    const std::unordered_set<uint32_t>& region_nodes,
                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                    std::unordered_set<uint32_t>& external_value_ids) {
    auto addExternalValue = [&](uint32_t parent_idx) {
        if (parent_idx == UINT32_MAX)
            return;

        if (region_nodes.contains(parent_idx))
            return;

        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("External dependency node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        if (parent.op == ExprOp::INPUT || parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            external_value_ids.insert(parent.input_slot);
            return;
        }

        if (isStageBoundaryOp(parent.op)) {
            auto it = node_output_value_id.find(parent_idx);
            if (it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for boundary dependency.");
            }
            external_value_ids.insert(it->second);
            return;
        }

        throw std::runtime_error("Found non-boundary dependency outside fusable region.");
    };

    for (uint32_t node_idx : region_nodes) {
        const ExprNode& node = expr.nodes[node_idx];

        if (node.op == ExprOp::INPUT || node.op == ExprOp::RUNTIME_SCALAR || node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            external_value_ids.insert(node.input_slot);
            continue;
        }

        if (Expression::isLeafOp(node.op)) {
            continue;
        }

        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                addExternalValue(input_node);
            }
            continue;
        }

        addExternalValue(node.lhs);
        if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
            addExternalValue(node.rope_effective_sequence_length_node);
        }
        if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
            addExternalValue(node.rope_position_ids_node);
        }

        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            addExternalValue(node.rhs);
        }
        if (Expression::isTernaryOp(node.op)) {
            addExternalValue(node.aux);
        }
        if (node.op == ExprOp::ATTENTION && node.attention_use_bias) {
            addExternalValue(node.alpha_node);
        }
        if (node.op == ExprOp::ATTENTION && node.attention_use_padding_mask) {
            addExternalValue(node.attention_seq_len_q_node);
            addExternalValue(node.attention_seq_len_kv_node);
        }
        if (node.op == ExprOp::ATTENTION && node.attention_use_ragged_offsets) {
            addExternalValue(node.attention_ragged_offset_q_node);
            addExternalValue(node.attention_ragged_offset_kv_node);
        }
        if (node.op == ExprOp::ATTENTION && node.attention_use_paged_kv_cache) {
            addExternalValue(node.attention_page_table_k_node);
            addExternalValue(node.attention_page_table_v_node);
        }
        if (node.op == ExprOp::ATTENTION && node.attention_dropout_probability > 0.0f) {
            addExternalValue(node.attention_dropout_seed_node);
            addExternalValue(node.attention_dropout_offset_node);
        }
        if (node.op == ExprOp::ATTENTION && node.attention_use_fp8_forward_scaling) {
            addExternalValue(node.attention_descale_q_node);
            addExternalValue(node.attention_descale_k_node);
            addExternalValue(node.attention_descale_v_node);
            addExternalValue(node.attention_descale_s_node);
            addExternalValue(node.attention_scale_s_node);
            addExternalValue(node.attention_scale_o_node);
            addExternalValue(node.attention_amax_s_node);
            addExternalValue(node.attention_amax_o_node);
        }
        if (isAttentionBackwardOp(node.op)) {
            addExternalValue(node.alpha_node);
            if (node.attention_use_bias) {
                addExternalValue(node.beta_node);
            }
            if (node.attention_use_padding_mask) {
                addExternalValue(node.attention_seq_len_q_node);
                addExternalValue(node.attention_seq_len_kv_node);
            }
            if (node.attention_use_ragged_offsets) {
                addExternalValue(node.attention_ragged_offset_q_node);
                addExternalValue(node.attention_ragged_offset_kv_node);
            }
            if (node.attention_use_paged_kv_cache) {
                addExternalValue(node.attention_page_table_k_node);
                addExternalValue(node.attention_page_table_v_node);
            }
            if (node.attention_dropout_probability > 0.0f) {
                addExternalValue(node.attention_dropout_seed_node);
                addExternalValue(node.attention_dropout_offset_node);
            }
        }
    }
}

static bool setsOverlap(const std::unordered_set<uint32_t>& a, const std::unordered_set<uint32_t>& b) {
    if (a.size() > b.size()) {
        return setsOverlap(b, a);
    }

    for (uint32_t v : a) {
        if (b.contains(v)) {
            return true;
        }
    }

    return false;
}

static const char* fusedOpTag(ExprOp op) {
    switch (op) {
        case ExprOp::INPUT:
            return "IN";
        case ExprOp::SCALAR_FP:
            return "F";
        case ExprOp::RUNTIME_SCALAR:
            return "RSC";
        case ExprOp::TENSOR_RUNTIME_SCALAR:
            return "TRSC";
        case ExprOp::ADD:
            return "ADD";
        case ExprOp::SUB:
            return "SUB";
        case ExprOp::MUL:
            return "MUL";
        case ExprOp::DIV:
            return "DIV";
        case ExprOp::EQUAL:
            return "EQ";
        case ExprOp::NOT_EQUAL:
            return "NE";
        case ExprOp::LESS:
            return "LT";
        case ExprOp::LESS_EQUAL:
            return "LE";
        case ExprOp::GREATER:
            return "GT";
        case ExprOp::GREATER_EQUAL:
            return "GE";
        case ExprOp::LOGICAL_AND:
            return "LAND";
        case ExprOp::LOGICAL_OR:
            return "LOR";
        case ExprOp::LOGICAL_NOT:
            return "LNOT";
        case ExprOp::CAST:
            return "CAST";
        case ExprOp::BROADCAST_TO:
            return "BROADCAST_TO";
        case ExprOp::RAGGED_VALUEWISE_EXTENT:
            return "RAGGED_EXTENT";
        case ExprOp::WHERE:
            return "WHERE";
        case ExprOp::DROPOUT:
            return "DROPOUT";
        case ExprOp::NEG:
            return "NEG";
        case ExprOp::ABS:
            return "ABS";
        case ExprOp::CEIL:
            return "CEIL";
        case ExprOp::FLOOR:
            return "FLOOR";
        case ExprOp::ROUND:
            return "ROUND";
        case ExprOp::TRUNC:
            return "TRUNC";
        case ExprOp::SIN:
            return "SIN";
        case ExprOp::COS:
            return "COS";
        case ExprOp::TAN:
            return "TAN";
        case ExprOp::ASIN:
            return "ASIN";
        case ExprOp::ACOS:
            return "ACOS";
        case ExprOp::ATAN:
            return "ATAN";
        case ExprOp::SINH:
            return "SINH";
        case ExprOp::COSH:
            return "COSH";
        case ExprOp::ASINH:
            return "ASINH";
        case ExprOp::ACOSH:
            return "ACOSH";
        case ExprOp::ATANH:
            return "ATANH";
        case ExprOp::ERF:
            return "ERF";
        case ExprOp::ERFC:
            return "ERFC";
        case ExprOp::ERFCX:
            return "ERFCX";
        case ExprOp::ERFINV:
            return "ERFINV";
        case ExprOp::ERFCINV:
            return "ERFCINV";
        case ExprOp::TGAMMA:
            return "TGAMMA";
        case ExprOp::LGAMMA:
            return "LGAMMA";
        case ExprOp::DIGAMMA:
            return "DIGAMMA";
        case ExprOp::EXP:
            return "EXP";
        case ExprOp::EXPM1:
            return "EXPM1";
        case ExprOp::EXP2:
            return "EXP2";
        case ExprOp::EXP10:
            return "EXP10";
        case ExprOp::LN:
            return "LOG";
        case ExprOp::LOG1P:
            return "LOG1P";
        case ExprOp::LOG2:
            return "LOG2";
        case ExprOp::LOG10:
            return "LOG10";
        case ExprOp::SQRT:
            return "SQRT";
        case ExprOp::TANH:
            return "TANH";
        case ExprOp::NORMCDF:
            return "NORMCDF";
        case ExprOp::ROPE:
            return "ROPE";
        case ExprOp::SOFTMAX:
            return "SOFTMAX";
        case ExprOp::RAGGED_SOFTMAX_BACKWARD:
            return "RAGGED_SOFTMAX_BACKWARD";
        case ExprOp::FILL:
            return "FILL";
        case ExprOp::RESHAPE:
            return "RESHAPE";
        case ExprOp::STRIDED_VIEW:
            return "VIEW";
        case ExprOp::STRIDED_VIEW_BACKWARD:
            return "VIEW_BW";
        case ExprOp::UNSQUEEZE:
            return "UNSQ";
        case ExprOp::SQUEEZE:
            return "SQZ";
        case ExprOp::TRANSPOSE:
            return "TRANSPOSE";
        case ExprOp::TAKE_ALONG_AXIS:
            return "TAKE";
        case ExprOp::POW:
            return "POW";
        case ExprOp::MIN:
            return "MIN";
        case ExprOp::MAX:
            return "MAX";
        case ExprOp::MIN_GRAD_LEFT:
            return "MIN_GL";
        case ExprOp::MIN_GRAD_RIGHT:
            return "MIN_GR";
        case ExprOp::MAX_GRAD_LEFT:
            return "MAX_GL";
        case ExprOp::MAX_GRAD_RIGHT:
            return "MAX_GR";
        case ExprOp::STOCHASTIC_ROUND_BF16:
            return "SRND_BF16";
        case ExprOp::STOCHASTIC_ROUND_FP16:
            return "SRND_FP16";
        case ExprOp::STOCHASTIC_ROUND_FP8_E4M3:
            return "SRND_E4M3";
        case ExprOp::STOCHASTIC_ROUND_FP8_E5M2:
            return "SRND_E5M2";
        case ExprOp::REDUCE_SUM:
            return "RSUM";
        case ExprOp::REDUCE_PROD:
            return "RPROD";
        case ExprOp::REDUCE_MIN:
            return "RMIN";
        case ExprOp::REDUCE_MAX:
            return "RMAX";
        case ExprOp::REDUCE_ARGMIN:
            return "RARGMIN";
        case ExprOp::REDUCE_ARGMAX:
            return "RARGMAX";
        case ExprOp::REDUCE_MIN_BACKWARD:
            return "RMIN_BW";
        case ExprOp::REDUCE_MAX_BACKWARD:
            return "RMAX_BW";
        case ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD:
            return "SEG_RMIN_BW";
        case ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD:
            return "SEG_RMAX_BW";
        case ExprOp::SCAN_MIN_BACKWARD:
            return "SCAN_MIN_BW";
        case ExprOp::SCAN_MAX_BACKWARD:
            return "SCAN_MAX_BW";
        case ExprOp::SEGMENTED_SCAN_MIN_BACKWARD:
            return "SEG_SCAN_MIN_BW";
        case ExprOp::SEGMENTED_SCAN_MAX_BACKWARD:
            return "SEG_SCAN_MAX_BW";
        case ExprOp::REDUCE_AVG:
            return "RAVG";
        case ExprOp::REDUCE_NORM1:
            return "RNORM1";
        case ExprOp::REDUCE_NORM2:
            return "RNORM2";
        case ExprOp::REDUCE_SUM_SQUARES:
            return "RSUMSQ";
        case ExprOp::SCAN:
            return "SCAN";
        case ExprOp::SEGMENTED_SCAN:
            return "SEGMENTED_SCAN";
        case ExprOp::SEGMENTED_REDUCE_SUM:
            return "SEG_REDUCE_SUM";
        case ExprOp::SEGMENTED_REDUCE_MIN:
            return "SEG_REDUCE_MIN";
        case ExprOp::SEGMENTED_REDUCE_MAX:
            return "SEG_REDUCE_MAX";
        case ExprOp::SEGMENTED_REDUCE_MEAN:
            return "SEG_REDUCE_MEAN";
        case ExprOp::SEGMENTED_BROADCAST:
            return "SEG_BROADCAST";
        case ExprOp::RMSNORM:
            return "RMSNORM";
        case ExprOp::LAYERNORM:
            return "LAYERNORM";
        case ExprOp::RMSNORM_BACKWARD_X:
            return "RMSNORM_BW_X";
        case ExprOp::RMSNORM_BACKWARD_SCALE:
            return "RMSNORM_BW_SCALE";
        case ExprOp::EMBEDDING_LOOKUP:
            return "EMBEDDING_LOOKUP";
        case ExprOp::MATMUL:
            return "MATMUL";
        case ExprOp::GEMM:
            return "GEMM";
        case ExprOp::ATTENTION:
            return "ATTENTION";
        case ExprOp::ATTENTION_BACKWARD_Q:
            return "ATTN_BW_Q";
        case ExprOp::ATTENTION_BACKWARD_K:
            return "ATTN_BW_K";
        case ExprOp::ATTENTION_BACKWARD_V:
            return "ATTN_BW_V";
        case ExprOp::ATTENTION_BACKWARD_BIAS:
            return "ATTN_BW_BIAS";
        case ExprOp::CONV2D:
            return "CONV2D";
        case ExprOp::CONV2D_BACKWARD_DATA:
            return "CONV2D_BWD_DATA";
        case ExprOp::CONV2D_BACKWARD_FILTER:
            return "CONV2D_BWD_FILTER";
        case ExprOp::CONV3D:
            return "CONV3D";
        case ExprOp::CONV3D_BACKWARD_DATA:
            return "CONV3D_BWD_DATA";
        case ExprOp::CONV3D_BACKWARD_FILTER:
            return "CONV3D_BWD_FILTER";
        case ExprOp::RAGGED_CONV1D_CAUSAL:
            return "RAGGED_CONV1D_CAUSAL";
        case ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_DATA:
            return "RAGGED_CONV1D_CAUSAL_BWD_DATA";
        case ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_FILTER:
            return "RAGGED_CONV1D_CAUSAL_BWD_FILTER";
        case ExprOp::DIRECT_CONV1D:
            return "DIRECT_CONV1D";
        case ExprOp::DIRECT_CONV1D_BACKWARD_X:
            return "DIRECT_CONV1D_BW_X";
        case ExprOp::DIRECT_CONV1D_BACKWARD_FILTER:
            return "DIRECT_CONV1D_BW_FILTER";
        case ExprOp::DIRECT_CONV1D_BACKWARD_BIAS:
            return "DIRECT_CONV1D_BW_BIAS";
        default:
            throw std::runtime_error("Unsupported ExprOp tag, value: " + to_string((int)op));
    }
}

static std::string optionalDTypeSignature(const std::optional<DataType>& dtype) {
    if (!dtype.has_value()) {
        return "none";
    }
    return TensorDescriptor::getElementTypeName(dtype.value());
}

shared_ptr<CompiledEquation> EquationCompiler::loadCubin(const EquationCacheKey& key,
                                                         const vector<char>& cubin,
                                                         const string& kernel_name,
                                                         const std::vector<NamedInput::Kind>& input_kinds,
                                                         const std::vector<DataType>& input_dtypes,
                                                         const std::vector<DataType>& output_dtypes,
                                                         int device_num) {
    compiledEquationBuildCounterForTests.fetch_add(1, std::memory_order_relaxed);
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

size_t EquationCompiler::compiledEquationCacheEntryCountForTests() {
    return compiledEquationCache.size() + specializedBroadcastCache.size();
}

uint64_t EquationCompiler::compiledEquationBuildCountForTests() {
    return compiledEquationBuildCounterForTests.load(std::memory_order_relaxed);
}

shared_ptr<CompiledEquation> EquationCompiler::compilePaddedRaggedPointwiseStage(
    const PhysicalExecutionStage& stage,
    const EquationSignature& sig,
    const std::vector<PaddedRaggedPointwiseInputAccess>& input_access,
    uint64_t batch_size,
    uint64_t channels) {
    if (stage.kind != PhysicalExecutionStage::Kind::FusedKernel) {
        throw std::runtime_error("compilePaddedRaggedPointwiseStage called on non-fused stage.");
    }
    if (input_access.size() != stage.expr.inputs.size()) {
        throw std::runtime_error("Padded-ragged pointwise input-access metadata does not match stage inputs.");
    }
    ensureCudaContextCurrent(sig.device_num);

    std::string canonical = canonicalize(stage);
    canonical += "|t8b_padded_pointwise:B=" + std::to_string(batch_size) + ";C=" + std::to_string(channels) + ";access=";
    for (PaddedRaggedPointwiseInputAccess access : input_access) {
        canonical += std::to_string(static_cast<unsigned int>(access));
        canonical += ',';
    }
    EquationCacheKey key(canonical, sig, true);
    if (shared_ptr<CompiledEquation> hit = cacheLookup(key)) {
        return hit;
    }

    std::vector<NamedInput::Kind> input_kinds;
    input_kinds.reserve(stage.expr.inputs.size());
    for (const NamedInput& input : stage.expr.inputs) {
        input_kinds.push_back(input.kind);
    }
    const std::vector<DataType> input_dtypes = collectCompiledInputDTypes(stage.expr);
    const std::vector<DataType> output_dtypes = collectCompiledOutputDTypes(stage);
    const std::string kernel_name = "padded_ragged_pointwise";
    const std::string cuda_src =
        CudaSourceEmitter::emitPaddedRaggedPointwise(stage, input_access, batch_size, channels, kernel_name);
    vector<char> ltoir = compileToLtoIr(cuda_src, kernel_name, sig);
    vector<char> cubin = linkToCubin(ltoir, sig);
    auto compiled = loadCubin(key, cubin, kernel_name, input_kinds, input_dtypes, output_dtypes, sig.device_num);
    compiled->launch_kind = CompiledEquation::LaunchKind::Flat;
    compiled->elements_per_thread = 1;
    compiled->uses_uint32_numel_arg = true;
    compiled->uses_device_runtime_extent = false;
    cacheInsert(key, compiled);
    return compiled;
}

shared_ptr<CompiledReduction> EquationCompiler::compileReduction(const PhysicalExpression& expr) {
    if (expr.numInputs() != 1) {
        throw std::runtime_error("Reduction stage must have exactly one input.");
    }

    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Reduction stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isValueReductionOp(node.op)) {
        throw std::runtime_error("Reduction stage output node is not a supported value reduction op.");
    }

    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("Reduction node is missing its input.");
    }

    if (node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Reduction node lhs is out of range.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Reduction stage input must be a local INPUT node.");
    }

    if (!input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Reduction input node missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Reduction node missing resolved output_dtype.");
    }
    if (!isSupportedFusionFloatingType(node.output_dtype.value())) {
        throw std::runtime_error("Floating-point reduction stage requested unsupported output dtype.");
    }
    if (!node.compute_dtype.has_value() || node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("Floating-point reduction stages must compute in FP32.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());

    return make_shared<CompiledReduction>(
        node.op, node.reduction_axes, node.squeeze_axes, supported_input_dtype, node.output_dtype.value(), node.compute_dtype);
}

shared_ptr<CompiledArgMinMax> EquationCompiler::compileArgMinMax(const PhysicalExpression& expr) {
    if (expr.numInputs() != 1) {
        throw std::runtime_error("ArgMinMax stage must have exactly one input.");
    }

    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("ArgMinMax stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isArgMinMaxOp(node.op)) {
        throw std::runtime_error("ArgMinMax stage output node is not a supported arg min/max op.");
    }

    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("ArgMinMax node is missing its input.");
    }

    if (node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("ArgMinMax node lhs is out of range.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error("ArgMinMax stage input must be a local INPUT node.");
    }

    if (!input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("ArgMinMax input node missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("ArgMinMax node missing resolved output_dtype.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());

    return make_shared<CompiledArgMinMax>(
        node.op, node.reduction_axes, node.squeeze_axes, supported_input_dtype, node.output_dtype.value(), node.compute_dtype);
}

shared_ptr<CompiledSegmentedReduction> EquationCompiler::compileSegmentedReduction(const PhysicalExpression& expr) {
    if (expr.numInputs() != 2) {
        throw std::runtime_error("Segmented-reduction stage must have exactly two inputs: values and offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-reduction stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isSegmentedReduceOp(node.op)) {
        throw std::runtime_error("Segmented-reduction stage output node is not a supported segmented reduction op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-reduction node is missing values or offsets input.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& offsets_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || offsets_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Segmented-reduction stage inputs must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !offsets_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Segmented-reduction input nodes missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Segmented-reduction node missing resolved output_dtype.");
    }
    if (!SegmentedReducer::isOffsetDataTypeSupported(offsets_node.input_tensor_dtype.value())) {
        throw std::runtime_error("Expression segmented-reduction offsets dtype must be UINT32 or UINT64.");
    }

    const DataType input_dtype = input_node.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    if (!SegmentedReducer::isInputDataTypeSupported(input_dtype)) {
        throw std::runtime_error("Expression segmented-reduction input dtype is not supported.");
    }
    // SegmentedReducer converts source storage to FP32 for accumulation and
    // converts once to the configured output storage dtype.  Do not force an
    // input materialization merely because a caller requests FP32 reduction
    // statistics from FP8/FP16/BF16 ragged values.
    try {
        (void)SegmentedReducer(node.op == ExprOp::SEGMENTED_REDUCE_SUM ? ReductionOp::Sum :
                                   node.op == ExprOp::SEGMENTED_REDUCE_MIN ? ReductionOp::Min :
                                   node.op == ExprOp::SEGMENTED_REDUCE_MAX ? ReductionOp::Max : ReductionOp::Mean,
                                   output_dtype)
            .resolveOutputDataType(input_dtype);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("Expression segmented-reduction output dtype is not supported: ") + e.what());
    }
    switch (node.op) {
        case ExprOp::SEGMENTED_REDUCE_SUM:
        case ExprOp::SEGMENTED_REDUCE_MIN:
        case ExprOp::SEGMENTED_REDUCE_MAX:
        case ExprOp::SEGMENTED_REDUCE_MEAN:
            break;
        default:
            throw std::runtime_error("Unsupported segmented-reduction op.");
    }

    if (node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("Expression segmented-reduction elements-per-value metadata must be non-zero.");
    }

    return make_shared<CompiledSegmentedReduction>(node.op,
                                                   input_dtype,
                                                   node.output_dtype.value(),
                                                   offsets_node.input_tensor_dtype.value(),
                                                   node.ragged_runtime_elements_per_value);
}

shared_ptr<CompiledSegmentedBroadcast> EquationCompiler::compileSegmentedBroadcast(const PhysicalExpression& expr) {
    if (expr.numInputs() != 2) {
        throw std::runtime_error("Segmented-broadcast stage must have exactly two inputs.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-broadcast stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isSegmentedBroadcastOp(node.op)) {
        throw std::runtime_error("Segmented-broadcast stage output node is not SEGMENTED_BROADCAST.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-broadcast node is missing per-segment values or offsets input.");
    }
    if (node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("Segmented-broadcast node is missing packed output-capacity metadata.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& offsets_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || offsets_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Segmented-broadcast stage inputs must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !offsets_node.input_tensor_dtype.has_value() || !node.output_dtype.has_value()) {
        throw std::runtime_error("Segmented-broadcast stage is missing resolved dtypes.");
    }
    if (!isCanonicalRowPartitionOffsetDataType(offsets_node.input_tensor_dtype.value())) {
        throw std::runtime_error("Segmented-broadcast offsets dtype must be UINT32 or UINT64.");
    }
    if (input_node.input_tensor_dtype.value() != node.output_dtype.value()) {
        throw std::runtime_error("Segmented-broadcast input and output dtypes must match.");
    }

    switch (node.output_dtype.value()) {
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::FP16:
        case DataType::BF16:
        case DataType::FP32:
        case DataType::FP64:
            break;
        default:
            throw std::runtime_error("Segmented-broadcast requires a floating expression dtype.");
    }

    return make_shared<CompiledSegmentedBroadcast>(input_node.input_tensor_dtype.value(),
                                                   node.output_dtype.value(),
                                                   offsets_node.input_tensor_dtype.value(),
                                                   node.ragged_runtime_max_active_values,
                                                   node.ragged_runtime_elements_per_value,
                                                   node.segmented_broadcast_normalize_by_length);
}

shared_ptr<CompiledRaggedConv1dCausal> EquationCompiler::compileRaggedConv1dCausal(const PhysicalExpression& expr) {
    if (expr.numInputs() != 3) {
        throw std::runtime_error("Ragged causal Conv1D stage must have exactly values, filter, and offsets inputs.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isRaggedConv1dCausalOp(node.op)) {
        throw std::runtime_error("Ragged causal Conv1D stage output node has the wrong op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D node is missing values, filter, or offsets input.");
    }

    const ExprNode& values = expr.nodes[node.lhs];
    const ExprNode& filter = expr.nodes[node.rhs];
    const ExprNode& offsets = expr.nodes[node.aux];
    if (values.op != ExprOp::INPUT || filter.op != ExprOp::INPUT || offsets.op != ExprOp::INPUT) {
        throw std::runtime_error("Ragged causal Conv1D stage operands must be local INPUT nodes.");
    }
    auto inputDtypeForPlanning = [](const ExprNode& input, const char* label) -> DataType {
        // Runtime compilation has input_tensor_dtype after tensor binding. Structural
        // compiler inspection may happen earlier, when an INPUT still carries only
        // its declared output_dtype. Prefer the bound dtype when present so runtime
        // behavior is unchanged; otherwise use the declared logical dtype.
        if (input.input_tensor_dtype.has_value()) {
            return input.input_tensor_dtype.value();
        }
        if (input.output_dtype.has_value()) {
            return input.output_dtype.value();
        }
        throw std::runtime_error(std::string("Ragged causal Conv1D ") + label + " input is missing dtype.");
    };
    const DataType valuesDtype = inputDtypeForPlanning(values, "values");
    const DataType filterDtype = inputDtypeForPlanning(filter, "filter");
    const DataType offsetsDtype = inputDtypeForPlanning(offsets, "offsets");
    if (!node.output_dtype.has_value() || !node.compute_dtype.has_value()) {
        throw std::runtime_error("Ragged causal Conv1D stage is missing output or compute dtype.");
    }
    if (!isCanonicalRowPartitionOffsetDataType(offsetsDtype)) {
        throw std::runtime_error("Ragged causal Conv1D offsets dtype must be UINT32 or UINT64.");
    }
    auto raggedConv1dCudnnDTypeSupported = [](DataType dtype) {
        return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32;
    };
    const DataType outputDtype = node.output_dtype.value();
    const DataType computeDtype = node.compute_dtype.value();
    if (!raggedConv1dCudnnDTypeSupported(valuesDtype) || !raggedConv1dCudnnDTypeSupported(filterDtype) ||
        !raggedConv1dCudnnDTypeSupported(outputDtype)) {
        throw std::runtime_error(
            "Ragged causal Conv1D uses the padded cuDNN Frontend backend and currently supports only FP16, BF16, "
            "and FP32 value/filter/output dtypes; no alternate convolution backend is used.");
    }
    if (!convolutionComputeDTypeIsCompatibleWithTensorDTypes({valuesDtype, filterDtype, outputDtype}, computeDtype)) {
        throw std::runtime_error(
            "Ragged causal Conv1D received an unsupported cuDNN compute dtype for the tensor dtypes; "
            "no alternate convolution backend is used.");
    }
    if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
        node.ragged_runtime_max_values_per_row == 0 ||
        node.ragged_runtime_max_values_per_row > node.ragged_runtime_max_active_values ||
        node.ragged_conv1d_input_channels == 0 || node.ragged_conv1d_output_channels == 0 ||
        node.ragged_conv1d_kernel_width == 0 || node.ragged_conv1d_groups == 0 ||
        node.ragged_conv1d_input_channels % node.ragged_conv1d_groups != 0 ||
        node.ragged_conv1d_output_channels % node.ragged_conv1d_groups != 0) {
        throw std::runtime_error("Ragged causal Conv1D node is missing logical geometry metadata.");
    }
    if (node.ragged_conv_spatial_1d.stride != 1 || node.ragged_conv_spatial_1d.dilation <= 0) {
        throw std::runtime_error("Ragged causal Conv1D requires stride=1 and positive dilation.");
    }
    const ConvolutionSpatial1d expected =
        ConvolutionSpatial1d::causal(node.ragged_conv1d_kernel_width, 1, node.ragged_conv_spatial_1d.dilation);
    if (node.ragged_conv_spatial_1d.pre_padding != expected.pre_padding ||
        node.ragged_conv_spatial_1d.post_padding != expected.post_padding) {
        throw std::runtime_error("Ragged causal Conv1D stage carries non-causal padding.");
    }

    return make_shared<CompiledRaggedConv1dCausal>(valuesDtype,
                                                   filterDtype,
                                                   node.output_dtype.value(),
                                                   node.compute_dtype.value(),
                                                   offsetsDtype,
                                                   node.ragged_runtime_batch_size,
                                                   node.ragged_runtime_max_active_values,
                                                   node.ragged_runtime_max_values_per_row,
                                                   node.ragged_conv1d_input_channels,
                                                   node.ragged_conv1d_output_channels,
                                                   node.ragged_conv1d_kernel_width,
                                                   node.ragged_conv1d_groups,
                                                   node.ragged_conv_spatial_1d.dilation);
}

shared_ptr<CompiledRaggedConv1dCausalBackwardData> EquationCompiler::compileRaggedConv1dCausalBackwardData(
    const PhysicalExpression& expr) {
    if (expr.numInputs() != 3) {
        throw std::runtime_error(
            "Ragged causal Conv1D backward-data stage must have exactly filter, grad_output, and offsets inputs.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D backward-data stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isRaggedConv1dCausalBackwardDataOp(node.op)) {
        throw std::runtime_error("Ragged causal Conv1D backward-data stage output node has the wrong op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D backward-data node is missing filter, grad_output, or offsets input.");
    }

    const ExprNode& filter = expr.nodes[node.lhs];
    const ExprNode& grad_output = expr.nodes[node.rhs];
    const ExprNode& offsets = expr.nodes[node.aux];
    if (filter.op != ExprOp::INPUT || grad_output.op != ExprOp::INPUT || offsets.op != ExprOp::INPUT) {
        throw std::runtime_error("Ragged causal Conv1D backward-data stage operands must be local INPUT nodes.");
    }
    auto inputDtypeForPlanning = [](const ExprNode& input, const char* label) -> DataType {
        if (input.input_tensor_dtype.has_value()) {
            return input.input_tensor_dtype.value();
        }
        if (input.output_dtype.has_value()) {
            return input.output_dtype.value();
        }
        throw std::runtime_error(std::string("Ragged causal Conv1D backward-data ") + label + " input is missing dtype.");
    };
    const DataType filterDtype = inputDtypeForPlanning(filter, "filter");
    const DataType gradOutputDtype = inputDtypeForPlanning(grad_output, "grad_output");
    const DataType offsetsDtype = inputDtypeForPlanning(offsets, "offsets");
    if (!node.output_dtype.has_value() || !node.compute_dtype.has_value()) {
        throw std::runtime_error("Ragged causal Conv1D backward-data stage is missing output or compute dtype.");
    }
    if (!isCanonicalRowPartitionOffsetDataType(offsetsDtype)) {
        throw std::runtime_error("Ragged causal Conv1D backward-data offsets dtype must be UINT32 or UINT64.");
    }
    auto frontendValueDTypeSupported = [](DataType dtype) {
        return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32;
    };
    const DataType outputDtype = node.output_dtype.value();
    const DataType computeDtype = node.compute_dtype.value();
    if (!frontendValueDTypeSupported(filterDtype) || !frontendValueDTypeSupported(gradOutputDtype) ||
        !frontendValueDTypeSupported(outputDtype)) {
        throw std::runtime_error(
            "Ragged causal Conv1D backward-data uses the padded cuDNN Frontend backend and currently supports only "
            "FP16, BF16, and FP32 filter/gradient dtypes; no alternate convolution backend is used.");
    }
    if (!convolutionComputeDTypeIsCompatibleWithTensorDTypes({filterDtype, gradOutputDtype, outputDtype}, computeDtype)) {
        throw std::runtime_error(
            "Ragged causal Conv1D backward-data received an unsupported cuDNN compute dtype for the tensor dtypes; "
            "no alternate convolution backend is used.");
    }
    if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
        node.ragged_runtime_max_values_per_row == 0 ||
        node.ragged_runtime_max_values_per_row > node.ragged_runtime_max_active_values ||
        node.ragged_conv1d_input_channels == 0 || node.ragged_conv1d_output_channels == 0 ||
        node.ragged_conv1d_kernel_width == 0 || node.ragged_conv1d_groups == 0 ||
        node.ragged_conv1d_input_channels % node.ragged_conv1d_groups != 0 ||
        node.ragged_conv1d_output_channels % node.ragged_conv1d_groups != 0) {
        throw std::runtime_error("Ragged causal Conv1D backward-data node is missing logical geometry metadata.");
    }
    if (node.ragged_runtime_elements_per_value != node.ragged_conv1d_input_channels) {
        throw std::runtime_error(
            "Ragged causal Conv1D backward-data output extent must match the input-channel count.");
    }
    if (node.ragged_conv_spatial_1d.stride != 1 || node.ragged_conv_spatial_1d.dilation <= 0) {
        throw std::runtime_error("Ragged causal Conv1D backward-data requires stride=1 and positive dilation.");
    }
    const ConvolutionSpatial1d expected =
        ConvolutionSpatial1d::causal(node.ragged_conv1d_kernel_width, 1, node.ragged_conv_spatial_1d.dilation);
    if (node.ragged_conv_spatial_1d.pre_padding != expected.pre_padding ||
        node.ragged_conv_spatial_1d.post_padding != expected.post_padding) {
        throw std::runtime_error("Ragged causal Conv1D backward-data stage carries non-causal padding.");
    }

    return make_shared<CompiledRaggedConv1dCausalBackwardData>(filterDtype,
                                                               gradOutputDtype,
                                                               outputDtype,
                                                               computeDtype,
                                                               offsetsDtype,
                                                               node.ragged_runtime_batch_size,
                                                               node.ragged_runtime_max_active_values,
                                                               node.ragged_runtime_max_values_per_row,
                                                               node.ragged_conv1d_input_channels,
                                                               node.ragged_conv1d_output_channels,
                                                               node.ragged_conv1d_kernel_width,
                                                               node.ragged_conv1d_groups,
                                                               node.ragged_conv_spatial_1d.dilation);
}

shared_ptr<CompiledRaggedConv1dCausalBackwardFilter> EquationCompiler::compileRaggedConv1dCausalBackwardFilter(
    const PhysicalExpression& expr) {
    if (expr.numInputs() != 3) {
        throw std::runtime_error(
            "Ragged causal Conv1D backward-filter stage must have exactly input, grad_output, and offsets inputs.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter stage output_node is out of range.");
    }
    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isRaggedConv1dCausalBackwardFilterOp(node.op)) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter stage output node has the wrong op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter node is missing input, grad_output, or offsets input.");
    }
    const ExprNode& input = expr.nodes[node.lhs];
    const ExprNode& grad_output = expr.nodes[node.rhs];
    const ExprNode& offsets = expr.nodes[node.aux];
    if (input.op != ExprOp::INPUT || grad_output.op != ExprOp::INPUT || offsets.op != ExprOp::INPUT) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter stage operands must be local INPUT nodes.");
    }
    auto inputDtypeForPlanning = [](const ExprNode& operand, const char* label) -> DataType {
        if (operand.input_tensor_dtype.has_value()) return operand.input_tensor_dtype.value();
        if (operand.output_dtype.has_value()) return operand.output_dtype.value();
        throw std::runtime_error(std::string("Ragged causal Conv1D backward-filter ") + label + " input is missing dtype.");
    };
    const DataType inputDtype = inputDtypeForPlanning(input, "X");
    const DataType gradOutputDtype = inputDtypeForPlanning(grad_output, "grad_output");
    const DataType offsetsDtype = inputDtypeForPlanning(offsets, "offsets");
    if (!node.output_dtype.has_value() || !node.compute_dtype.has_value()) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter stage is missing output or compute dtype.");
    }
    if (!isCanonicalRowPartitionOffsetDataType(offsetsDtype)) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter offsets dtype must be UINT32 or UINT64.");
    }
    auto frontendValueDTypeSupported = [](DataType dtype) {
        return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32;
    };
    const DataType outputDtype = node.output_dtype.value();
    const DataType computeDtype = node.compute_dtype.value();
    if (!frontendValueDTypeSupported(inputDtype) || !frontendValueDTypeSupported(gradOutputDtype) ||
        !frontendValueDTypeSupported(outputDtype)) {
        throw std::runtime_error(
            "Ragged causal Conv1D backward-filter uses the padded cuDNN Frontend backend and currently supports only "
            "FP16, BF16, and FP32 X/dY/dW dtypes; no alternate convolution backend is used.");
    }
    if (!convolutionComputeDTypeIsCompatibleWithTensorDTypes({inputDtype, gradOutputDtype, outputDtype}, computeDtype)) {
        throw std::runtime_error(
            "Ragged causal Conv1D backward-filter received an unsupported cuDNN compute dtype for the tensor dtypes; "
            "no alternate convolution backend is used.");
    }
    if (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
        node.ragged_runtime_max_values_per_row == 0 ||
        node.ragged_runtime_max_values_per_row > node.ragged_runtime_max_active_values ||
        node.ragged_conv1d_input_channels == 0 || node.ragged_conv1d_output_channels == 0 ||
        node.ragged_conv1d_kernel_width == 0 || node.ragged_conv1d_groups == 0 ||
        node.ragged_conv1d_input_channels % node.ragged_conv1d_groups != 0 ||
        node.ragged_conv1d_output_channels % node.ragged_conv1d_groups != 0) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter node is missing logical geometry metadata.");
    }
    if (node.ragged_conv_spatial_1d.stride != 1 || node.ragged_conv_spatial_1d.dilation <= 0) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter requires stride=1 and positive dilation.");
    }
    const ConvolutionSpatial1d expected =
        ConvolutionSpatial1d::causal(node.ragged_conv1d_kernel_width, 1, node.ragged_conv_spatial_1d.dilation);
    if (node.ragged_conv_spatial_1d.pre_padding != expected.pre_padding ||
        node.ragged_conv_spatial_1d.post_padding != expected.post_padding) {
        throw std::runtime_error("Ragged causal Conv1D backward-filter stage carries non-causal padding.");
    }
    return make_shared<CompiledRaggedConv1dCausalBackwardFilter>(inputDtype,
                                                                 gradOutputDtype,
                                                                 outputDtype,
                                                                 computeDtype,
                                                                 offsetsDtype,
                                                                 node.ragged_runtime_batch_size,
                                                                 node.ragged_runtime_max_active_values,
                                                                 node.ragged_runtime_max_values_per_row,
                                                                 node.ragged_conv1d_input_channels,
                                                                 node.ragged_conv1d_output_channels,
                                                                 node.ragged_conv1d_kernel_width,
                                                                 node.ragged_conv1d_groups,
                                                                 node.ragged_conv_spatial_1d.dilation);
}

shared_ptr<CompiledScan> EquationCompiler::compileScan(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Scan stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isScanOp(node.op)) {
        throw std::runtime_error("Scan stage output node is not SCAN or SEGMENTED_SCAN.");
    }
    const bool segmented_by_offsets = node.op == ExprOp::SEGMENTED_SCAN;
    const uint64_t expected_inputs = segmented_by_offsets ? 2 : 1;
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("Scan stage has an unexpected number of inputs.");
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Scan node is missing its input.");
    }
    if (segmented_by_offsets && (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size())) {
        throw std::runtime_error("segmented_scan node is missing its offsets input.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error("Scan stage input must be a local INPUT node.");
    }

    if (!input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Scan input node missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Scan node missing resolved output_dtype.");
    }
    const DataType input_dtype = input_node.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    if (!SegmentedScan::isSupported(segmentedScanOpFor(node.scan_op), input_dtype, output_dtype)) {
        throw std::runtime_error("Expression scan from " + TensorDescriptor::getElementTypeName(input_dtype) + " to " +
                                 TensorDescriptor::getElementTypeName(output_dtype) +
                                 " is not supported: a scan writes its input's dtype, a float sum or product may "
                                 "write any float dtype, and an arg scan writes UINT32 indices.");
    }

    std::optional<DataType> offset_dtype = std::nullopt;
    if (segmented_by_offsets) {
        const ExprNode& offsets_node = expr.nodes[node.rhs];
        if (offsets_node.op != ExprOp::INPUT) {
            throw std::runtime_error("segmented_scan offsets must be a local INPUT node in the scan stage.");
        }
        if (!offsets_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error("segmented_scan offsets node missing resolved input_tensor_dtype.");
        }
        if (!SegmentedScan::isOffsetDataTypeSupported(offsets_node.input_tensor_dtype.value())) {
            throw std::runtime_error("Expression segmented_scan offsets must be UINT32 or UINT64.");
        }
        offset_dtype = offsets_node.input_tensor_dtype.value();
    }

    return make_shared<CompiledScan>(node.scan_op,
                                     node.scan_mode,
                                     node.scan_axis,
                                     node.scan_reverse,
                                     segmented_by_offsets,
                                     input_dtype,
                                     output_dtype,
                                     offset_dtype);
}

shared_ptr<CompiledSoftmax> EquationCompiler::compileSoftmax(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Softmax stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isSoftmaxOp(node.op)) {
        throw std::runtime_error("Softmax stage output node is not a softmax operation.");
    }
    const bool backward = node.op == ExprOp::RAGGED_SOFTMAX_BACKWARD;
    const bool ragged = node.ragged_runtime_offsets_input_slot != UINT32_MAX;
    const size_t expected_inputs = backward ? 3u : (ragged ? 2u : 1u);
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("Softmax stage input count does not match its dense/ragged forward/backward contract.");
    }
    if (backward && !ragged) {
        throw std::runtime_error("RAGGED_SOFTMAX_BACKWARD requires structural row-partition metadata.");
    }
    if (node.softmax_mode != CUDNN_SOFTMAX_MODE_CHANNEL) {
        if (ragged || backward) {
            throw std::runtime_error("Ragged Softmax supports only CHANNEL mode over the final trailing dimension.");
        }
    }
    if (ragged && node.softmax_algorithm != CUDNN_SOFTMAX_ACCURATE && node.softmax_algorithm != CUDNN_SOFTMAX_LOG) {
        throw std::runtime_error("Ragged Softmax supports only ACCURATE Softmax or LOG Softmax algorithms.");
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Softmax node is missing its primary input.");
    }
    const ExprNode& input_node = expr.nodes[node.lhs];
    if (input_node.op != ExprOp::INPUT || !input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("Softmax primary input must be a local INPUT with resolved dtype.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Softmax node missing resolved output_dtype.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    if (ragged && node.output_dtype.value() != supported_input_dtype) {
        throw std::runtime_error("Ragged Softmax forward/backward requires output storage dtype to match the cuDNN input dtype.");
    }
    if (backward) {
        if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size() || node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Ragged Softmax backward is missing dY or offsets.");
        }
        const ExprNode& dy = expr.nodes[node.rhs];
        const ExprNode& offsets = expr.nodes[node.aux];
        if (dy.op != ExprOp::INPUT || !dy.input_tensor_dtype.has_value() ||
            toSupportedInputDType(node.op, dy.input_tensor_dtype.value()) != supported_input_dtype) {
            throw std::runtime_error("Ragged Softmax backward requires Y and dY with the same supported dtype.");
        }
        if (offsets.op != ExprOp::INPUT || !offsets.input_tensor_dtype.has_value() ||
            !isCanonicalRowPartitionOffsetDataType(offsets.input_tensor_dtype.value())) {
            throw std::runtime_error("Ragged Softmax backward offsets must be canonical UINT32/UINT64 input.");
        }
    } else if (ragged) {
        if (node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Ragged Softmax offsets input slot is out of range.");
        }
        bool found_offsets_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value() ||
                    !isCanonicalRowPartitionOffsetDataType(candidate.input_tensor_dtype.value())) {
                    throw std::runtime_error("Ragged Softmax offsets must be canonical UINT32/UINT64 input.");
                }
                found_offsets_input = true;
                break;
            }
        }
        if (!found_offsets_input) {
            throw std::runtime_error("Ragged Softmax offsets slot does not reference a local INPUT node.");
        }
    }
    if (ragged && (node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values == 0 ||
                   node.ragged_runtime_elements_per_value == 0)) {
        throw std::runtime_error("Ragged Softmax stage is missing runtime partition metadata.");
    }

    return make_shared<CompiledSoftmax>(node.softmax_algorithm,
                                        node.softmax_mode,
                                        supported_input_dtype,
                                        node.output_dtype.value(),
                                        backward,
                                        node.ragged_runtime_offsets_input_slot,
                                        node.ragged_runtime_batch_size,
                                        node.ragged_runtime_max_active_values,
                                        node.ragged_runtime_elements_per_value);
}

shared_ptr<CompiledRmsNorm> EquationCompiler::compileRmsNorm(const PhysicalExpression& expr) {
    if (expr.numInputs() != 2 && expr.numInputs() != 3) {
        throw std::runtime_error("RMSNorm stage must have feature input and scale, plus optional structural row-partition offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isRmsNormOp(node.op)) {
        throw std::runtime_error("RMSNorm stage output node is not RMSNORM.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm node is missing input or scale.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& scale_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || scale_node.op != ExprOp::INPUT) {
        throw std::runtime_error("RMSNorm stage inputs must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !scale_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("RMSNorm stage input nodes are missing resolved input_tensor_dtype.");
    }
    if (!node.output_dtype.has_value() || !node.compute_dtype.has_value()) {
        throw std::runtime_error("RMSNorm node is missing resolved dtype metadata.");
    }
    if (node.rms_norm_normalized_feature_count == 0) {
        throw std::runtime_error("RMSNorm node has zero normalized feature count.");
    }
    if (!(node.rms_norm_epsilon > 0.0)) {
        throw std::runtime_error("RMSNorm node epsilon must be > 0.");
    }

    if (node.rms_norm_packed_row_capacity != 0) {
        if (node.ragged_runtime_offsets_input_slot == UINT32_MAX || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values != node.rms_norm_packed_row_capacity) {
            throw std::runtime_error("Packed RMSNorm stage is missing its explicit row-partition runtime binding.");
        }
        if (node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed RMSNorm row-partition input slot is out of range.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed RMSNorm row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed RMSNorm row-partition input slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense RMSNorm stage unexpectedly carries a row-partition runtime binding.");
    }

    const DataType input_dtype = input_node.input_tensor_dtype.value();
    const DataType scale_dtype = scale_node.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    const DataType compute_dtype = toSupportedComputeDType(node.op, node.compute_dtype.value());

    auto compiled = make_shared<CompiledRmsNorm>();
    compiled->normalized_feature_count = node.rms_norm_normalized_feature_count;
    compiled->packed_row_capacity = node.rms_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = node.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = node.ragged_runtime_batch_size;
    compiled->epsilon = node.rms_norm_epsilon;
    compiled->input_dtype = input_dtype;
    compiled->scale_dtype = scale_dtype;
    compiled->output_dtype = output_dtype;
    compiled->compute_dtype = compute_dtype;
    compiled->fused_activation = node.rms_norm_fused_activation;
    compiled->debug_name =
        node.rms_norm_fused_activation == CudnnRmsNormFusedActivation::SWISH ? "thor_expr_rms_norm_swish" : "thor_expr_rms_norm";

    CudnnRmsNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = input_dtype;
    descriptor.parameterDataType = scale_dtype;
    descriptor.outputDataType = output_dtype;
    descriptor.computeDataType = compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = false;
    descriptor.fusedActivation = compiled->fused_activation;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateForward();
    return compiled;
}


shared_ptr<CompiledLayerNorm> EquationCompiler::compileLayerNorm(const PhysicalExpression& expr) {
    if (expr.numInputs() != 3 && expr.numInputs() != 4) {
        throw std::runtime_error(
            "LayerNorm stage must have feature input, scale, and bias, plus optional structural row-partition offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm stage output_node is out of range.");
    }
    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isLayerNormOp(node.op) || node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm stage output is missing input, scale, or bias.");
    }
    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& scale_node = expr.nodes[node.rhs];
    const ExprNode& bias_node = expr.nodes[node.aux];
    if (input_node.op != ExprOp::INPUT || scale_node.op != ExprOp::INPUT || bias_node.op != ExprOp::INPUT ||
        !input_node.input_tensor_dtype.has_value() || !scale_node.input_tensor_dtype.has_value() ||
        !bias_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("LayerNorm stage numeric operands must be resolved local INPUT nodes.");
    }
    if (!node.output_dtype.has_value() || !node.compute_dtype.has_value() ||
        node.layer_norm_normalized_feature_count == 0 || !(node.layer_norm_epsilon > 0.0)) {
        throw std::runtime_error("LayerNorm stage is missing valid dtype/normalized-feature/epsilon metadata.");
    }
    if (node.layer_norm_packed_row_capacity != 0) {
        if (node.ragged_runtime_offsets_input_slot == UINT32_MAX || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values != node.layer_norm_packed_row_capacity ||
            node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed LayerNorm stage is missing its explicit row-partition runtime binding.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed LayerNorm row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed LayerNorm row-partition slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense LayerNorm stage unexpectedly carries a row-partition runtime binding.");
    }

    auto compiled = make_shared<CompiledLayerNorm>();
    compiled->normalized_feature_count = node.layer_norm_normalized_feature_count;
    compiled->packed_row_capacity = node.layer_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = node.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = node.ragged_runtime_batch_size;
    compiled->epsilon = node.layer_norm_epsilon;
    compiled->input_dtype = input_node.input_tensor_dtype.value();
    compiled->scale_dtype = scale_node.input_tensor_dtype.value();
    compiled->bias_dtype = bias_node.input_tensor_dtype.value();
    compiled->output_dtype = node.output_dtype.value();
    compiled->compute_dtype = toSupportedComputeDType(node.op, node.compute_dtype.value());

    CudnnLayerNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = compiled->input_dtype;
    descriptor.outputDataType = compiled->output_dtype;
    if (compiled->scale_dtype != compiled->bias_dtype) {
        throw std::runtime_error("LayerNorm scale and bias must use the same parameter dtype.");
    }
    descriptor.parameterDataType = compiled->scale_dtype;
    descriptor.computeDataType = compiled->compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = false;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateForward();
    return compiled;
}


static uint32_t findLocalEmbeddingLookupNode(const PhysicalExpression& expr) {
    uint32_t found = UINT32_MAX;
    for (uint32_t i = 0; i < expr.nodes.size(); ++i) {
        if (isEmbeddingLookupOp(expr.nodes[i].op)) {
            if (found != UINT32_MAX) {
                throw std::runtime_error("EmbeddingLookup stage may contain only one embedding root.");
            }
            found = i;
        }
    }
    if (found == UINT32_MAX) {
        throw std::runtime_error("EmbeddingLookup stage is missing its embedding root.");
    }
    return found;
}

static std::string embeddingScalarLiteral(double value) {
    std::ostringstream out;
    out.setf(std::ios::scientific);
    out.precision(17);
    out << "ValueT(" << value << "f)";
    return out.str();
}

static std::string compileEmbeddingEpilogueExpression(const PhysicalExpression& expr,
                                                      uint32_t local_idx,
                                                      uint32_t local_embedding_idx,
                                                      std::unordered_set<uint32_t>& visiting) {
    if (local_idx >= expr.nodes.size()) {
        throw std::runtime_error("Embedding epilogue node index out of range.");
    }
    if (!visiting.insert(local_idx).second) {
        throw std::runtime_error("Embedding epilogue expression contains a cycle.");
    }

    const ExprNode& node = expr.nodes[local_idx];
    std::string result;
    if (local_idx == local_embedding_idx) {
        result = "v";
    } else if (node.op == ExprOp::INPUT) {
        if (node.input_slot < 2) {
            throw std::runtime_error("Embedding epilogue may not reference raw indices or weights inputs.");
        }
        result = "arg" + std::to_string(node.input_slot - 2) + "[linear]";
    } else if (node.op == ExprOp::SCALAR_FP) {
        result = embeddingScalarLiteral(node.scalar_fp);
    } else if (node.op == ExprOp::NEG) {
        result = "(-" + compileEmbeddingEpilogueExpression(expr, node.lhs, local_embedding_idx, visiting) + ")";
    } else if (node.op == ExprOp::ADD || node.op == ExprOp::SUB || node.op == ExprOp::MUL || node.op == ExprOp::DIV) {
        const std::string lhs = compileEmbeddingEpilogueExpression(expr, node.lhs, local_embedding_idx, visiting);
        const std::string rhs = compileEmbeddingEpilogueExpression(expr, node.rhs, local_embedding_idx, visiting);
        const char* op = nullptr;
        switch (node.op) {
            case ExprOp::ADD: op = " + "; break;
            case ExprOp::SUB: op = " - "; break;
            case ExprOp::MUL: op = " * "; break;
            case ExprOp::DIV: op = " / "; break;
            default: break;
        }
        result = "(" + lhs + op + rhs + ")";
    } else {
        throw std::runtime_error("Embedding epilogue supports only add/sub/mul/div/neg with same-shape tensor inputs and scalar constants.");
    }

    visiting.erase(local_idx);
    return result;
}

// Compile the three differentiable routes as *one* cuDNN backward descriptor.
// Its physical execution and link to a real training forward are installed in
// the next stamped-executor patch. Do not lower these routes to a fused kernel.
shared_ptr<CompiledLayerNormBackward> EquationCompiler::compileLayerNormBackward(const PhysicalExpression& expr) {
    if (expr.numInputs() != 3 && expr.numInputs() != 4) {
        throw std::runtime_error("LayerNorm backward stage expects x, scale and dY, plus optional extent carrier.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm backward stage output node is out of range.");
    }
    const auto is_backward = [](ExprOp op) {
        return op == ExprOp::LAYERNORM_BACKWARD_X || op == ExprOp::LAYERNORM_BACKWARD_SCALE ||
               op == ExprOp::LAYERNORM_BACKWARD_BIAS;
    };
    const ExprNode& root = expr.nodes.at(expr.output_node);
    if (!is_backward(root.op) || root.lhs >= expr.nodes.size() || root.rhs >= expr.nodes.size() ||
        root.aux >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm backward output requires local x/scale/dY inputs.");
    }
    const ExprNode& x = expr.nodes.at(root.lhs);
    const ExprNode& scale = expr.nodes.at(root.rhs);
    const ExprNode& dy = expr.nodes.at(root.aux);
    if (x.op != ExprOp::INPUT || scale.op != ExprOp::INPUT || dy.op != ExprOp::INPUT ||
        !x.input_tensor_dtype || !scale.input_tensor_dtype || !dy.input_tensor_dtype) {
        throw std::runtime_error("LayerNorm backward inputs must be local INPUT nodes with resolved storage dtypes.");
    }
    if (root.layer_norm_normalized_feature_count == 0 || !(root.layer_norm_epsilon > 0.0) ||
        !root.compute_dtype.has_value()) {
        throw std::runtime_error("LayerNorm backward requires valid hidden size, epsilon and compute dtype.");
    }
    if (root.layer_norm_packed_row_capacity != 0) {
        if (root.ragged_runtime_offsets_input_slot == UINT32_MAX || root.ragged_runtime_batch_size == 0 ||
            root.ragged_runtime_max_active_values != root.layer_norm_packed_row_capacity ||
            root.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed LayerNorm backward requires its original connector-owned extent.");
        }
        bool found_extent = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == root.ragged_runtime_offsets_input_slot &&
                candidate.input_tensor_dtype.has_value()) {
                found_extent = true;
            }
        }
        if (!found_extent) {
            throw std::runtime_error("Packed LayerNorm backward extent slot must reference a resolved INPUT.");
        }
    } else if (root.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense LayerNorm backward cannot require row extent.");
    }

    auto compiled = make_shared<CompiledLayerNormBackward>();
    compiled->normalized_feature_count = root.layer_norm_normalized_feature_count;
    compiled->packed_row_capacity = root.layer_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = root.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = root.ragged_runtime_batch_size;
    compiled->epsilon = root.layer_norm_epsilon;
    compiled->input_dtype = x.input_tensor_dtype.value();
    compiled->scale_dtype = scale.input_tensor_dtype.value();
    compiled->dy_dtype = dy.input_tensor_dtype.value();
    compiled->dx_dtype = compiled->input_dtype;
    compiled->dscale_dtype = compiled->scale_dtype;
    compiled->dbias_dtype = compiled->scale_dtype;
    compiled->compute_dtype = toSupportedComputeDType(root.op, root.compute_dtype.value());
    // The current cuDNN wrapper's backward graph types dY using the input
    // dtype. Reject mixed output/input dtypes until that physical graph is
    // explicitly taught to accept and validate a differently typed dY.
    if (compiled->dy_dtype != compiled->input_dtype) {
        throw std::runtime_error("LayerNorm backward currently requires dY and x to have the same storage dtype.");
    }

    for (const ExprNode& route : expr.nodes) {
        if (!is_backward(route.op)) continue;
        if (route.lhs != root.lhs || route.rhs != root.rhs || route.aux != root.aux ||
            route.layer_norm_normalized_feature_count != root.layer_norm_normalized_feature_count ||
            route.layer_norm_epsilon != root.layer_norm_epsilon ||
            route.layer_norm_packed_row_capacity != root.layer_norm_packed_row_capacity ||
            route.ragged_runtime_offsets_input_slot != root.ragged_runtime_offsets_input_slot ||
            route.ragged_runtime_batch_size != root.ragged_runtime_batch_size ||
            route.ragged_runtime_max_active_values != root.ragged_runtime_max_active_values ||
            route.compute_dtype != root.compute_dtype) {
            throw std::runtime_error("Merged LayerNorm backward routes must describe one operation.");
        }
        if (!route.output_dtype || route.output_dtype.value() != compiled->outputDTypeFor(route.op)) {
            throw std::runtime_error("LayerNorm backward route must use cuDNN storage dtype; cast after the stage.");
        }
        compiled->produces_dx |= route.op == ExprOp::LAYERNORM_BACKWARD_X;
        compiled->produces_dscale |= route.op == ExprOp::LAYERNORM_BACKWARD_SCALE;
        compiled->produces_dbias |= route.op == ExprOp::LAYERNORM_BACKWARD_BIAS;
    }
    if (!compiled->produces_dx && !compiled->produces_dscale && !compiled->produces_dbias) {
        throw std::runtime_error("LayerNorm backward stage contains no gradient routes.");
    }
    CudnnLayerNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = compiled->input_dtype;
    descriptor.outputDataType = compiled->dy_dtype;
    descriptor.parameterDataType = compiled->scale_dtype;
    descriptor.computeDataType = compiled->compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = true;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateBackward();
    return compiled;
}

shared_ptr<CompiledRmsNormBackward> EquationCompiler::compileRmsNormBackward(const PhysicalExpression& expr) {
    if (expr.numInputs() != 3 && expr.numInputs() != 4) {
        throw std::runtime_error(
            "RMSNorm backward stage must have x, scale, and dY inputs, plus optional structural row-partition offsets.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm backward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isRmsNormBackwardOp(node.op)) {
        throw std::runtime_error("RMSNorm backward stage output node is not an RMSNorm backward route.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm backward node is missing x, scale, or dY.");
    }
    const ExprNode& x_node = expr.nodes[node.lhs];
    const ExprNode& scale_node = expr.nodes[node.rhs];
    const ExprNode& dy_node = expr.nodes[node.aux];
    if (x_node.op != ExprOp::INPUT || scale_node.op != ExprOp::INPUT || dy_node.op != ExprOp::INPUT) {
        throw std::runtime_error("RMSNorm backward stage operands must be local INPUT nodes.");
    }
    if (!x_node.input_tensor_dtype.has_value() || !scale_node.input_tensor_dtype.has_value() ||
        !dy_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("RMSNorm backward inputs are missing resolved input dtypes.");
    }
    if (node.rms_norm_packed_row_capacity != 0) {
        if (node.ragged_runtime_offsets_input_slot == UINT32_MAX || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values != node.rms_norm_packed_row_capacity ||
            node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed RMSNorm backward stage is missing its explicit row-partition runtime binding.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed RMSNorm backward row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed RMSNorm backward row-partition slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense RMSNorm backward stage unexpectedly carries a row-partition runtime binding.");
    }
    if (node.rms_norm_fused_activation != CudnnRmsNormFusedActivation::NONE) {
        throw std::runtime_error("RMSNorm fused activation backward is not supported.");
    }
    if (node.rms_norm_normalized_feature_count == 0 || !(node.rms_norm_epsilon > 0.0)) {
        throw std::runtime_error("RMSNorm backward node has invalid hidden size or epsilon.");
    }
    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("RMSNorm backward node is missing compute dtype.");
    }

    auto compiled = make_shared<CompiledRmsNormBackward>();
    compiled->normalized_feature_count = node.rms_norm_normalized_feature_count;
    compiled->packed_row_capacity = node.rms_norm_packed_row_capacity;
    compiled->ragged_offsets_input_slot = node.ragged_runtime_offsets_input_slot;
    compiled->ragged_batch_size = node.ragged_runtime_batch_size;
    compiled->epsilon = node.rms_norm_epsilon;
    compiled->input_dtype = x_node.input_tensor_dtype.value();
    compiled->scale_dtype = scale_node.input_tensor_dtype.value();
    compiled->dy_dtype = dy_node.input_tensor_dtype.value();
    compiled->dx_dtype = compiled->input_dtype;
    compiled->dscale_dtype = compiled->scale_dtype;
    compiled->compute_dtype = toSupportedComputeDType(node.op, node.compute_dtype.value());
    compiled->debug_name = "thor_expr_rms_norm_backward";

    bool saw_dx_route = false;
    bool saw_dscale_route = false;
    for (const ExprNode& route : expr.nodes) {
        if (!isRmsNormBackwardOp(route.op)) {
            continue;
        }
        if (route.lhs != node.lhs || route.rhs != node.rhs || route.aux != node.aux ||
            route.rms_norm_normalized_feature_count != node.rms_norm_normalized_feature_count ||
            route.rms_norm_epsilon != node.rms_norm_epsilon ||
            route.rms_norm_packed_row_capacity != node.rms_norm_packed_row_capacity ||
            route.ragged_runtime_offsets_input_slot != node.ragged_runtime_offsets_input_slot ||
            route.ragged_runtime_batch_size != node.ragged_runtime_batch_size ||
            route.ragged_runtime_max_active_values != node.ragged_runtime_max_active_values ||
            route.rms_norm_fused_activation != CudnnRmsNormFusedActivation::NONE || route.compute_dtype != node.compute_dtype) {
            throw std::runtime_error("Merged RMSNorm-backward routes do not describe the same cuDNN backward operation.");
        }
        const DataType expected_output_dtype =
            route.op == ExprOp::RMSNORM_BACKWARD_X ? compiled->dx_dtype : compiled->dscale_dtype;
        if (!route.output_dtype.has_value() || route.output_dtype.value() != expected_output_dtype) {
            throw std::runtime_error(
                "RMSNorm-backward route output dtype must match the storage dtype required by cuDNN; cast the gradient after the stage.");
        }
        saw_dx_route = saw_dx_route || route.op == ExprOp::RMSNORM_BACKWARD_X;
        saw_dscale_route = saw_dscale_route || route.op == ExprOp::RMSNORM_BACKWARD_SCALE;
    }
    if (!saw_dx_route && !saw_dscale_route) {
        throw std::runtime_error("RMSNorm-backward stage contains no backward output route.");
    }
    compiled->produces_dx = saw_dx_route;
    compiled->produces_dscale = saw_dscale_route;

    // Validate the dtype/configuration contract independent of the eventual outer dimension.
    CudnnRmsNormDescriptor descriptor;
    descriptor.outerSize = 1;
    descriptor.normalizedFeatureCount = compiled->normalized_feature_count;
    descriptor.inputDataType = compiled->input_dtype;
    descriptor.parameterDataType = compiled->scale_dtype;
    descriptor.outputDataType = compiled->dy_dtype;
    descriptor.computeDataType = compiled->compute_dtype;
    descriptor.epsilon = static_cast<float>(compiled->epsilon);
    descriptor.training = true;
    descriptor.fusedActivation = CudnnRmsNormFusedActivation::NONE;
    descriptor.debugName = compiled->debug_name;
    descriptor.validateBackward();
    return compiled;
}

shared_ptr<CompiledEmbeddingLookup> EquationCompiler::compileEmbeddingLookup(const PhysicalExpression& expr) {
    if (expr.numInputs() < 2) {
        throw std::runtime_error("EmbeddingLookup stage must have at least two inputs: indices and weights.");
    }
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("EmbeddingLookup stage output_node is out of range.");
    }

    const uint32_t embedding_node_idx = findLocalEmbeddingLookupNode(expr);
    const ExprNode& lookup_node = expr.nodes[embedding_node_idx];
    if (lookup_node.lhs == UINT32_MAX || lookup_node.rhs == UINT32_MAX || lookup_node.lhs >= expr.nodes.size() ||
        lookup_node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("EmbeddingLookup node is missing indices or weights.");
    }

    const ExprNode& indices_node = expr.nodes[lookup_node.lhs];
    const ExprNode& weights_node = expr.nodes[lookup_node.rhs];
    if (indices_node.op != ExprOp::INPUT || weights_node.op != ExprOp::INPUT || indices_node.input_slot != 0 ||
        weights_node.input_slot != 1) {
        throw std::runtime_error("EmbeddingLookup stage inputs must begin with local INPUT nodes for indices and weights.");
    }
    if (!indices_node.input_tensor_dtype.has_value() || !weights_node.input_tensor_dtype.has_value() ||
        !lookup_node.output_dtype.has_value()) {
        throw std::runtime_error("EmbeddingLookup stage input/output nodes are missing resolved dtype metadata.");
    }
    const ExprNode& output_node = expr.nodes[expr.output_node];
    if (!output_node.output_dtype.has_value()) {
        throw std::runtime_error("EmbeddingLookup stage output node is missing dtype metadata.");
    }

    auto compiled = make_shared<CompiledEmbeddingLookup>();
    compiled->has_padding_index = lookup_node.embedding_has_padding_index;
    compiled->padding_index = lookup_node.embedding_padding_index;
    compiled->index_dtype = indices_node.input_tensor_dtype.value();
    compiled->weights_dtype = weights_node.input_tensor_dtype.value();
    compiled->output_dtype = output_node.output_dtype.value();
    compiled->debug_name = expr.output_node == embedding_node_idx ? "thor_expr_embedding_lookup" : "thor_expr_embedding_lookup_fused";

    if (compiled->index_dtype != DataType::UINT8 && compiled->index_dtype != DataType::UINT16 &&
        compiled->index_dtype != DataType::UINT32 && compiled->index_dtype != DataType::UINT64) {
        throw std::runtime_error("EmbeddingLookup indices dtype must be uint8, uint16, uint32, or uint64.");
    }
    if (compiled->weights_dtype != DataType::FP16 && compiled->weights_dtype != DataType::BF16 &&
        compiled->weights_dtype != DataType::FP32) {
        throw std::runtime_error("EmbeddingLookup weights dtype must be fp16, bf16, or fp32.");
    }
    if (lookup_node.output_dtype.value() != compiled->weights_dtype || compiled->output_dtype != compiled->weights_dtype) {
        throw std::runtime_error("EmbeddingLookup root fusion currently requires lookup, epilogue, and output dtypes to match weights dtype.");
    }

    if (expr.output_node != embedding_node_idx) {
        EmbeddingForwardEpilogue epilogue;
        std::unordered_set<uint32_t> visiting;
        epilogue.expression = compileEmbeddingEpilogueExpression(expr, expr.output_node, embedding_node_idx, visiting);
        for (const NamedInput& input : expr.inputs) {
            if (input.slot < 2) {
                continue;
            }
            bool found = false;
            for (const ExprNode& node : expr.nodes) {
                if (node.op == ExprOp::INPUT && node.input_slot == input.slot) {
                    if (!node.input_tensor_dtype.has_value()) {
                        throw std::runtime_error("Embedding epilogue input is missing dtype metadata.");
                    }
                    if (node.input_tensor_dtype.value() != compiled->output_dtype) {
                        throw std::runtime_error("Embedding epilogue tensor inputs must match output dtype.");
                    }
                    epilogue.extra_input_dtypes.push_back(node.input_tensor_dtype.value());
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::runtime_error("Embedding epilogue input slot missing local INPUT node.");
            }
        }
        compiled->epilogue = std::move(epilogue);
    }

    return compiled;
}

shared_ptr<CompiledMatmul> EquationCompiler::compileMatmul(const PhysicalExpression& expr,
                                                           const std::vector<CompiledStageOutput>& outputs) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Matmul stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isMatmulOp(node.op)) {
        throw std::runtime_error("Matmul stage output node is not a supported matmul/gemm op.");
    }

    const uint32_t min_expected_inputs = node.op == ExprOp::MATMUL ? 2u : 3u;
    if (expr.numInputs() < min_expected_inputs) {
        throw std::runtime_error("Matmul stage must have at least " + std::to_string(min_expected_inputs) + " inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    auto resolve_dynamic_scale_input_slot = [&](uint32_t local_idx, const char* label, double& scale_fp) -> uint32_t {
        if (local_idx == UINT32_MAX) {
            return UINT32_MAX;
        }
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " scale node index is out of range.");
        }
        const ExprNode& scale_node = expr.nodes[local_idx];
        if (scale_node.op == ExprOp::SCALAR_FP) {
            scale_fp *= scale_node.scalar_fp;
            return UINT32_MAX;
        }
        if (scale_node.op != ExprOp::INPUT && scale_node.op != ExprOp::RUNTIME_SCALAR && scale_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            throw std::runtime_error(std::string("Matmul stage ") + label +
                                     " dynamic scale must be a local INPUT, RUNTIME_SCALAR, TENSOR_RUNTIME_SCALAR, or SCALAR_FP node.");
        }
        if (scale_node.input_slot >= expr.inputs.size()) {
            throw std::runtime_error(std::string("Matmul stage ") + label + " dynamic scale input slot is out of range.");
        }
        return scale_node.input_slot;
    };

    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (node.op == ExprOp::GEMM && node.aux == UINT32_MAX)) {
        throw std::runtime_error("Matmul/gemm node is missing required input(s).");
    }

    const ExprNode& lhs_input = validate_local_input(node.lhs, "lhs");
    const ExprNode& rhs_input = validate_local_input(node.rhs, "rhs");
    const ExprNode* aux_input = nullptr;
    if (node.op == ExprOp::GEMM) {
        aux_input = &validate_local_input(node.aux, "aux");
    }

    uint32_t epilogue_aux_input_slot = UINT32_MAX;
    std::optional<DataType> epilogue_aux_dtype = std::nullopt;
    if (node.matmul_backward_epilogue != MatmulBackwardEpilogue::Default) {
        if (node.matmul_epilogue_aux == UINT32_MAX) {
            throw std::runtime_error("Matmul backward epilogue requires an aux input node.");
        }
        const ExprNode& epilogue_aux_input = validate_local_input(node.matmul_epilogue_aux, "backward epilogue aux");
        epilogue_aux_input_slot = epilogue_aux_input.input_slot;
        epilogue_aux_dtype = epilogue_aux_input.input_tensor_dtype.value();
    }

    std::optional<DataType> bgrad_output_dtype = std::nullopt;
    for (const CompiledStageOutput& output : outputs) {
        if (output.local_node_idx == UINT32_MAX || output.local_node_idx == expr.output_node) {
            continue;
        }
        if (output.local_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul stage output local node index is out of range.");
        }
        const ExprNode& output_node = expr.nodes.at(output.local_node_idx);
        if (output_node.op != ExprOp::REDUCE_SUM || output_node.lhs != expr.output_node || output_node.reduction_axes.size() != 1 ||
            output_node.reduction_axes[0] != 0 || output_node.squeeze_axes.size() != 1 || output_node.squeeze_axes[0] != 0) {
            throw std::runtime_error("Matmul stage secondary output must be a reduce_sum(axis=0) bias-gradient output.");
        }
        if (!output_node.output_dtype.has_value()) {
            throw std::runtime_error("Matmul stage bias-gradient output missing resolved output_dtype.");
        }
        if (bgrad_output_dtype.has_value() && bgrad_output_dtype.value() != output_node.output_dtype.value()) {
            throw std::runtime_error("Matmul stage has incompatible bias-gradient output dtypes.");
        }
        bgrad_output_dtype = output_node.output_dtype.value();
    }

    if (bgrad_output_dtype.has_value() && node.matmul_backward_epilogue == MatmulBackwardEpilogue::Default) {
        throw std::runtime_error("Matmul stage bias-gradient output requires a backward epilogue matmul plan.");
    }

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Matmul/gemm node missing resolved output_dtype.");
    }

    std::vector<DataType> input_dtypes;
    input_dtypes.push_back(lhs_input.input_tensor_dtype.value());
    input_dtypes.push_back(rhs_input.input_tensor_dtype.value());
    if (aux_input != nullptr) {
        input_dtypes.push_back(aux_input->input_tensor_dtype.value());
    }

    const DataType logical_input_dtype = promoteTensorValueDTypes(input_dtypes);
    const DataType supported_input_dtype = toSupportedInputDType(node.op, logical_input_dtype);
    const DataType supported_lhs_dtype = toSupportedInputDType(node.op, lhs_input.input_tensor_dtype.value());
    const DataType supported_rhs_dtype = toSupportedInputDType(node.op, rhs_input.input_tensor_dtype.value());
    const DataType raw_supported_aux_dtype =
        aux_input != nullptr ? toSupportedInputDType(node.op, aux_input->input_tensor_dtype.value()) : node.output_dtype.value();

    auto is_fp8_dtype = [](DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; };
    auto supports_fp8_matmul_plan = [&](DataType lhs_dtype, DataType rhs_dtype, DataType aux_dtype, DataType output_dtype) {
        if (!is_fp8_dtype(lhs_dtype) || !is_fp8_dtype(rhs_dtype)) {
            return false;
        }
        if (lhs_dtype == DataType::FP8_E5M2 && rhs_dtype == DataType::FP8_E5M2) {
            return false;
        }
        if (aux_dtype == DataType::FP32) {
            return output_dtype == DataType::FP32;
        }
        if (aux_dtype == DataType::BF16 || aux_dtype == DataType::FP16) {
            if (output_dtype == aux_dtype || output_dtype == DataType::FP8_E4M3) {
                return true;
            }
            if (output_dtype == DataType::FP8_E5M2) {
                return lhs_dtype != DataType::FP8_E4M3 || rhs_dtype != DataType::FP8_E4M3;
            }
        }
        return false;
    };
    auto supports_regular_matmul_plan = [](DataType lhs_dtype, DataType rhs_dtype, DataType output_dtype) {
        if (lhs_dtype != rhs_dtype) {
            return false;
        }
        if (lhs_dtype == DataType::FP32) {
            return output_dtype == DataType::FP32;
        }
        if (lhs_dtype == DataType::FP16 || lhs_dtype == DataType::BF16) {
            return output_dtype == lhs_dtype || output_dtype == DataType::FP32;
        }
        return false;
    };

    auto describe_stage_input = [&](const ExprNode& input_node, const char* role) {
        std::ostringstream out;
        out << role << "={";
        if (input_node.input_slot < expr.inputs.size()) {
            out << "name='" << expr.inputs[input_node.input_slot].name << "',slot=" << input_node.input_slot;
        } else {
            out << "name='<invalid>',slot=" << input_node.input_slot;
        }
        out << ",storage=" << TensorDescriptor::getElementTypeName(input_node.input_tensor_dtype.value());
        if (input_node.output_dtype.has_value()) {
            out << ",logical=" << TensorDescriptor::getElementTypeName(input_node.output_dtype.value());
        }
        if (input_node.compute_dtype.has_value()) {
            out << ",compute=" << TensorDescriptor::getElementTypeName(input_node.compute_dtype.value());
        }
        out << "}";
        return out.str();
    };

    auto output_names = [&]() {
        std::ostringstream out;
        out << "[";
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (i != 0) {
                out << ",";
            }
            out << "'" << outputs[i].name << "'";
        }
        out << "]";
        return out.str();
    };

    DataType compiled_lhs_dtype = supported_lhs_dtype;
    DataType compiled_rhs_dtype = supported_rhs_dtype;
    DataType compiled_aux_dtype = node.output_dtype.value();

    if (supports_fp8_matmul_plan(supported_lhs_dtype, supported_rhs_dtype, raw_supported_aux_dtype, node.output_dtype.value())) {
        compiled_aux_dtype = raw_supported_aux_dtype;
    } else if (!supports_regular_matmul_plan(supported_lhs_dtype, supported_rhs_dtype, node.output_dtype.value())) {
        throw std::runtime_error(
            "Matmul requested an unsupported operand/output dtype combination and Thor will not implicitly convert matrix "
            "operands. Add an explicit expression conversion or choose a directly supported plan. op=" + opName(node.op) +
            ", stage_outputs=" + output_names() + ", " + describe_stage_input(lhs_input, "lhs") + ", " +
            describe_stage_input(rhs_input, "rhs") + ", output=" +
            TensorDescriptor::getElementTypeName(node.output_dtype.value()) + ", compute=" +
            (node.compute_dtype.has_value() ? TensorDescriptor::getElementTypeName(node.compute_dtype.value()) : std::string("<unset>")) +
            ", transpose_lhs=" + std::string(node.transpose_lhs ? "true" : "false") + ", transpose_rhs=" +
            std::string(node.transpose_rhs ? "true" : "false") + ".");
    }

    double alpha_scale = node.alpha_fp;
    double beta_scale = node.beta_fp;
    const uint32_t alpha_input_slot = resolve_dynamic_scale_input_slot(node.alpha_node, "alpha", alpha_scale);
    const uint32_t beta_input_slot = resolve_dynamic_scale_input_slot(node.beta_node, "beta", beta_scale);

    if (node.matmul_packed_row_binding != MatmulPackedRowBinding::None) {
        if (node.matmul_packed_row_capacity == 0 || node.ragged_runtime_offsets_input_slot == UINT32_MAX ||
            node.ragged_runtime_batch_size == 0 || node.ragged_runtime_max_active_values != node.matmul_packed_row_capacity) {
            throw std::runtime_error("Packed MATMUL stage is missing its explicit row-partition runtime binding.");
        }
        if (node.ragged_runtime_offsets_input_slot >= expr.inputs.size()) {
            throw std::runtime_error("Packed MATMUL row-partition input slot is out of range.");
        }
        bool found_partition_carrier_input = false;
        for (const ExprNode& candidate : expr.nodes) {
            if (candidate.op == ExprOp::INPUT && candidate.input_slot == node.ragged_runtime_offsets_input_slot) {
                if (!candidate.input_tensor_dtype.has_value()) {
                    throw std::runtime_error("Packed MATMUL row-partition host carrier is missing its resolved dtype.");
                }
                found_partition_carrier_input = true;
                break;
            }
        }
        if (!found_partition_carrier_input) {
            throw std::runtime_error("Packed MATMUL row-partition input slot does not reference a local INPUT node.");
        }
    } else if (node.ragged_runtime_offsets_input_slot != UINT32_MAX) {
        throw std::runtime_error("Dense MATMUL stage unexpectedly carries a row-partition runtime binding.");
    }

    return make_shared<CompiledMatmul>(node.op,
                                       node.transpose_lhs,
                                       node.transpose_rhs,
                                       node.transpose_aux,
                                       alpha_scale,
                                       beta_scale,
                                       alpha_input_slot,
                                       beta_input_slot,
                                       supported_input_dtype,
                                       compiled_lhs_dtype,
                                       compiled_rhs_dtype,
                                       compiled_aux_dtype,
                                       node.output_dtype.value(),
                                       node.compute_dtype,
                                       node.matmul_epilogue,
                                       node.matmul_backward_epilogue,
                                       epilogue_aux_input_slot,
                                       node.matmul_packed_row_binding,
                                       node.matmul_packed_row_capacity,
                                       node.ragged_runtime_offsets_input_slot,
                                       node.ragged_runtime_batch_size,
                                       epilogue_aux_dtype,
                                       bgrad_output_dtype,
                                       node.matmul_forward_epilogue_aux,
                                       node.matmul_column_groups);
}

static bool isCudnnAttentionTensorDType(DataType dtype) {
    return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2;
}

static bool isFp8AttentionTensorDType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }

static bool isFp16OrBf16AttentionTensorDType(DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::BF16; }

shared_ptr<CompiledAttention> EquationCompiler::compileAttention(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Attention stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isAttentionOp(node.op)) {
        throw std::runtime_error("Attention stage output node is not ATTENTION.");
    }
    const uint32_t expected_attention_inputs =
        3u + (node.attention_use_bias ? 1u : 0u) + (node.attention_use_padding_mask ? 2u : 0u) +
        (node.attention_use_ragged_offsets ? 2u : 0u) + (node.attention_use_paged_kv_cache ? 2u : 0u) +
        (node.attention_dropout_probability > 0.0f ? 2u : 0u) + (node.attention_use_fp8_forward_scaling ? 8u : 0u);
    if (expr.numInputs() != expected_attention_inputs) {
        throw std::runtime_error(
            "Attention stage input count mismatch for q/k/v plus optional bias, optional q/kv sequence lengths, optional ragged offsets, "
            "optional paged-KV page tables, optional dropout seed/offset, and optional FP8 scale/descale/amax tensors.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX) {
        throw std::runtime_error("Attention node is missing q/k/v inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    auto validate_local_dropout_scalar = [&](uint32_t local_idx, const char* label) -> DataType {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT && input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            throw std::runtime_error(std::string("Attention stage ") + label +
                                     " input must be a local INPUT or TENSOR_RUNTIME_SCALAR node.");
        }
        std::optional<DataType> dtype = input_node.op == ExprOp::INPUT ? input_node.input_tensor_dtype : input_node.output_dtype;
        if (!dtype.has_value()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input missing resolved dtype.");
        }
        return dtype.value();
    };

    const ExprNode& q_input = validate_local_input(node.lhs, "q");
    const ExprNode& k_input = validate_local_input(node.rhs, "k");
    const ExprNode& v_input = validate_local_input(node.aux, "v");
    const bool has_fp8_tensor =
        q_input.input_tensor_dtype.value() == DataType::FP8_E4M3 || q_input.input_tensor_dtype.value() == DataType::FP8_E5M2 ||
        k_input.input_tensor_dtype.value() == DataType::FP8_E4M3 || k_input.input_tensor_dtype.value() == DataType::FP8_E5M2 ||
        v_input.input_tensor_dtype.value() == DataType::FP8_E4M3 || v_input.input_tensor_dtype.value() == DataType::FP8_E5M2 ||
        (node.output_dtype.has_value() &&
         (node.output_dtype.value() == DataType::FP8_E4M3 || node.output_dtype.value() == DataType::FP8_E5M2));
    if (has_fp8_tensor && !node.attention_use_fp8_forward_scaling) {
        throw std::runtime_error(
            "FP8 attention tensors require explicit FP8 forward scale/descale/amax inputs; use scaledDotProductAttentionFp8Forward().");
    }
    if (node.attention_use_bias) {
        if (node.alpha_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using bias but is missing the bias input.");
        }
        (void)validate_local_input(node.alpha_node, "bias");
    }
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using padding mask but is missing q/kv sequence length inputs.");
        }
        const ExprNode& q_len = validate_local_input(node.attention_seq_len_q_node, "q_seq_len");
        const ExprNode& kv_len = validate_local_input(node.attention_seq_len_kv_node, "kv_seq_len");
        if (q_len.input_tensor_dtype.value() != DataType::INT32 || kv_len.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention padding-mask sequence length inputs must be INT32 tensors.");
        }
    }
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using ragged offsets but is missing q/kv ragged offset inputs.");
        }
        const ExprNode& q_offsets = validate_local_input(node.attention_ragged_offset_q_node, "q_ragged_offsets");
        const ExprNode& kv_offsets = validate_local_input(node.attention_ragged_offset_kv_node, "kv_ragged_offsets");
        if (!isCanonicalRowPartitionOffsetDataType(q_offsets.input_tensor_dtype.value()) ||
            !isCanonicalRowPartitionOffsetDataType(kv_offsets.input_tensor_dtype.value())) {
            throw std::runtime_error("Attention ragged row-partition inputs must be UINT32 or UINT64 tensors.");
        }
    }
    if (node.attention_use_paged_kv_cache) {
        if (node.attention_page_table_k_node == UINT32_MAX || node.attention_page_table_v_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using paged KV cache but is missing page-table inputs.");
        }
        const ExprNode& page_k = validate_local_input(node.attention_page_table_k_node, "page_table_k");
        const ExprNode& page_v = validate_local_input(node.attention_page_table_v_node, "page_table_v");
        if (page_k.input_tensor_dtype.value() != DataType::INT32 || page_v.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention paged KV page-table inputs must be INT32 tensors.");
        }
    }
    if (node.attention_dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using dropout but is missing seed/offset inputs.");
        }
        const DataType seed_dtype = validate_local_dropout_scalar(node.attention_dropout_seed_node, "dropout_seed");
        const DataType offset_dtype = validate_local_dropout_scalar(node.attention_dropout_offset_node, "dropout_offset");
        if (seed_dtype != DataType::INT64 || offset_dtype != DataType::INT64) {
            throw std::runtime_error("Attention dropout seed/offset inputs must be INT64 tensors.");
        }
    }
    if (node.attention_use_fp8_forward_scaling) {
        auto validate_fp8_scalar = [&](uint32_t local_idx, const char* label) {
            if (local_idx == UINT32_MAX) {
                throw std::runtime_error(std::string("Attention FP8 forward is missing required '") + label + "' scale/descale/amax input.");
            }
            const ExprNode& input_node = validate_local_input(local_idx, label);
            if (input_node.input_tensor_dtype.value() != DataType::FP32) {
                throw std::runtime_error(std::string("Attention FP8 scalar input '") + label + "' must be an FP32 tensor.");
            }
        };
        validate_fp8_scalar(node.attention_descale_q_node, "descale_q");
        validate_fp8_scalar(node.attention_descale_k_node, "descale_k");
        validate_fp8_scalar(node.attention_descale_v_node, "descale_v");
        validate_fp8_scalar(node.attention_descale_s_node, "descale_s");
        validate_fp8_scalar(node.attention_scale_s_node, "scale_s");
        validate_fp8_scalar(node.attention_scale_o_node, "scale_o");
        validate_fp8_scalar(node.attention_amax_s_node, "amax_s");
        validate_fp8_scalar(node.attention_amax_o_node, "amax_o");
    }

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Attention node missing resolved output_dtype.");
    }
    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Attention node missing resolved compute_dtype.");
    }

    const DataType q_dtype = q_input.input_tensor_dtype.value();
    const DataType k_dtype = k_input.input_tensor_dtype.value();
    const DataType v_dtype = v_input.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    if (node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("cuDNN attention expression stages require FP32 compute dtype.");
    }
    if (node.attention_use_fp8_forward_scaling) {
        if (!isFp8AttentionTensorDType(q_dtype) || q_dtype != k_dtype || q_dtype != v_dtype || output_dtype != q_dtype) {
            throw std::runtime_error(
                "FP8 attention forward requires q/k/v/output to use the same FP8 dtype in Thor's experimental cuDNN path.");
        }
    } else {
        if (!isFp16OrBf16AttentionTensorDType(q_dtype) || q_dtype != k_dtype || q_dtype != v_dtype || output_dtype != q_dtype) {
            throw std::runtime_error(
                "non-FP8 attention requires q/k/v/output to use the same FP16 or BF16 dtype; insert explicit cast() nodes before attention "
                "instead of relying on hidden attention-stage conversion.");
        }
    }
    if (node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("cuDNN attention expression stages require FP32 compute dtype.");
    }
    if (!isCudnnAttentionTensorDType(node.output_dtype.value())) {
        throw std::runtime_error(
            "cuDNN attention expression stages require FP16, BF16, FP8_E4M3, or FP8_E5M2 output dtype. "
            "Specify AttentionOptions::output_dtype when q/k/v promotion would otherwise resolve to FP32.");
    }

    auto compiled = make_shared<CompiledAttention>();
    compiled->q_layout = node.attention_q_layout;
    compiled->k_layout = node.attention_k_layout;
    compiled->v_layout = node.attention_v_layout;
    compiled->o_layout = node.attention_o_layout;
    compiled->mask_kind = node.attention_mask_kind;
    compiled->diagonal_left_bound = node.attention_diagonal_left_bound;
    compiled->diagonal_right_bound = node.attention_diagonal_right_bound;
    compiled->attention_scale = node.attention_has_scale ? std::optional<float>(node.attention_scale) : std::nullopt;
    compiled->use_alibi_mask = node.attention_use_alibi_mask;
    compiled->use_bias = node.attention_use_bias;
    compiled->use_padding_mask = node.attention_use_padding_mask;
    compiled->use_ragged_offsets = node.attention_use_ragged_offsets;
    compiled->ragged_query_max_sequence_length = node.attention_ragged_query_max_sequence_length;
    compiled->ragged_kv_max_sequence_length = node.attention_ragged_kv_max_sequence_length;
    compiled->use_paged_kv_cache = node.attention_use_paged_kv_cache;
    compiled->paged_kv_max_sequence_length = node.attention_paged_kv_max_sequence_length;
    compiled->dropout_probability = node.attention_dropout_probability;
    compiled->use_fp8_forward_scaling = node.attention_use_fp8_forward_scaling;
    compiled->compute_dtype = node.compute_dtype.value();
    compiled->output_dtype = node.output_dtype.value();
    return compiled;
}

shared_ptr<CompiledAttentionBackward> EquationCompiler::compileAttentionBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Attention-backward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isAttentionBackwardOp(node.op)) {
        throw std::runtime_error("Attention-backward stage output node is not an attention backward op.");
    }
    const uint32_t expected_attention_backward_inputs =
        4u + (node.attention_use_bias ? 1u : 0u) + (node.attention_use_padding_mask ? 2u : 0u) +
        (node.attention_use_ragged_offsets ? 2u : 0u) + (node.attention_use_paged_kv_cache ? 2u : 0u) +
        (node.attention_dropout_probability > 0.0f ? 2u : 0u);
    if (expr.numInputs() != expected_attention_backward_inputs) {
        throw std::runtime_error(
            "Attention-backward stage input count mismatch for q/k/v/dO plus optional bias, optional q/kv sequence lengths, optional "
            "ragged offsets, optional paged-KV page tables, and optional dropout seed/offset.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX || node.alpha_node == UINT32_MAX) {
        throw std::runtime_error("Attention-backward node is missing q/k/v/dO input(s).");
    }
    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS && !node.attention_use_bias) {
        throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention node.");
    }
    if (node.attention_use_ragged_offsets && node.attention_use_bias && !experimentalCudnnRaggedBiasBackwardProbeEnabled()) {
        throw std::runtime_error(
            "cuDNN primary SDPA backward does not support ragged offsets with additive bias; ragged additive bias is forward-only "
            "until a supported dBias/backward path is implemented. Set THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD=1 "
            "to bypass this guard for cuDNN support-surface probing only.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    auto validate_local_dropout_scalar = [&](uint32_t local_idx, const char* label) -> DataType {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT && input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label +
                                     " input must be a local INPUT or TENSOR_RUNTIME_SCALAR node.");
        }
        std::optional<DataType> dtype = input_node.op == ExprOp::INPUT ? input_node.input_tensor_dtype : input_node.output_dtype;
        if (!dtype.has_value()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input missing resolved dtype.");
        }
        return dtype.value();
    };

    const ExprNode& q = validate_local_input(node.lhs, "q");
    const ExprNode& k = validate_local_input(node.rhs, "k");
    const ExprNode& v = validate_local_input(node.aux, "v");
    const ExprNode& dO = validate_local_input(node.alpha_node, "dO");
    if (node.attention_use_bias) {
        if (node.beta_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using bias but is missing the bias input.");
        }
        (void)validate_local_input(node.beta_node, "bias");
    }
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using padding mask but is missing q/kv sequence length inputs.");
        }
        const ExprNode& q_len = validate_local_input(node.attention_seq_len_q_node, "q_seq_len");
        const ExprNode& kv_len = validate_local_input(node.attention_seq_len_kv_node, "kv_seq_len");
        if (q_len.input_tensor_dtype.value() != DataType::INT32 || kv_len.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention-backward padding-mask sequence length inputs must be INT32 tensors.");
        }
    }
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using ragged offsets but is missing q/kv ragged offset inputs.");
        }
        const ExprNode& q_offsets = validate_local_input(node.attention_ragged_offset_q_node, "q_ragged_offsets");
        const ExprNode& kv_offsets = validate_local_input(node.attention_ragged_offset_kv_node, "kv_ragged_offsets");
        if (!isCanonicalRowPartitionOffsetDataType(q_offsets.input_tensor_dtype.value()) ||
            !isCanonicalRowPartitionOffsetDataType(kv_offsets.input_tensor_dtype.value())) {
            throw std::runtime_error("Attention-backward ragged row-partition inputs must be UINT32 or UINT64 tensors.");
        }
    }
    if (node.attention_use_paged_kv_cache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
        throw std::runtime_error(
            "Attention-backward with paged KV cache is not enabled; the paged KV path is inference-only until training semantics are "
            "defined.");
    }
    if (node.attention_dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using dropout but is missing seed/offset inputs.");
        }
        const DataType seed_dtype = validate_local_dropout_scalar(node.attention_dropout_seed_node, "dropout_seed");
        const DataType offset_dtype = validate_local_dropout_scalar(node.attention_dropout_offset_node, "dropout_offset");
        if (seed_dtype != DataType::INT64 || offset_dtype != DataType::INT64) {
            throw std::runtime_error("Attention-backward dropout seed/offset inputs must be INT64 tensors.");
        }
    }

    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Attention-backward node missing resolved compute_dtype.");
    }
    if (node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("cuDNN attention-backward expression stages require FP32 compute dtype.");
    }
    const DataType q_dtype = q.input_tensor_dtype.value();
    const DataType k_dtype = k.input_tensor_dtype.value();
    const DataType v_dtype = v.input_tensor_dtype.value();
    const DataType dO_dtype = dO.input_tensor_dtype.value();
    if (!isFp16OrBf16AttentionTensorDType(q_dtype) || q_dtype != k_dtype || q_dtype != v_dtype || q_dtype != dO_dtype) {
        throw std::runtime_error(
            "attention backward requires q/k/v/dO to use the same FP16 or BF16 dtype; insert explicit cast() nodes outside "
            "attention instead of relying on hidden attention-stage conversion.");
    }

    auto compiled = make_shared<CompiledAttentionBackward>();
    compiled->q_layout = node.attention_q_layout;
    compiled->k_layout = node.attention_k_layout;
    compiled->v_layout = node.attention_v_layout;
    compiled->o_layout = node.attention_o_layout;
    compiled->mask_kind = node.attention_mask_kind;
    compiled->diagonal_left_bound = node.attention_diagonal_left_bound;
    compiled->diagonal_right_bound = node.attention_diagonal_right_bound;
    compiled->attention_scale = node.attention_has_scale ? std::optional<float>(node.attention_scale) : std::nullopt;
    compiled->use_alibi_mask = node.attention_use_alibi_mask;
    compiled->use_bias = node.attention_use_bias;
    compiled->use_padding_mask = node.attention_use_padding_mask;
    compiled->use_ragged_offsets = node.attention_use_ragged_offsets;
    compiled->ragged_query_max_sequence_length = node.attention_ragged_query_max_sequence_length;
    compiled->ragged_kv_max_sequence_length = node.attention_ragged_kv_max_sequence_length;
    compiled->use_paged_kv_cache = node.attention_use_paged_kv_cache;
    compiled->paged_kv_max_sequence_length = node.attention_paged_kv_max_sequence_length;
    compiled->dropout_probability = node.attention_dropout_probability;
    compiled->compute_dtype = node.compute_dtype.value();
    compiled->dQ_dtype = q_dtype;
    compiled->dK_dtype = k_dtype;
    compiled->dV_dtype = v_dtype;
    for (const ExprNode& route_node : expr.nodes) {
        switch (route_node.op) {
            case ExprOp::ATTENTION_BACKWARD_Q:
                compiled->logical_produces_dq = true;
                break;
            case ExprOp::ATTENTION_BACKWARD_K:
                compiled->logical_produces_dk = true;
                break;
            case ExprOp::ATTENTION_BACKWARD_V:
                compiled->logical_produces_dv = true;
                break;
            case ExprOp::ATTENTION_BACKWARD_BIAS:
                compiled->logical_produces_dbias = true;
                break;
            default:
                break;
        }
    }
    if (!compiled->logical_produces_dq && !compiled->logical_produces_dk && !compiled->logical_produces_dv &&
        !compiled->logical_produces_dbias) {
        throw std::runtime_error("Attention-backward stage has no authored logical gradient output routes.");
    }
    return compiled;
}

shared_ptr<CompiledConvolution> EquationCompiler::compileConvolution(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Convolution stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isConvolutionForwardOp(node.op)) {
        throw std::runtime_error("Convolution stage output node is not a supported convolution forward op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("Convolution forward node is missing required inputs.");
    }
    if (expr.numInputs() < 2) {
        throw std::runtime_error("Convolution stage must have at least two inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Convolution stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Convolution stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Convolution stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    const ExprNode& input_node = validate_local_input(node.lhs, "lhs");
    const ExprNode& filter_node = validate_local_input(node.rhs, "rhs");

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Convolution forward node missing resolved output_dtype.");
    }

    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Convolution forward node missing resolved compute_dtype.");
    }
    if ((node.op == ExprOp::CONV2D || node.op == ExprOp::CONV3D) && node.conv_groups == 0) {
        throw std::runtime_error("Convolution forward node groups must be positive.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    const DataType supported_filter_dtype = toSupportedInputDType(node.op, filter_node.input_tensor_dtype.value());
    const DataType output_dtype = node.output_dtype.value();
    const DataType compute_dtype = node.compute_dtype.value();

    if (!isThorCudnnConvolutionFloatingDType(supported_input_dtype) || !isThorCudnnConvolutionFloatingDType(supported_filter_dtype) ||
        !isThorCudnnConvolutionFloatingDType(output_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) + " staged path uses cuDNN Frontend; " +
                                 thorCudnnConvolutionFloatingDTypesMessage() + ".");
    }
    if (!convolutionComputeDTypeIsCompatibleWithTensorDTypes({supported_input_dtype, supported_filter_dtype, output_dtype},
                                                             compute_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) +
                                 " staged path received an unsupported cuDNN compute dtype for the tensor dtypes. "
                                 "FP8 and BF16 tensors require FP32 compute; FP32 tensors support strict FP32 or explicit TF32 compute; "
                                 "FP16 tensors support FP16 or FP32 compute.");
    }

    if (node.op == ExprOp::CONV2D) {
        return make_shared<CompiledConvolution>(
            node.conv_spatial_2d, supported_input_dtype, supported_filter_dtype, output_dtype, compute_dtype, node.conv_groups);
    }
    return make_shared<CompiledConvolution>(
        node.conv_spatial_3d, supported_input_dtype, supported_filter_dtype, output_dtype, compute_dtype, node.conv_groups);
}

shared_ptr<CompiledConvolutionBackward> EquationCompiler::compileConvolutionBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Convolution-backward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isConvolutionBackwardOp(node.op)) {
        throw std::runtime_error("Convolution-backward stage output node is not a supported convolution backward op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("Convolution backward node is missing required inputs.");
    }
    if (expr.numInputs() != 2) {
        throw std::runtime_error("Convolution backward stage must have exactly two inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Convolution backward stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Convolution backward stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Convolution backward stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    const ExprNode& input_node = validate_local_input(node.lhs, "lhs");
    const ExprNode& grad_node = validate_local_input(node.rhs, "rhs");

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Convolution backward node missing resolved output_dtype.");
    }

    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Convolution backward node missing resolved compute_dtype.");
    }
    if (isConvolutionBackwardOp(node.op) && node.conv_groups == 0) {
        throw std::runtime_error("Convolution backward node groups must be positive.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    const DataType supported_grad_output_dtype = toSupportedInputDType(node.op, grad_node.input_tensor_dtype.value());
    const DataType output_dtype = node.output_dtype.value();
    const DataType compute_dtype = node.compute_dtype.value();

    if (!isThorCudnnConvolutionFloatingDType(supported_input_dtype) || !isThorCudnnConvolutionFloatingDType(supported_grad_output_dtype) ||
        !isThorCudnnConvolutionFloatingDType(output_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) + " staged path uses cuDNN Frontend; " +
                                 thorCudnnConvolutionFloatingDTypesMessage() + ".");
    }
    if (!convolutionComputeDTypeIsCompatibleWithTensorDTypes({supported_input_dtype, supported_grad_output_dtype, output_dtype},
                                                             compute_dtype)) {
        throw std::runtime_error(std::string(fusedOpTag(node.op)) +
                                 " staged path received an unsupported cuDNN compute dtype for the tensor dtypes. "
                                 "FP8 and BF16 tensors require FP32 compute; FP32 tensors support strict FP32 or explicit TF32 compute; "
                                 "FP16 tensors support FP16 or FP32 compute.");
    }

    if (node.op == ExprOp::CONV2D_BACKWARD_DATA || node.op == ExprOp::CONV2D_BACKWARD_FILTER) {
        return make_shared<CompiledConvolutionBackward>(node.op,
                                                        node.conv_spatial_2d,
                                                        supported_input_dtype,
                                                        supported_grad_output_dtype,
                                                        output_dtype,
                                                        compute_dtype,
                                                        node.fill_dims,
                                                        node.conv_groups);
    }
    return make_shared<CompiledConvolutionBackward>(node.op,
                                                    node.conv_spatial_3d,
                                                    supported_input_dtype,
                                                    supported_grad_output_dtype,
                                                    output_dtype,
                                                    compute_dtype,
                                                    node.fill_dims,
                                                    node.conv_groups);
}

shared_ptr<CompiledReduceMinMaxBackward> EquationCompiler::compileReduceMinMaxBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("ReduceMinMaxBackward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isReduceMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("ReduceMinMaxBackward stage output node is not a supported min/max backward op.");
    }

    const bool segmented =
        node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
    const uint32_t expected_inputs = segmented ? 3 : 2;
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("ReduceMinMaxBackward stage has an unexpected number of inputs.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ReduceMinMaxBackward node is missing input, grad, or offsets.");
    }

    auto validate_local_input = [&](uint32_t idx, const char* role) -> const ExprNode& {
        if (idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("ReduceMinMaxBackward ") + role + " node is out of range.");
        }
        const ExprNode& input = expr.nodes[idx];
        if (input.op != ExprOp::INPUT || !input.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("ReduceMinMaxBackward ") + role + " must be a resolved local INPUT node.");
        }
        return input;
    };

    const ExprNode& input_node = validate_local_input(node.lhs, "input");
    const ExprNode& grad_node = validate_local_input(node.rhs, "grad");
    std::optional<DataType> offset_dtype = std::nullopt;
    if (segmented) {
        const ExprNode& offsets_node = validate_local_input(node.aux, "offsets");
        offset_dtype = offsets_node.input_tensor_dtype.value();
        if (!isCanonicalRowPartitionOffsetDataType(offset_dtype.value())) {
            throw std::runtime_error("Segmented reduce-min/max backward offsets must have UINT32 or UINT64 dtype.");
        }
        if (!node.reduction_axes.empty() || !node.squeeze_axes.empty()) {
            throw std::runtime_error("Segmented reduce-min/max backward must not carry dense reduction axes.");
        }
    }

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("ReduceMinMaxBackward node missing resolved output_dtype.");
    }

    const DataType input_dtype = toSupportedInputDType(node.op, input_node.input_tensor_dtype.value());
    if (segmented && node.ragged_runtime_elements_per_value == 0) {
        throw std::runtime_error("Segmented reduce-min/max backward is missing elements-per-value metadata.");
    }

    return make_shared<CompiledReduceMinMaxBackward>(node.op,
                                                     node.reduction_axes,
                                                     node.squeeze_axes,
                                                     input_dtype,
                                                     grad_node.input_tensor_dtype.value(),
                                                     node.output_dtype.value(),
                                                     node.compute_dtype,
                                                     offset_dtype);
}

shared_ptr<CompiledScanMinMaxBackward> EquationCompiler::compileScanMinMaxBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("ScanMinMaxBackward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isScanMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("ScanMinMaxBackward stage output node is not a supported scan min/max backward op.");
    }

    const bool segmented = node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
    const uint32_t expected_inputs = segmented ? 3 : 2;
    if (expr.numInputs() != expected_inputs) {
        throw std::runtime_error("ScanMinMaxBackward stage has an unexpected number of inputs.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("ScanMinMaxBackward node is missing input or grad input.");
    }
    if (segmented && (node.aux == UINT32_MAX || node.aux >= expr.nodes.size())) {
        throw std::runtime_error("Segmented ScanMinMaxBackward node is missing offsets input.");
    }

    const ExprNode& input_node = expr.nodes[node.lhs];
    const ExprNode& grad_node = expr.nodes[node.rhs];
    if (input_node.op != ExprOp::INPUT || grad_node.op != ExprOp::INPUT) {
        throw std::runtime_error("ScanMinMaxBackward stage input and grad nodes must be local INPUT nodes.");
    }
    if (!input_node.input_tensor_dtype.has_value() || !grad_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error("ScanMinMaxBackward local input nodes missing resolved dtypes.");
    }
    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("ScanMinMaxBackward node missing resolved output_dtype.");
    }

    const ScanOp value_op = (node.op == ExprOp::SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD) ? ScanOp::Min : ScanOp::Max;
    if (!ScanMinMaxBackward::isSupported(input_node.input_tensor_dtype.value(), grad_node.input_tensor_dtype.value(),
                                         node.output_dtype.value())) {
        throw std::runtime_error("ScanMinMaxBackward takes float x, dy and dx (FP32, FP16, BF16, FP8 E4M3 or E5M2), not " +
                                 TensorDescriptor::getElementTypeName(input_node.input_tensor_dtype.value()) + ", " +
                                 TensorDescriptor::getElementTypeName(grad_node.input_tensor_dtype.value()) + " and " +
                                 TensorDescriptor::getElementTypeName(node.output_dtype.value()) + ".");
    }

    std::optional<DataType> offset_dtype = std::nullopt;
    if (segmented) {
        const ExprNode& offsets_node = expr.nodes[node.aux];
        if (offsets_node.op != ExprOp::INPUT || !offsets_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error("Segmented ScanMinMaxBackward offsets must be a local INPUT node with a resolved dtype.");
        }
        if (!SegmentedScan::isOffsetDataTypeSupported(offsets_node.input_tensor_dtype.value())) {
            throw std::runtime_error("Segmented ScanMinMaxBackward offsets must be UINT32 or UINT64.");
        }
        offset_dtype = offsets_node.input_tensor_dtype.value();
    }

    return make_shared<CompiledScanMinMaxBackward>(value_op,
                                                   node.scan_mode,
                                                   node.scan_axis,
                                                   node.scan_reverse,
                                                   segmented,
                                                   input_node.input_tensor_dtype.value(),
                                                   grad_node.input_tensor_dtype.value(),
                                                   node.output_dtype.value(),
                                                   offset_dtype);
}


static bool inputRequiresMaterialization(const ExprNode& node) {
    if (node.op != ExprOp::INPUT) {
        return false;
    }
    if (!node.input_tensor_dtype.has_value() || !node.output_dtype.has_value()) {
        return false;
    }
    return node.input_tensor_dtype.value() != node.output_dtype.value();
}

static void collectFusableRegionStoppingAt(const PhysicalExpression& expr,
                                           uint32_t root_idx,
                                           const std::unordered_set<uint32_t>& forced_boundary_nodes,
                                           std::unordered_set<uint32_t>& region_nodes,
                                           bool allow_internal_strided_view = false) {
    if (forced_boundary_nodes.count(root_idx)) {
        throw std::runtime_error("collectFusableRegionStoppingAt root cannot be a forced boundary node.");
    }

    auto canTraverseInternalStridedView = [&](uint32_t view_idx) -> bool {
        if (!allow_internal_strided_view || view_idx >= expr.nodes.size() || expr.nodes[view_idx].op != ExprOp::STRIDED_VIEW) {
            return false;
        }

        // A ragged trailing slice over an already-materialized value (most notably
        // the [T, 2H] projection feeding SwiGLU) should remain a runtime storage
        // alias, not an index-mapped fused operation.  Walking the STRIDED_VIEW
        // into the fused region hides that alias from the runtime broadcast planner
        // and forces the device-runtime ragged stage onto the scalar indexed emitter.
        //
        // Keep an internal view only when externalizing it would require materializing
        // an otherwise-fusable producer. Storage-alias chains that ultimately rest on
        // a root input or an existing stage boundary are free to externalize.
        uint32_t source_idx = expr.nodes[view_idx].lhs;
        while (source_idx < expr.nodes.size() &&
               (expr.nodes[source_idx].op == ExprOp::STRIDED_VIEW || expr.nodes[source_idx].op == ExprOp::RESHAPE)) {
            source_idx = expr.nodes[source_idx].lhs;
        }
        if (source_idx >= expr.nodes.size()) {
            throw std::runtime_error("Internal strided-view source is out of range.");
        }

        const ExprNode& source = expr.nodes[source_idx];
        if (source.op == ExprOp::INPUT) {
            return inputRequiresMaterialization(source);
        }
        return !isStageBoundaryOp(source.op);
    };

    std::vector<uint32_t> stack{root_idx};

    while (!stack.empty()) {
        uint32_t node_idx = stack.back();
        stack.pop_back();

        if (forced_boundary_nodes.count(node_idx)) {
            continue;
        }

        if (!region_nodes.insert(node_idx).second) {
            continue;
        }

        const ExprNode& node = expr.nodes[node_idx];
        if (isStageBoundaryOp(node.op) && !canTraverseInternalStridedView(node_idx)) {
            throw std::runtime_error("collectFusableRegion called on stage-boundary root.");
        }

        if (Expression::isLeafOp(node.op)) {
            continue;
        }

        uint32_t lhs_idx = node.lhs;
        if (lhs_idx >= expr.nodes.size()) {
            throw std::runtime_error("Invalid lhs node index in expression.");
        }

        const ExprNode& lhs = expr.nodes[lhs_idx];
        if ((!isStageBoundaryOp(lhs.op) || canTraverseInternalStridedView(lhs_idx)) &&
            !forced_boundary_nodes.count(lhs_idx)) {
            stack.push_back(lhs_idx);
        }

        if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
            const uint32_t effective_idx = node.rope_effective_sequence_length_node;
            if (effective_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE effective sequence length node index in expression.");
            }
            if ((!isStageBoundaryOp(expr.nodes[effective_idx].op) || canTraverseInternalStridedView(effective_idx)) &&
                !forced_boundary_nodes.count(effective_idx)) {
                stack.push_back(effective_idx);
            }
        }
        if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
            const uint32_t position_ids_idx = node.rope_position_ids_node;
            if (position_ids_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE position ids node index in expression.");
            }
            if ((!isStageBoundaryOp(expr.nodes[position_ids_idx].op) || canTraverseInternalStridedView(position_ids_idx)) &&
                !forced_boundary_nodes.count(position_ids_idx)) {
                stack.push_back(position_ids_idx);
            }
        }

        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            uint32_t rhs_idx = node.rhs;
            if (rhs_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid rhs node index in expression.");
            }

            const ExprNode& rhs = expr.nodes[rhs_idx];
            if ((!isStageBoundaryOp(rhs.op) || canTraverseInternalStridedView(rhs_idx)) &&
                !forced_boundary_nodes.count(rhs_idx)) {
                stack.push_back(rhs_idx);
            }
        }

        if (Expression::isTernaryOp(node.op)) {
            uint32_t aux_idx = node.aux;
            if (aux_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid aux node index in expression.");
            }

            const ExprNode& aux = expr.nodes[aux_idx];
            if ((!isStageBoundaryOp(aux.op) || canTraverseInternalStridedView(aux_idx)) &&
                !forced_boundary_nodes.count(aux_idx)) {
                stack.push_back(aux_idx);
            }
        }
    }
}

static void collectFusableRegion(const PhysicalExpression& expr, uint32_t root_idx, std::unordered_set<uint32_t>& region_nodes) {
    static const std::unordered_set<uint32_t> no_forced_boundaries;
    collectFusableRegionStoppingAt(expr, root_idx, no_forced_boundaries, region_nodes);
}

static bool subgraphContainsLogicalTranspose(const PhysicalExpression& expr, uint32_t root_idx) {
    if (root_idx >= expr.nodes.size()) {
        throw std::runtime_error("subgraphContainsLogicalTranspose root index out of range.");
    }

    std::vector<uint32_t> stack{root_idx};
    std::unordered_set<uint32_t> visited;
    while (!stack.empty()) {
        const uint32_t node_idx = stack.back();
        stack.pop_back();
        if (!visited.insert(node_idx).second) {
            continue;
        }

        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::TRANSPOSE) {
            return true;
        }
        // CudaKernelExpression outputs are opaque stage boundaries. Their dependencies
        // are emitted/materialized separately through cuda_kernel_input_nodes rather
        // than lhs/rhs, so logical-transpose analysis must not descend through them.
        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            continue;
        }
        if (Expression::isLeafOp(node.op)) {
            continue;
        }
        if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed expression while searching for logical transpose.");
        }
        stack.push_back(node.lhs);
        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
                throw std::runtime_error("Malformed rhs expression while searching for logical transpose.");
            }
            stack.push_back(node.rhs);
        }
        if (Expression::isTernaryOp(node.op)) {
            if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
                throw std::runtime_error("Malformed aux expression while searching for logical transpose.");
            }
            stack.push_back(node.aux);
        }
    }
    return false;
}

static void collectReachableLogicalTransposeNodes(const PhysicalExpression& expr,
                                                  uint32_t root_idx,
                                                  std::unordered_set<uint32_t>& visited,
                                                  std::vector<uint32_t>& transpose_nodes) {
    if (root_idx >= expr.nodes.size()) {
        throw std::runtime_error("collectReachableLogicalTransposeNodes root index out of range.");
    }
    if (!visited.insert(root_idx).second) {
        return;
    }

    const ExprNode& node = expr.nodes[root_idx];
    if (node.op == ExprOp::TRANSPOSE) {
        transpose_nodes.push_back(root_idx);
    }
    // CudaKernelExpression outputs are opaque stage boundaries. Their dependencies
    // are emitted/materialized separately through cuda_kernel_input_nodes rather
    // than lhs/rhs, so logical-transpose analysis must not descend through them.
    if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
        return;
    }
    if (Expression::isLeafOp(node.op)) {
        return;
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Malformed expression while collecting logical transposes.");
    }
    collectReachableLogicalTransposeNodes(expr, node.lhs, visited, transpose_nodes);
    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed rhs expression while collecting logical transposes.");
        }
        collectReachableLogicalTransposeNodes(expr, node.rhs, visited, transpose_nodes);
    }
    if (Expression::isTernaryOp(node.op)) {
        if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Malformed aux expression while collecting logical transposes.");
        }
        collectReachableLogicalTransposeNodes(expr, node.aux, visited, transpose_nodes);
    }
}

static std::vector<uint32_t> collectReachableLogicalTransposeNodes(const PhysicalExpression& expr, uint32_t root_idx) {
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> transpose_nodes;
    collectReachableLogicalTransposeNodes(expr, root_idx, visited, transpose_nodes);
    return transpose_nodes;
}

static void collectUnsupportedLogicalTransposeBoundariesImpl(const PhysicalExpression& expr,
                                                             uint32_t root_idx,
                                                             std::unordered_set<uint32_t>& visited,
                                                             std::unordered_set<uint32_t>& forced_boundaries) {
    if (root_idx >= expr.nodes.size()) {
        throw std::runtime_error("collectUnsupportedLogicalTransposeBoundaries root index out of range.");
    }
    if (!visited.insert(root_idx).second) {
        return;
    }

    const ExprNode& node = expr.nodes[root_idx];
    if (node.op == ExprOp::TRANSPOSE) {
        if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed transpose while collecting unsupported logical transpose boundaries.");
        }
        if (subgraphContainsLogicalTranspose(expr, node.lhs)) {
            forced_boundaries.insert(root_idx);
            return;
        }
    }

    // CudaKernelExpression outputs are opaque stage boundaries. Their dependencies
    // are emitted/materialized separately through cuda_kernel_input_nodes rather
    // than lhs/rhs, so logical-transpose analysis must not descend through them.
    if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
        return;
    }
    if (Expression::isLeafOp(node.op)) {
        return;
    }
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Malformed expression while collecting unsupported logical transpose boundaries.");
    }
    collectUnsupportedLogicalTransposeBoundariesImpl(expr, node.lhs, visited, forced_boundaries);
    if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
        if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
            throw std::runtime_error("Malformed rhs expression while collecting unsupported logical transpose boundaries.");
        }
        collectUnsupportedLogicalTransposeBoundariesImpl(expr, node.rhs, visited, forced_boundaries);
    }
    if (Expression::isTernaryOp(node.op)) {
        if (node.aux == UINT32_MAX || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Malformed aux expression while collecting unsupported logical transpose boundaries.");
        }
        collectUnsupportedLogicalTransposeBoundariesImpl(expr, node.aux, visited, forced_boundaries);
    }
}

static std::unordered_set<uint32_t> collectUnsupportedLogicalTransposeBoundaries(const PhysicalExpression& expr, uint32_t root_idx) {
    std::unordered_set<uint32_t> visited;
    std::unordered_set<uint32_t> forced_boundaries;
    collectUnsupportedLogicalTransposeBoundariesImpl(expr, root_idx, visited, forced_boundaries);
    return forced_boundaries;
}

static void collectBoundaryDependencies(const PhysicalExpression& expr,
                                        const std::unordered_set<uint32_t>& region_nodes,
                                        std::unordered_set<uint32_t>& boundary_nodes) {
    for (uint32_t node_idx : region_nodes) {
        const ExprNode& node = expr.nodes[node_idx];

        if (Expression::isLeafOp(node.op)) {
            continue;
        }

        uint32_t lhs_idx = node.lhs;
        if (lhs_idx >= expr.nodes.size()) {
            throw std::runtime_error("Invalid lhs node index in expression.");
        }
        if (!region_nodes.count(lhs_idx) && isStageBoundaryOp(expr.nodes[lhs_idx].op)) {
            boundary_nodes.insert(lhs_idx);
        }
        if (node.op == ExprOp::ROPE && node.rope_effective_sequence_length_node != UINT32_MAX) {
            const uint32_t effective_idx = node.rope_effective_sequence_length_node;
            if (effective_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE effective sequence length node index in expression.");
            }
            if (!region_nodes.count(effective_idx) && isStageBoundaryOp(expr.nodes[effective_idx].op)) {
                boundary_nodes.insert(effective_idx);
            }
        }
        if (node.op == ExprOp::ROPE && node.rope_position_ids_node != UINT32_MAX) {
            const uint32_t position_ids_idx = node.rope_position_ids_node;
            if (position_ids_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid RoPE position ids node index in expression.");
            }
            if (!region_nodes.count(position_ids_idx) && isStageBoundaryOp(expr.nodes[position_ids_idx].op)) {
                boundary_nodes.insert(position_ids_idx);
            }
        }

        if (Expression::isBinaryOp(node.op) || Expression::isTernaryOp(node.op)) {
            uint32_t rhs_idx = node.rhs;
            if (rhs_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid rhs node index in expression.");
            }
            if (!region_nodes.count(rhs_idx) && isStageBoundaryOp(expr.nodes[rhs_idx].op)) {
                boundary_nodes.insert(rhs_idx);
            }
        }

        if (Expression::isTernaryOp(node.op)) {
            uint32_t aux_idx = node.aux;
            if (aux_idx >= expr.nodes.size()) {
                throw std::runtime_error("Invalid aux node index in expression.");
            }
            if (!region_nodes.count(aux_idx) && isStageBoundaryOp(expr.nodes[aux_idx].op)) {
                boundary_nodes.insert(aux_idx);
            }
        }
    }
}

struct RequestedStageOutput {
    std::string name;
    uint32_t old_root_idx;
    uint32_t value_id;
    MaterializedTensorLayout materialized_layout = MaterializedTensorLayout::RowMajor;
};

static PhysicalExecutionStage buildFusedStage(const PhysicalExpression& expr,
                                              const std::unordered_set<uint32_t>& region_nodes,
                                              const std::vector<RequestedStageOutput>& requested_outputs,
                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty()) {
        throw std::runtime_error("buildFusedStage requires at least one requested output.");
    }

    std::vector<uint32_t> sorted_nodes(region_nodes.begin(), region_nodes.end());
    std::sort(sorted_nodes.begin(), sorted_nodes.end());

    PhysicalExpression stage_expr;
    stage_expr.nodes.reserve(sorted_nodes.size());

    std::unordered_map<uint32_t, uint32_t> old_to_new_node_idx;

    std::vector<uint32_t> stage_input_value_ids;
    std::unordered_map<uint32_t, uint32_t> value_id_to_local_input_slot;

    auto getOrCreateLocalInputSlot =
        [&](uint32_t value_id, NamedInput::Kind kind, const std::optional<std::string>& preferred_name = std::nullopt) -> uint32_t {
        auto it = value_id_to_local_input_slot.find(value_id);
        if (it != value_id_to_local_input_slot.end()) {
            return it->second;
        }

        uint32_t local_slot = static_cast<uint32_t>(stage_input_value_ids.size());
        stage_input_value_ids.push_back(value_id);
        value_id_to_local_input_slot.emplace(value_id, local_slot);

        NamedInput input;
        input.name = preferred_name.has_value() ? *preferred_name : ("__arg" + std::to_string(local_slot));
        input.slot = local_slot;
        input.kind = kind;
        stage_expr.inputs.push_back(std::move(input));

        return local_slot;
    };

    for (uint32_t old_idx : sorted_nodes) {
        ExprNode new_node = expr.nodes[old_idx];

        if (new_node.op == ExprOp::INPUT || new_node.op == ExprOp::RUNTIME_SCALAR || new_node.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            uint32_t value_id = new_node.input_slot;
            const NamedInput& root_input = expr.inputs.at(value_id);
            new_node.input_slot = getOrCreateLocalInputSlot(value_id, root_input.kind, root_input.name);
        } else {
            auto remapParent = [&](uint32_t old_parent, const char* field_name) -> uint32_t {
                auto it = old_to_new_node_idx.find(old_parent);
                if (it != old_to_new_node_idx.end()) {
                    return it->second;
                }

                auto out_it = node_output_value_id.find(old_parent);
                if (out_it == node_output_value_id.end()) {
                    throw std::runtime_error(std::string("Missing value id for fused stage ") + field_name + " boundary input.");
                }

                ExprNode input_node;
                input_node.op = ExprOp::INPUT;
                input_node.input_slot = getOrCreateLocalInputSlot(out_it->second, NamedInput::Kind::Tensor);

                // This local INPUT stands in for the already-materialized parent value
                // crossing a stage boundary, so it should inherit that value's dtype semantics.
                input_node.input_tensor_dtype = expr.nodes[old_parent].output_dtype;
                input_node.output_dtype = expr.nodes[old_parent].output_dtype;
                input_node.compute_dtype = expr.nodes[old_parent].compute_dtype;
                input_node.backward_output_dtype = expr.nodes[old_parent].backward_output_dtype;
                input_node.backward_compute_dtype = expr.nodes[old_parent].backward_compute_dtype;

                uint32_t new_input_idx = static_cast<uint32_t>(stage_expr.nodes.size());
                stage_expr.nodes.push_back(std::move(input_node));
                old_to_new_node_idx[old_parent] = new_input_idx;
                return new_input_idx;
            };

            if (!Expression::isLeafOp(new_node.op)) {
                new_node.lhs = remapParent(new_node.lhs, "lhs");
            }
            if (new_node.op == ExprOp::ROPE && new_node.rope_effective_sequence_length_node != UINT32_MAX) {
                new_node.rope_effective_sequence_length_node =
                    remapParent(new_node.rope_effective_sequence_length_node, "RoPE effective sequence length");
            }
            if (new_node.op == ExprOp::ROPE && new_node.rope_position_ids_node != UINT32_MAX) {
                new_node.rope_position_ids_node = remapParent(new_node.rope_position_ids_node, "RoPE position ids");
            }

            if (Expression::isBinaryOp(new_node.op) || Expression::isTernaryOp(new_node.op)) {
                new_node.rhs = remapParent(new_node.rhs, "rhs");
            }

            if (Expression::isTernaryOp(new_node.op)) {
                new_node.aux = remapParent(new_node.aux, "aux");
            }
        }

        uint32_t new_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(new_node));
        old_to_new_node_idx[old_idx] = new_idx;
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());

    for (const RequestedStageOutput& requested : requested_outputs) {
        auto it = old_to_new_node_idx.find(requested.old_root_idx);
        if (it == old_to_new_node_idx.end()) {
            throw std::runtime_error("Failed to remap fused stage output node.");
        }

        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = it->second,
            .value_id = requested.value_id,
            .materialized_layout = requested.materialized_layout,
        });
    }

    if (!stage_outputs.empty()) {
        stage_expr.output_node = stage_outputs.front().local_node_idx;
    }

    std::vector<uint32_t> logical_node_multiplicities;
    deduplicateFusedStageExpr(stage_expr, stage_outputs, logical_node_multiplicities);
    compactFusedStageInputs(stage_expr, stage_input_value_ids);

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(stage_input_value_ids),
        .outputs = std::move(stage_outputs),
        .logical_node_multiplicities = std::move(logical_node_multiplicities),
    };
}

static PhysicalExecutionStage buildCudaKernelStage(const PhysicalExpression& expr,
                                                   const std::vector<RequestedStageOutput>& requested_outputs,
                                                   const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty()) {
        throw std::runtime_error("buildCudaKernelStage requires at least one requested output.");
    }

    const ExprNode& first_output = expr.nodes.at(requested_outputs.front().old_root_idx);
    if (first_output.op != ExprOp::CUDA_KERNEL_OUTPUT) {
        throw std::runtime_error("buildCudaKernelStage called on non-CUDA-kernel output node.");
    }
    const uint32_t spec_idx = first_output.cuda_kernel_spec_index;
    if (spec_idx >= expr.cuda_kernel_expressions.size() || !expr.cuda_kernel_expressions[spec_idx]) {
        throw std::runtime_error("buildCudaKernelStage references missing CUDA kernel spec.");
    }

    PhysicalExpression stage_expr;
    stage_expr.cuda_kernel_expressions.push_back(expr.cuda_kernel_expressions[spec_idx]);

    std::vector<uint32_t> stage_input_value_ids;
    std::vector<uint32_t> local_input_node_indices;
    local_input_node_indices.reserve(first_output.cuda_kernel_input_nodes.size());

    for (uint32_t input_idx : first_output.cuda_kernel_input_nodes) {
        if (input_idx >= expr.nodes.size()) {
            throw std::runtime_error("buildCudaKernelStage input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[input_idx];
        uint32_t value_id = UINT32_MAX;
        NamedInput::Kind input_kind = NamedInput::Kind::Tensor;
        std::string local_name = "__arg" + std::to_string(stage_input_value_ids.size());
        if ((parent.op == ExprOp::INPUT || parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) &&
            !inputRequiresMaterialization(parent)) {
            value_id = parent.input_slot;
            if (value_id >= expr.inputs.size()) {
                throw std::runtime_error("buildCudaKernelStage root input slot out of range.");
            }
            input_kind = expr.inputs[value_id].kind;
            local_name = expr.inputs[value_id].name;
        } else {
            auto value_it = node_output_value_id.find(input_idx);
            if (value_it == node_output_value_id.end()) {
                throw std::runtime_error("buildCudaKernelStage missing value id for kernel input dependency.");
            }
            value_id = value_it->second;
        }

        const uint32_t local_slot = static_cast<uint32_t>(stage_input_value_ids.size());
        stage_input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{local_name, local_slot, input_kind});

        ExprNode local_input;
        local_input.op = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR ? ExprOp::TENSOR_RUNTIME_SCALAR
                         : parent.op == ExprOp::RUNTIME_SCALAR      ? ExprOp::RUNTIME_SCALAR
                                                                    : ExprOp::INPUT;
        local_input.input_slot = local_slot;
        local_input.input_tensor_dtype = parent.output_dtype;
        local_input.output_dtype = parent.output_dtype;
        local_input.compute_dtype = parent.compute_dtype;
        local_input.backward_output_dtype = parent.backward_output_dtype;
        local_input.backward_compute_dtype = parent.backward_compute_dtype;

        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(local_input));
        local_input_node_indices.push_back(local_node_idx);
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());
    for (const RequestedStageOutput& requested : requested_outputs) {
        const ExprNode& old_node = expr.nodes.at(requested.old_root_idx);
        if (old_node.op != ExprOp::CUDA_KERNEL_OUTPUT || old_node.cuda_kernel_spec_index != spec_idx) {
            throw std::runtime_error("buildCudaKernelStage requested output does not belong to the same CUDA kernel spec.");
        }
        if (old_node.cuda_kernel_input_nodes != first_output.cuda_kernel_input_nodes) {
            throw std::runtime_error("buildCudaKernelStage requested outputs have mismatched input ABI nodes.");
        }

        ExprNode new_node = old_node;
        new_node.cuda_kernel_spec_index = 0;
        new_node.cuda_kernel_input_nodes = local_input_node_indices;
        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(new_node));
        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = local_node_idx,
            .value_id = requested.value_id,
            .materialized_layout = requested.materialized_layout,
        });
    }

    return PhysicalExecutionStage{
        PhysicalExecutionStage::Kind::CudaKernel, std::move(stage_expr), std::move(stage_input_value_ids), std::move(stage_outputs), {}};
}

static PhysicalExecutionStage buildReductionStage(const PhysicalExpression& expr,
                                                  uint32_t node_idx,
                                                  uint32_t output_value_id,
                                                  const std::string& output_name,
                                                  const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isReductionOp(node.op)) {
        throw std::runtime_error("buildReductionStage called on non-reduction node.");
    }

    if (node.lhs == UINT32_MAX) {
        throw std::runtime_error("Reduction node missing lhs input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});

    ExprNode reduction = node;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(1);
    std::optional<DataType> actual_input_dtype = std::nullopt;

    uint32_t parent_idx = reduction.lhs;
    if (parent_idx >= expr.nodes.size()) {
        throw std::runtime_error("Reduction input node index out of range.");
    }

    const ExprNode& parent = expr.nodes[parent_idx];
    auto out_it = node_output_value_id.find(parent_idx);
    if (out_it != node_output_value_id.end()) {
        input_value_ids.push_back(out_it->second);
        actual_input_dtype = parent.output_dtype;
    } else if (parent.op == ExprOp::INPUT) {
        input_value_ids.push_back(parent.input_slot);
        actual_input_dtype = parent.input_tensor_dtype;
    } else {
        throw std::runtime_error("Missing value id for reduction input.");
    }

    if (!parent.output_dtype.has_value()) {
        throw std::runtime_error("Reduction parent node is missing resolved output_dtype.");
    }
    if (!actual_input_dtype.has_value()) {
        throw std::runtime_error("Reduction parent node is missing resolved actual input dtype.");
    }

    const DataType supported_input_dtype = toSupportedInputDType(node.op, actual_input_dtype.value());

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;

    // This local INPUT node represents the already-materialized value produced by the parent expression feeding the
    // reduction. Dense value and arg reductions consume that storage dtype directly; FP32 conversion happens lazily
    // inside the central CUB reduction iterator rather than through a materialized compatibility tensor.
    input_node.input_tensor_dtype = supported_input_dtype;
    input_node.output_dtype = supported_input_dtype;
    input_node.compute_dtype = defaultComputeDType(supported_input_dtype);
    input_node.backward_output_dtype = supported_input_dtype;
    input_node.backward_compute_dtype = defaultComputeDType(supported_input_dtype);

    stage_expr.nodes.push_back(std::move(input_node));

    reduction.lhs = 0;
    reduction.rhs = UINT32_MAX;
    reduction.reduction_axes = node.reduction_axes;
    reduction.squeeze_axes = node.squeeze_axes;
    reduction.compute_dtype = node.compute_dtype;

    stage_expr.nodes.push_back(std::move(reduction));
    stage_expr.output_node = 1;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 1,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = isArgMinMaxOp(node.op) ? PhysicalExecutionStage::Kind::ArgMinMax : PhysicalExecutionStage::Kind::Reduction,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static bool isArgScanExpressionOp(ScanOp op) { return op == ScanOp::ArgMin || op == ScanOp::ArgMax; }

static bool isValueScanExpressionOp(ScanOp op) { return op == ScanOp::Min || op == ScanOp::Max; }

static bool scanOpsAreValueIndexPair(ScanOp a, ScanOp b) {
    return (a == ScanOp::Min && b == ScanOp::ArgMin) || (a == ScanOp::ArgMin && b == ScanOp::Min) ||
           (a == ScanOp::Max && b == ScanOp::ArgMax) || (a == ScanOp::ArgMax && b == ScanOp::Max);
}

static bool scanNodesCanShareValueIndexStage(const ExprNode& a, const ExprNode& b) {
    if (!isScanOp(a.op) || !isScanOp(b.op) || a.op != b.op) {
        return false;
    }
    if (!scanOpsAreValueIndexPair(a.scan_op, b.scan_op)) {
        return false;
    }
    return a.lhs == b.lhs && a.rhs == b.rhs && a.scan_mode == b.scan_mode && a.scan_axis == b.scan_axis &&
           a.scan_reverse == b.scan_reverse;
}

static uint32_t findPairedScanNode(const PhysicalExpression& expr, uint32_t node_idx) {
    if (node_idx >= expr.nodes.size()) {
        return UINT32_MAX;
    }
    const ExprNode& root = expr.nodes[node_idx];
    if (!isScanOp(root.op) || (!isValueScanExpressionOp(root.scan_op) && !isArgScanExpressionOp(root.scan_op))) {
        return UINT32_MAX;
    }
    for (uint32_t candidate_idx = 0; candidate_idx < expr.nodes.size(); ++candidate_idx) {
        if (candidate_idx == node_idx) {
            continue;
        }
        if (scanNodesCanShareValueIndexStage(root, expr.nodes[candidate_idx])) {
            return candidate_idx;
        }
    }
    return UINT32_MAX;
}

static PhysicalExecutionStage buildSegmentedReductionStage(const PhysicalExpression& expr,
                                                              uint32_t node_idx,
                                                              uint32_t output_value_id,
                                                              const std::string& output_name,
                                                              const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isSegmentedReduceOp(node.op)) {
        throw std::runtime_error("buildSegmentedReductionStage called on non-segmented-reduction node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-reduction node missing values or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-reduction ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-reduction ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for segmented-reduction ") + what + ".");
    };

    const auto [values_value_id, values_dtype] = resolve_stage_parent(node.lhs, "values");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");
    if (!SegmentedReducer::isOffsetDataTypeSupported(offsets_dtype)) {
        throw std::runtime_error("Expression segmented-reduction offsets dtype is not supported.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    ExprNode values_node;
    values_node.op = ExprOp::INPUT;
    values_node.input_slot = 0;
    values_node.input_tensor_dtype = values_dtype;
    values_node.output_dtype = values_dtype;
    values_node.compute_dtype = values_dtype;
    values_node.backward_output_dtype = values_dtype;
    values_node.backward_compute_dtype = values_dtype;
    stage_expr.nodes.push_back(std::move(values_node));

    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    ExprNode offsets_node;
    offsets_node.op = ExprOp::INPUT;
    offsets_node.input_slot = 1;
    offsets_node.input_tensor_dtype = offsets_dtype;
    offsets_node.output_dtype = offsets_dtype;
    offsets_node.compute_dtype = offsets_dtype;
    offsets_node.backward_output_dtype = offsets_dtype;
    offsets_node.backward_compute_dtype = offsets_dtype;
    stage_expr.nodes.push_back(std::move(offsets_node));

    ExprNode reduction = node;
    reduction.lhs = 0;
    reduction.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(reduction));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::SegmentedReduction,
        .expr = std::move(stage_expr),
        .input_value_ids = {values_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

static PhysicalExecutionStage buildSegmentedBroadcastStage(const PhysicalExpression& expr,
                                                            uint32_t node_idx,
                                                            uint32_t output_value_id,
                                                            const std::string& output_name,
                                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isSegmentedBroadcastOp(node.op)) {
        throw std::runtime_error("buildSegmentedBroadcastStage called on non-segmented-broadcast node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Segmented-broadcast node missing per-segment values or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-broadcast ") + what + " parent node is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Segmented-broadcast ") + what + " input node is missing input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for segmented-broadcast ") + what + ".");
    };

    const auto [values_value_id, values_dtype] = resolve_stage_parent(node.lhs, "values");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    ExprNode values_node;
    values_node.op = ExprOp::INPUT;
    values_node.input_slot = 0;
    values_node.input_tensor_dtype = values_dtype;
    values_node.output_dtype = values_dtype;
    values_node.compute_dtype = values_dtype;
    values_node.backward_output_dtype = values_dtype;
    values_node.backward_compute_dtype = values_dtype;
    stage_expr.nodes.push_back(std::move(values_node));

    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    ExprNode offsets_node;
    offsets_node.op = ExprOp::INPUT;
    offsets_node.input_slot = 1;
    offsets_node.input_tensor_dtype = offsets_dtype;
    offsets_node.output_dtype = offsets_dtype;
    offsets_node.compute_dtype = offsets_dtype;
    offsets_node.backward_output_dtype = offsets_dtype;
    offsets_node.backward_compute_dtype = offsets_dtype;
    stage_expr.nodes.push_back(std::move(offsets_node));

    ExprNode broadcast = node;
    broadcast.lhs = 0;
    broadcast.rhs = 1;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(broadcast));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::SegmentedBroadcast,
        .expr = std::move(stage_expr),
        .input_value_ids = {values_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

static PhysicalExecutionStage buildRaggedConv1dCausalStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isRaggedConv1dCausalOp(node.op)) {
        throw std::runtime_error("buildRaggedConv1dCausalStage called on non-ragged-Conv1D node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D node missing values, filter, or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Ragged causal Conv1D ") + what + " parent is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            // Stage planning is also used as a structural inspection surface before
            // runtime dtype resolution.  In that case INPUT has its declared/logical
            // output dtype but not yet the dtype of the tensor that will eventually be
            // bound to the root slot.  Prefer the actual bound dtype once resolution
            // has populated it; otherwise use the declared output dtype as the
            // planning-time storage dtype.  Normal execution always resolves root
            // input dtypes before EquationCompiler::compile(), so the fallback is only
            // relevant to pre-resolution stage inspection.
            const std::optional<DataType> input_dtype =
                parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
            if (!input_dtype.has_value()) {
                throw std::runtime_error(std::string("Ragged causal Conv1D ") + what + " input is missing dtype.");
            }
            return {parent.input_slot, input_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing materialized value for ragged causal Conv1D ") + what + ".");
    };

    const auto [values_value_id, values_dtype] = resolve_stage_parent(node.lhs, "values");
    const auto [filter_value_id, filter_dtype] = resolve_stage_parent(node.rhs, "filter");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.aux, "offsets");

    PhysicalExpression stage_expr;
    auto append_input = [&](uint32_t slot, DataType dtype) {
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = slot;
        input_node.input_tensor_dtype = dtype;
        input_node.output_dtype = dtype;
        input_node.compute_dtype = dtype;
        input_node.backward_output_dtype = dtype;
        input_node.backward_compute_dtype = dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };
    append_input(0, values_dtype);
    append_input(1, filter_dtype);
    append_input(2, offsets_dtype);

    ExprNode conv = node;
    conv.lhs = 0;
    conv.rhs = 1;
    conv.aux = 2;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(conv));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RaggedConv1dCausal,
        .expr = std::move(stage_expr),
        .input_value_ids = {values_value_id, filter_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

static PhysicalExecutionStage buildRaggedConv1dCausalBackwardDataStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isRaggedConv1dCausalBackwardDataOp(node.op)) {
        throw std::runtime_error("buildRaggedConv1dCausalBackwardDataStage called on the wrong op.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Ragged causal Conv1D backward-data node missing filter, grad_output, or offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Ragged causal Conv1D backward-data ") + what +
                                         " parent is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            const std::optional<DataType> input_dtype =
                parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
            if (!input_dtype.has_value()) {
                throw std::runtime_error(std::string("Ragged causal Conv1D backward-data ") + what +
                                         " input is missing dtype.");
            }
            return {parent.input_slot, input_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing materialized value for ragged causal Conv1D backward-data ") + what + ".");
    };

    const auto [filter_value_id, filter_dtype] = resolve_stage_parent(node.lhs, "filter");
    const auto [grad_output_value_id, grad_output_dtype] = resolve_stage_parent(node.rhs, "grad_output");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.aux, "offsets");

    PhysicalExpression stage_expr;
    auto append_input = [&](uint32_t slot, DataType dtype) {
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = slot;
        input_node.input_tensor_dtype = dtype;
        input_node.output_dtype = dtype;
        input_node.compute_dtype = dtype;
        input_node.backward_output_dtype = dtype;
        input_node.backward_compute_dtype = dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };
    append_input(0, filter_dtype);
    append_input(1, grad_output_dtype);
    append_input(2, offsets_dtype);

    ExprNode dgrad = node;
    dgrad.lhs = 0;
    dgrad.rhs = 1;
    dgrad.aux = 2;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(dgrad));
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RaggedConv1dCausalBackwardData,
        .expr = std::move(stage_expr),
        .input_value_ids = {filter_value_id, grad_output_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

static PhysicalExecutionStage buildRaggedConv1dCausalBackwardFilterStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isRaggedConv1dCausalBackwardFilterOp(node.op)) {
        throw std::runtime_error("buildRaggedConv1dCausalBackwardFilterStage called on the wrong op.");
    }
    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        if (parent_idx == UINT32_MAX || parent_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Ragged causal Conv1D backward-filter missing ") + what + ".");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Ragged causal Conv1D backward-filter ") + what +
                                         " parent is missing output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            const std::optional<DataType> dtype =
                parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
            if (!dtype.has_value()) {
                throw std::runtime_error(std::string("Ragged causal Conv1D backward-filter ") + what +
                                         " input is missing dtype.");
            }
            return {parent.input_slot, dtype.value()};
        }
        throw std::runtime_error(std::string("Missing materialized value for ragged causal Conv1D backward-filter ") + what + ".");
    };
    const auto [input_value_id, input_dtype] = resolve_stage_parent(node.lhs, "input");
    const auto [grad_output_value_id, grad_output_dtype] = resolve_stage_parent(node.rhs, "grad_output");
    const auto [offsets_value_id, offsets_dtype] = resolve_stage_parent(node.aux, "offsets");

    PhysicalExpression stage_expr;
    auto append_input = [&](uint32_t slot, DataType dtype) {
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = slot;
        input_node.input_tensor_dtype = dtype;
        input_node.output_dtype = dtype;
        input_node.compute_dtype = dtype;
        input_node.backward_output_dtype = dtype;
        input_node.backward_compute_dtype = dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };
    append_input(0, input_dtype);
    append_input(1, grad_output_dtype);
    append_input(2, offsets_dtype);
    ExprNode wgrad = node;
    wgrad.lhs = 0;
    wgrad.rhs = 1;
    wgrad.aux = 2;
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
    stage_expr.nodes.push_back(std::move(wgrad));
    stage_expr.output_node = local_node_idx;
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RaggedConv1dCausalBackwardFilter,
        .expr = std::move(stage_expr),
        .input_value_ids = {input_value_id, grad_output_value_id, offsets_value_id},
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

static PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            const std::vector<RequestedStageOutput>& requested_outputs,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (requested_outputs.empty() || requested_outputs.size() > 2) {
        throw std::runtime_error("buildScanStage requires one scan output, or a paired value/index scan output.");
    }

    const ExprNode& first_node = expr.nodes.at(requested_outputs.front().old_root_idx);
    if (!isScanOp(first_node.op)) {
        throw std::runtime_error("buildScanStage called on non-scan node.");
    }
    if (requested_outputs.size() == 2) {
        const ExprNode& second_node = expr.nodes.at(requested_outputs[1].old_root_idx);
        if (!scanNodesCanShareValueIndexStage(first_node, second_node)) {
            throw std::runtime_error("buildScanStage paired outputs must be matching min/arg_min or max/arg_max scans.");
        }
    }

    const ExprNode& node = first_node;
    if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Scan node missing lhs input.");
    }
    if (node.op == ExprOp::SEGMENTED_SCAN && (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size())) {
        throw std::runtime_error("segmented_scan node missing offsets input.");
    }

    auto resolve_stage_parent = [&](uint32_t parent_idx, const char* what) -> std::pair<uint32_t, DataType> {
        const ExprNode& parent = expr.nodes[parent_idx];
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            if (!parent.output_dtype.has_value()) {
                throw std::runtime_error(std::string("Scan ") + what + " parent node is missing resolved output dtype.");
            }
            return {out_it->second, parent.output_dtype.value()};
        }
        if (parent.op == ExprOp::INPUT) {
            if (!parent.input_tensor_dtype.has_value()) {
                throw std::runtime_error(std::string("Scan ") + what + " input node is missing resolved input dtype.");
            }
            return {parent.input_slot, parent.input_tensor_dtype.value()};
        }
        throw std::runtime_error(std::string("Missing value id for scan ") + what + ".");
    };

    const auto [input_value_id, actual_input_dtype] = resolve_stage_parent(node.lhs, "input");

    for (const RequestedStageOutput& requested : requested_outputs) {
        const ExprNode& requested_node = expr.nodes.at(requested.old_root_idx);
        if (!requested_node.output_dtype.has_value()) {
            throw std::runtime_error("Scan node is missing resolved output dtype.");
        }
        // The arg scan writes a paired scan's values, in the input's dtype (compileScan checks a lone scan's pair).
        const bool arg_scan = requested_node.scan_op == ScanOp::ArgMin || requested_node.scan_op == ScanOp::ArgMax;
        if (requested_outputs.size() == 2 && !arg_scan && actual_input_dtype != requested_node.output_dtype.value()) {
            throw std::runtime_error("A paired scan's values are written in its input's dtype.");
        }
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.op == ExprOp::SEGMENTED_SCAN ? 2 : 1);
    input_value_ids.push_back(input_value_id);

    std::optional<DataType> offsets_dtype = std::nullopt;
    if (node.op == ExprOp::SEGMENTED_SCAN) {
        const auto [offsets_value_id, actual_offsets_dtype] = resolve_stage_parent(node.rhs, "offsets");
        if (!SegmentedScan::isOffsetDataTypeSupported(actual_offsets_dtype)) {
            throw std::runtime_error("Expression segmented_scan offsets must be UINT32 or UINT64.");
        }
        input_value_ids.push_back(offsets_value_id);
        offsets_dtype = actual_offsets_dtype;
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;
    input_node.input_tensor_dtype = actual_input_dtype;
    input_node.output_dtype = actual_input_dtype;
    input_node.compute_dtype = actual_input_dtype;
    input_node.backward_output_dtype = actual_input_dtype;
    input_node.backward_compute_dtype = actual_input_dtype;
    stage_expr.nodes.push_back(std::move(input_node));

    if (node.op == ExprOp::SEGMENTED_SCAN) {
        stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
        ExprNode offsets_node;
        offsets_node.op = ExprOp::INPUT;
        offsets_node.input_slot = 1;
        offsets_node.input_tensor_dtype = offsets_dtype.value();
        offsets_node.output_dtype = offsets_dtype.value();
        offsets_node.compute_dtype = offsets_dtype.value();
        offsets_node.backward_output_dtype = offsets_dtype.value();
        offsets_node.backward_compute_dtype = offsets_dtype.value();
        stage_expr.nodes.push_back(std::move(offsets_node));
    }

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.reserve(requested_outputs.size());
    uint32_t arg_local_node_idx = UINT32_MAX;

    for (const RequestedStageOutput& requested : requested_outputs) {
        ExprNode scan = expr.nodes.at(requested.old_root_idx);
        scan.lhs = 0;
        scan.rhs = node.op == ExprOp::SEGMENTED_SCAN ? 1 : UINT32_MAX;
        const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scan));
        if (isArgScanExpressionOp(stage_expr.nodes.back().scan_op)) {
            arg_local_node_idx = local_node_idx;
        }
        stage_outputs.push_back(CompiledStageOutput{
            .name = requested.name,
            .local_node_idx = local_node_idx,
            .value_id = requested.value_id,
        });
    }

    if (requested_outputs.size() == 2 && arg_local_node_idx == UINT32_MAX) {
        throw std::runtime_error("Paired scan stage is missing its arg scan output.");
    }
    stage_expr.output_node = requested_outputs.size() == 2 ? arg_local_node_idx : stage_outputs.front().local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Scan,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static PhysicalExecutionStage buildScanStage(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t output_value_id,
                                            const std::string& output_name,
                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    return buildScanStage(expr,
                          std::vector<RequestedStageOutput>{RequestedStageOutput{
                              .name = output_name,
                              .old_root_idx = node_idx,
                              .value_id = output_value_id,
                          }},
                          node_output_value_id);
}

static PhysicalExecutionStage buildSoftmaxStage(const PhysicalExpression& expr,
                                                uint32_t node_idx,
                                                uint32_t output_value_id,
                                                const std::string& output_name,
                                                const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isSoftmaxOp(node.op)) {
        throw std::runtime_error("buildSoftmaxStage called on non-softmax node.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        if (parent_idx == UINT32_MAX || parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Softmax stage input node is missing or out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for softmax stage input.");
        }
        if (!actual_input_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("Softmax stage input parent is missing resolved dtype metadata.");
        }

        DataType local_dtype = actual_input_dtype.value();
        if (!structural_input) {
            local_dtype = toSupportedInputDType(node.op, local_dtype);
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = local_dtype;
        input_node.output_dtype = local_dtype;
        input_node.compute_dtype = structural_input ? local_dtype : defaultComputeDType(local_dtype);
        input_node.backward_output_dtype = local_dtype;
        input_node.backward_compute_dtype = input_node.compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    ExprNode softmax = node;
    if (node.op == ExprOp::SOFTMAX) {
        if (node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Softmax node missing lhs input.");
        }
        const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
        add_local_input(extent.has_value() ? extent->values_node : node.lhs, 0);
        softmax.lhs = 0;
        softmax.rhs = UINT32_MAX;
        softmax.aux = UINT32_MAX;
        if (extent.has_value()) {
            add_local_input(extent->offsets_node, 1, true);
            softmax.ragged_runtime_offsets_input_slot = 1;
            softmax.ragged_runtime_batch_size = extent->batch_size;
            softmax.ragged_runtime_max_active_values = extent->max_active_values;
            softmax.ragged_runtime_elements_per_value = extent->elements_per_value;
        }
    } else {
        if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
            node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
            throw std::runtime_error("Ragged Softmax backward node is missing Y, dY, or offsets.");
        }
        const std::optional<uint32_t> aux_slot = directInputSlot(expr, node.aux);
        if (!aux_slot.has_value() || node.ragged_runtime_batch_size == 0 ||
            node.ragged_runtime_max_active_values == 0 || node.ragged_runtime_elements_per_value == 0) {
            throw std::runtime_error("Ragged Softmax backward requires canonical row-partition metadata.");
        }
        add_local_input(node.lhs, 0);
        add_local_input(node.rhs, 1);
        add_local_input(node.aux, 2, true);
        softmax.lhs = 0;
        softmax.rhs = 1;
        softmax.aux = 2;
        softmax.ragged_runtime_offsets_input_slot = 2;
    }

    stage_expr.nodes.push_back(std::move(softmax));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Softmax,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static PhysicalExecutionStage buildRmsNormStage(const PhysicalExpression& expr,
                                                uint32_t node_idx,
                                                uint32_t output_value_id,
                                                const std::string& output_name,
                                                const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isRmsNormOp(node.op)) {
        throw std::runtime_error("buildRmsNormStage called on non-RMSNorm node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("RMSNorm node missing input or scale.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(3);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        std::optional<DataType> output_dtype = std::nullopt;
        std::optional<DataType> compute_dtype = std::nullopt;
        std::optional<DataType> backward_output_dtype = std::nullopt;
        std::optional<DataType> backward_compute_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else {
            throw std::runtime_error("Missing value id for RMSNorm input.");
        }

        if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
            throw std::runtime_error("RMSNorm input parent is missing resolved dtype metadata.");
        }

        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = output_dtype.value();
        if (structural_input) {
            // Canonical row-partition offsets are structural integer metadata, not a
            // numeric RMSNorm operand. Preserve their exact dtype instead of asking
            // the floating-point compute-dtype policy to promote UINT32/UINT64.
            input_node.compute_dtype = actual_input_dtype.value();
            input_node.backward_output_dtype = actual_input_dtype.value();
            input_node.backward_compute_dtype = actual_input_dtype.value();
        } else {
            input_node.compute_dtype = compute_dtype.value_or(defaultComputeDType(actual_input_dtype.value(), output_dtype.value()));
            input_node.backward_output_dtype = backward_output_dtype.value_or(output_dtype.value());
            input_node.backward_compute_dtype = backward_compute_dtype.value_or(input_node.compute_dtype.value());
        }
        stage_expr.nodes.push_back(std::move(input_node));
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    add_local_input(node.rhs, 1);
    if (ragged_extent.has_value()) {
        add_local_input(ragged_extent->offsets_node, 2, true);
    }

    ExprNode rms_norm = node;
    rms_norm.lhs = 0;
    rms_norm.rhs = 1;
    rms_norm.aux = UINT32_MAX;
    if (ragged_extent.has_value()) {
        rms_norm.ragged_runtime_offsets_input_slot = 2;
        rms_norm.ragged_runtime_batch_size = ragged_extent->batch_size;
        rms_norm.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        rms_norm.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    stage_expr.nodes.push_back(std::move(rms_norm));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RmsNorm,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}


static PhysicalExecutionStage buildLayerNormStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isLayerNormOp(node.op)) {
        throw std::runtime_error("buildLayerNormStage called on non-LayerNorm node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX ||
        node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("LayerNorm node is missing input, scale, or bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(4);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for LayerNorm input.");
        }
        if (!actual_input_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("LayerNorm input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        if (structural_input) {
            input_node.compute_dtype = actual_input_dtype.value();
            input_node.backward_output_dtype = actual_input_dtype.value();
            input_node.backward_compute_dtype = actual_input_dtype.value();
        } else {
            input_node.compute_dtype = parent.compute_dtype.value_or(
                defaultComputeDType(actual_input_dtype.value(), parent.output_dtype.value()));
            input_node.backward_output_dtype = parent.backward_output_dtype.value_or(parent.output_dtype.value());
            input_node.backward_compute_dtype = parent.backward_compute_dtype.value_or(input_node.compute_dtype.value());
        }
        stage_expr.nodes.push_back(std::move(input_node));
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    add_local_input(node.rhs, 1);
    add_local_input(node.aux, 2);
    if (ragged_extent.has_value()) {
        add_local_input(ragged_extent->offsets_node, 3, true);
    }

    ExprNode layer_norm = node;
    layer_norm.lhs = 0;
    layer_norm.rhs = 1;
    layer_norm.aux = 2;
    if (ragged_extent.has_value()) {
        layer_norm.ragged_runtime_offsets_input_slot = 3;
        layer_norm.ragged_runtime_batch_size = ragged_extent->batch_size;
        layer_norm.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        layer_norm.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    stage_expr.nodes.push_back(std::move(layer_norm));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::LayerNorm,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}


// A fold (direct_conv1d_fold) has no filter input: the tap planes (0), the bias when it is a tensor, then the offsets.
// One DIRECT_CONV1D node as a stage. Local inputs: x (0; the values behind a ragged extent marker), the filter (1),
// the bias when it is a tensor (2), then the ragged offsets (structural). A constant bias stays a local SCALAR_FP.
static PhysicalExecutionStage buildDirectConv1dStage(const PhysicalExpression& expr,
                                                     uint32_t node_idx,
                                                     uint32_t output_value_id,
                                                     const std::string& output_name,
                                                     const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConv1dOp(node.op)) {
        throw std::runtime_error("buildDirectConv1dStage called on a non-direct-Conv1D node.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D node is missing its input, filter, or bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto add_local_input = [&](uint32_t parent_idx, bool structural_input) {
        const ExprNode& parent = expr.nodes[parent_idx];
        const uint32_t local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            throw std::runtime_error("Missing value id for a direct Conv1D input.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Direct Conv1D input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = structural_input ? actual_input_dtype : parent.output_dtype.value_or(actual_input_dtype.value());
        input_node.compute_dtype = input_node.output_dtype;
        input_node.backward_output_dtype = input_node.output_dtype;
        input_node.backward_compute_dtype = input_node.output_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return local_slot;
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    ExprNode conv = node;
    conv.lhs = add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, false);
    const bool fold = node.direct_conv1d_fold;
    if (fold && expr.nodes[node.rhs].op != ExprOp::SCALAR_FP) {
        throw std::runtime_error("A direct Conv1D fold's filter operand must be a scalar constant.");
    }
    if (!fold) {
        conv.rhs = add_local_input(node.rhs, false);
    }
    const ExprNode& bias = expr.nodes[node.aux];
    const bool constant_bias = bias.op == ExprOp::SCALAR_FP;
    if (!constant_bias) {
        conv.aux = add_local_input(node.aux, false);
    }
    if (ragged_extent.has_value()) {
        conv.ragged_runtime_offsets_input_slot = add_local_input(ragged_extent->offsets_node, true);
    }
    if (constant_bias) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        conv.aux = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    if (fold) {
        ExprNode scalar = expr.nodes[node.rhs];
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        conv.rhs = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    stage_expr.nodes.push_back(std::move(conv));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConv1d,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// A fold's routes have no filter input: y or the kept z, where the derivative is taken (0), dY (1), the bias when it is
// a tensor, then the offsets.
// One DIRECT_CONV1D_BACKWARD_* route as a stage (mergeDirectConv1dBackwardStages joins a convolution's routes). Local
// inputs: x (0; the values behind a ragged extent marker), the filter (1), dY (2), the bias when it is a tensor (3),
// then the ragged offsets (structural). A constant bias stays a local SCALAR_FP.
static PhysicalExecutionStage buildDirectConv1dBackwardStage(const PhysicalExpression& expr,
                                                             uint32_t node_idx,
                                                             uint32_t output_value_id,
                                                             const std::string& output_name,
                                                             const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isDirectConv1dBackwardOp(node.op)) {
        throw std::runtime_error("buildDirectConv1dBackwardStage called on a node that is not a direct Conv1D gradient.");
    }
    if (node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size() || node.aux >= expr.nodes.size() ||
        node.alpha_node >= expr.nodes.size()) {
        throw std::runtime_error("Direct Conv1D gradient is missing x, the filter, dY or the bias.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    auto add_local_input = [&](uint32_t parent_idx, bool structural_input) {
        const ExprNode& parent = expr.nodes[parent_idx];
        const uint32_t local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        if (const auto out_it = node_output_value_id.find(parent_idx); out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype.has_value() ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            throw std::runtime_error("Missing value id for a direct Conv1D gradient input.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Direct Conv1D gradient input parent is missing resolved dtype metadata.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = structural_input ? actual_input_dtype : parent.output_dtype.value_or(actual_input_dtype.value());
        input_node.compute_dtype = input_node.output_dtype;
        input_node.backward_output_dtype = input_node.output_dtype;
        input_node.backward_compute_dtype = input_node.output_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return local_slot;
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    ExprNode route = node;
    route.lhs = add_local_input(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, false);
    const bool fold = node.direct_conv1d_fold;
    if (fold && (expr.nodes[node.rhs].op != ExprOp::SCALAR_FP || !ragged_extent.has_value())) {
        throw std::runtime_error("A direct Conv1D fold's gradient takes a scalar for the filter and its output behind an extent marker.");
    }
    if (!fold) {
        route.rhs = add_local_input(node.rhs, false);
    }
    const std::optional<DirectRaggedRuntimeExtent> dy_extent = directRaggedRuntimeExtent(expr, node.aux);
    if (dy_extent.has_value() && (!ragged_extent.has_value() || dy_extent->offsets_input_slot != ragged_extent->offsets_input_slot)) {
        throw std::runtime_error("Direct Conv1D gradient dY carries a row partition other than x's.");
    }
    route.aux = add_local_input(dy_extent.has_value() ? dy_extent->values_node : node.aux, false);
    const ExprNode& bias = expr.nodes[node.alpha_node];
    const bool constant_bias = bias.op == ExprOp::SCALAR_FP;
    if (!constant_bias) {
        route.alpha_node = add_local_input(node.alpha_node, false);
    }
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = add_local_input(ragged_extent->offsets_node, true);
    }
    if (constant_bias) {
        ExprNode scalar = bias;
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        route.alpha_node = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    if (fold) {
        ExprNode scalar = expr.nodes[node.rhs];
        scalar.lhs = UINT32_MAX;
        scalar.rhs = UINT32_MAX;
        scalar.aux = UINT32_MAX;
        route.rhs = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(scalar));
    }
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    stage_expr.output_node = local_node_idx;

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::DirectConv1dBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name, .local_node_idx = local_node_idx, .value_id = output_value_id}},
    };
}

// The routes of one convolution (same inputs, same forward metadata) become one stage: one backward launch writes
// every gradient asked for.
static std::string directConv1dBackwardMergeKey(const PhysicalExecutionStage& stage) {
    const ExprNode& node = stage.expr.nodes.at(stage.expr.output_node);
    std::string key = "direct_conv1d_bwd";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    const ConvolutionSpatial1d& spatial = node.ragged_conv_spatial_1d;
    key += ";s=" + std::to_string(spatial.stride) + ",d=" + std::to_string(spatial.dilation) + ",pre=" +
           std::to_string(spatial.pre_padding) + ",post=" + std::to_string(spatial.post_padding);
    key += ";in=" + std::to_string(node.ragged_conv1d_input_channels) + ",out=" + std::to_string(node.ragged_conv1d_output_channels) +
           ",r=" + std::to_string(node.ragged_conv1d_kernel_width) + ",g=" + std::to_string(node.ragged_conv1d_groups);
    key += ";batch=" + std::to_string(node.ragged_runtime_batch_size) + ",active=" + std::to_string(node.ragged_runtime_max_active_values);
    const ExprNode& bias = stage.expr.nodes.at(node.alpha_node);
    if (bias.op == ExprOp::SCALAR_FP) key += ";bias=" + formatFloatCanonical(bias.scalar_fp);
    key += ";epilogue=" + node.direct_conv1d_epilogue;
    if (node.direct_conv1d_fold) key += ";fold";
    if (node.direct_conv1d_fold_preactivation) key += ";z";
    return key;
}

static void mergeDirectConv1dBackwardStages(std::vector<PhysicalExecutionStage>& stages) {
    std::unordered_map<std::string, size_t> first_by_key;
    std::vector<PhysicalExecutionStage> merged;
    merged.reserve(stages.size());
    for (PhysicalExecutionStage& stage : stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::DirectConv1dBackward) {
            merged.push_back(std::move(stage));
            continue;
        }
        const std::string key = directConv1dBackwardMergeKey(stage);
        const auto it = first_by_key.find(key);
        if (it == first_by_key.end()) {
            first_by_key.emplace(key, merged.size());
            merged.push_back(std::move(stage));
            continue;
        }
        PhysicalExecutionStage& target = merged.at(it->second);
        if (stage.outputs.size() != 1 || stage.input_value_ids != target.input_value_ids) {
            throw std::runtime_error("Direct Conv1D backward merge has incompatible input ownership.");
        }
        const uint32_t local_idx = static_cast<uint32_t>(target.expr.nodes.size());
        target.expr.nodes.push_back(stage.expr.nodes.at(stage.expr.output_node));
        CompiledStageOutput output = stage.outputs.front();
        output.local_node_idx = local_idx;
        target.outputs.push_back(std::move(output));
    }
    stages = std::move(merged);
}

static bool isEmbeddingRootFusionOp(ExprOp op) {
    switch (op) {
        case ExprOp::ADD:
        case ExprOp::SUB:
        case ExprOp::MUL:
        case ExprOp::DIV:
        case ExprOp::NEG:
            return true;
        default:
            return false;
    }
}

static bool collectEmbeddingRootFusionNodes(const PhysicalExpression& expr,
                                            uint32_t node_idx,
                                            uint32_t& embedding_node_idx,
                                            std::unordered_set<uint32_t>& region) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }

    const ExprNode& node = expr.nodes[node_idx];
    if (isEmbeddingLookupOp(node.op)) {
        if (embedding_node_idx != UINT32_MAX && embedding_node_idx != node_idx) {
            return false;
        }
        embedding_node_idx = node_idx;
        region.insert(node_idx);
        return true;
    }

    if (node.op == ExprOp::INPUT || node.op == ExprOp::SCALAR_FP) {
        return true;
    }

    if (!isEmbeddingRootFusionOp(node.op)) {
        return false;
    }

    bool ok = true;
    bool saw_embedding = false;
    auto visit_parent = [&](uint32_t parent_idx) {
        if (parent_idx == UINT32_MAX) {
            ok = false;
            return;
        }
        const uint32_t before = embedding_node_idx;
        if (!collectEmbeddingRootFusionNodes(expr, parent_idx, embedding_node_idx, region)) {
            ok = false;
            return;
        }
        if (embedding_node_idx != UINT32_MAX && (before == UINT32_MAX || before == embedding_node_idx)) {
            saw_embedding = true;
        }
    };

    visit_parent(node.lhs);
    if (node.op != ExprOp::NEG) {
        visit_parent(node.rhs);
    }
    if (!ok || embedding_node_idx == UINT32_MAX || !saw_embedding) {
        return false;
    }

    region.insert(node_idx);
    return true;
}

static bool canBuildEmbeddingRootFusedStage(const PhysicalExpression& expr, uint32_t root_idx, uint32_t& embedding_node_idx) {
    embedding_node_idx = UINT32_MAX;
    std::unordered_set<uint32_t> region;
    if (!collectEmbeddingRootFusionNodes(expr, root_idx, embedding_node_idx, region)) {
        return false;
    }
    return embedding_node_idx != UINT32_MAX && embedding_node_idx != root_idx;
}

static PhysicalExecutionStage buildEmbeddingRootFusedStage(const PhysicalExpression& expr,
                                                          uint32_t root_idx,
                                                          uint32_t output_value_id,
                                                          const std::string& output_name,
                                                          const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    uint32_t embedding_node_idx = UINT32_MAX;
    std::unordered_set<uint32_t> region;
    if (!collectEmbeddingRootFusionNodes(expr, root_idx, embedding_node_idx, region) || embedding_node_idx == UINT32_MAX ||
        embedding_node_idx == root_idx) {
        throw std::runtime_error("buildEmbeddingRootFusedStage called for a non-fusible embedding-root expression.");
    }

    const ExprNode& embedding = expr.nodes[embedding_node_idx];
    if (embedding.lhs == UINT32_MAX || embedding.rhs == UINT32_MAX || embedding.lhs >= expr.nodes.size() || embedding.rhs >= expr.nodes.size()) {
        throw std::runtime_error("Embedding-root fused stage has malformed EmbeddingLookup inputs.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    std::unordered_map<uint32_t, uint32_t> local_node_by_old;
    std::unordered_map<uint32_t, uint32_t> local_input_slot_by_old;

    auto add_local_input = [&](uint32_t parent_idx, uint32_t forced_slot) -> uint32_t {
        auto existing = local_node_by_old.find(parent_idx);
        if (existing != local_node_by_old.end()) {
            return existing->second;
        }
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Embedding-root fused stage input parent is out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        if (parent.op != ExprOp::INPUT) {
            throw std::runtime_error("Embedding-root fusion currently supports only direct tensor inputs as external operands.");
        }
        if (!parent.input_tensor_dtype.has_value() || !parent.output_dtype.has_value()) {
            throw std::runtime_error("Embedding-root fusion input is missing dtype metadata.");
        }
        const uint32_t local_slot = forced_slot == UINT32_MAX ? static_cast<uint32_t>(stage_expr.inputs.size()) : forced_slot;
        if (local_slot != stage_expr.inputs.size()) {
            throw std::runtime_error("Embedding-root fusion internal input slots must be appended in order.");
        }
        uint32_t value_id = parent.input_slot;
        auto value_it = node_output_value_id.find(parent_idx);
        if (value_it != node_output_value_id.end()) {
            value_id = value_it->second;
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{std::string("__arg") + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = parent.input_tensor_dtype.value();
        input_node.output_dtype = parent.output_dtype.value();
        input_node.compute_dtype = parent.compute_dtype.value_or(parent.output_dtype.value());
        input_node.backward_output_dtype = parent.backward_output_dtype.value_or(parent.output_dtype.value());
        input_node.backward_compute_dtype = parent.backward_compute_dtype.value_or(input_node.compute_dtype.value());
        const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(input_node));
        local_node_by_old[parent_idx] = local_idx;
        local_input_slot_by_old[parent_idx] = local_slot;
        return local_idx;
    };

    add_local_input(embedding.lhs, 0);
    add_local_input(embedding.rhs, 1);

    std::function<uint32_t(uint32_t)> copy_node = [&](uint32_t old_idx) -> uint32_t {
        auto existing = local_node_by_old.find(old_idx);
        if (existing != local_node_by_old.end()) {
            return existing->second;
        }
        if (old_idx >= expr.nodes.size()) {
            throw std::runtime_error("Embedding-root fusion node index out of range.");
        }
        const ExprNode& old = expr.nodes[old_idx];
        if (old.op == ExprOp::INPUT) {
            return add_local_input(old_idx, UINT32_MAX);
        }
        if (old.op == ExprOp::SCALAR_FP) {
            ExprNode scalar = old;
            const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
            stage_expr.nodes.push_back(std::move(scalar));
            local_node_by_old[old_idx] = local_idx;
            return local_idx;
        }
        if (old_idx == embedding_node_idx) {
            ExprNode lookup = old;
            lookup.lhs = local_node_by_old.at(embedding.lhs);
            lookup.rhs = local_node_by_old.at(embedding.rhs);
            lookup.aux = UINT32_MAX;
            const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
            stage_expr.nodes.push_back(std::move(lookup));
            local_node_by_old[old_idx] = local_idx;
            return local_idx;
        }
        if (!isEmbeddingRootFusionOp(old.op)) {
            throw std::runtime_error("Embedding-root fusion encountered an unsupported epilogue op.");
        }
        ExprNode copy = old;
        copy.lhs = copy_node(old.lhs);
        if (old.op != ExprOp::NEG) {
            copy.rhs = copy_node(old.rhs);
        } else {
            copy.rhs = UINT32_MAX;
        }
        copy.aux = UINT32_MAX;
        const uint32_t local_idx = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(copy));
        local_node_by_old[old_idx] = local_idx;
        return local_idx;
    };

    const uint32_t local_root = copy_node(root_idx);
    stage_expr.output_node = local_root;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{.name = output_name, .local_node_idx = local_root, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::EmbeddingLookup,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

static PhysicalExecutionStage buildEmbeddingLookupStage(const PhysicalExpression& expr,
                                                        uint32_t node_idx,
                                                        uint32_t output_value_id,
                                                        const std::string& output_name,
                                                        const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isEmbeddingLookupOp(node.op)) {
        throw std::runtime_error("buildEmbeddingLookupStage called on non-EmbeddingLookup node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.lhs >= expr.nodes.size() || node.rhs >= expr.nodes.size()) {
        throw std::runtime_error("EmbeddingLookup node missing indices or weights input.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2);

    auto add_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> actual_input_dtype = std::nullopt;
        std::optional<DataType> output_dtype = std::nullopt;
        std::optional<DataType> compute_dtype = std::nullopt;
        std::optional<DataType> backward_output_dtype = std::nullopt;
        std::optional<DataType> backward_compute_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            value_id = out_it->second;
            actual_input_dtype = parent.output_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            actual_input_dtype = parent.input_tensor_dtype;
            output_dtype = parent.output_dtype;
            compute_dtype = parent.compute_dtype;
            backward_output_dtype = parent.backward_output_dtype;
            backward_compute_dtype = parent.backward_compute_dtype;
        } else {
            throw std::runtime_error("Missing value id for EmbeddingLookup input.");
        }
        if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
            throw std::runtime_error("EmbeddingLookup parent is missing resolved dtype metadata.");
        }

        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{std::string("__arg") + std::to_string(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = output_dtype.value();
        input_node.compute_dtype = compute_dtype.value_or(output_dtype.value());
        input_node.backward_output_dtype = backward_output_dtype.value_or(output_dtype.value());
        input_node.backward_compute_dtype = backward_compute_dtype.value_or(input_node.compute_dtype.value());
        stage_expr.nodes.push_back(std::move(input_node));
    };

    add_local_input(node.lhs, 0);
    add_local_input(node.rhs, 1);

    ExprNode lookup = node;
    lookup.lhs = 0;
    lookup.rhs = 1;
    lookup.aux = UINT32_MAX;
    stage_expr.nodes.push_back(std::move(lookup));
    stage_expr.output_node = 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{.name = output_name, .local_node_idx = 2, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::EmbeddingLookup,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

static PhysicalExecutionStage buildInputTransposedMaterializationStage(const PhysicalExpression& expr,
                                                                       uint32_t parent_idx,
                                                                       uint32_t output_value_id,
                                                                       const std::string& output_name,
                                                                       const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    if (parent_idx >= expr.nodes.size()) {
        throw std::runtime_error("buildInputTransposedMaterializationStage parent index out of range.");
    }

    const ExprNode& parent = expr.nodes[parent_idx];

    uint32_t input_value_id = UINT32_MAX;
    std::optional<DataType> actual_input_dtype = std::nullopt;
    std::optional<DataType> output_dtype = std::nullopt;
    std::optional<DataType> compute_dtype = std::nullopt;
    std::optional<DataType> backward_output_dtype = std::nullopt;
    std::optional<DataType> backward_compute_dtype = std::nullopt;

    auto out_it = node_output_value_id.find(parent_idx);
    if (out_it != node_output_value_id.end()) {
        input_value_id = out_it->second;
        actual_input_dtype = parent.output_dtype;
        output_dtype = parent.output_dtype;
        compute_dtype = parent.compute_dtype;
        backward_output_dtype = parent.backward_output_dtype;
        backward_compute_dtype = parent.backward_compute_dtype;
    } else if (parent.op == ExprOp::INPUT) {
        input_value_id = parent.input_slot;
        actual_input_dtype = parent.input_tensor_dtype;
        output_dtype = parent.output_dtype;
        compute_dtype = parent.compute_dtype;
        backward_output_dtype = parent.backward_output_dtype;
        backward_compute_dtype = parent.backward_compute_dtype;
    } else {
        throw std::runtime_error("Missing materialized value id for transposed input materialization parent.");
    }

    if (!actual_input_dtype.has_value() || !output_dtype.has_value()) {
        throw std::runtime_error("Transposed input materialization parent is missing resolved dtype metadata.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0, NamedInput::Kind::Tensor});

    ExprNode input_node;
    input_node.op = ExprOp::INPUT;
    input_node.input_slot = 0;
    input_node.input_tensor_dtype = actual_input_dtype.value();
    input_node.output_dtype = output_dtype;
    input_node.compute_dtype = compute_dtype;
    input_node.backward_output_dtype = backward_output_dtype;
    input_node.backward_compute_dtype = backward_compute_dtype;
    stage_expr.nodes.push_back(std::move(input_node));
    stage_expr.output_node = 0;

    std::vector<uint32_t> input_value_ids{input_value_id};
    std::vector<CompiledStageOutput> stage_outputs{CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 0,
        .value_id = output_value_id,
        .materialized_layout = MaterializedTensorLayout::Transposed,
    }};

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::FusedKernel,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

struct PendingMatmulBgradOutput {
    uint32_t reduce_node_idx = UINT32_MAX;
    uint32_t value_id = UINT32_MAX;
    std::string name;
};

static PhysicalExecutionStage buildMatmulStage(const PhysicalExpression& expr,
                                               uint32_t node_idx,
                                               uint32_t output_value_id,
                                               const std::string& output_name,
                                               const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                               const std::vector<PendingMatmulBgradOutput>& bgrad_outputs = {}) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isMatmulOp(node.op)) {
        throw std::runtime_error("buildMatmulStage called on non-matmul node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (node.op == ExprOp::GEMM && node.aux == UINT32_MAX)) {
        throw std::runtime_error("Matmul/gemm node missing required input(s).");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve((node.op == ExprOp::MATMUL ? 4u : 5u) + (node.matmul_epilogue_aux != UINT32_MAX ? 1u : 0u));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul/gemm input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        std::string input_name;
        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
            input_name = inputNameForSlot(local_slot) + ":value" + std::to_string(out_it->second) + ":" +
                         opName(parent.op) + ":node" + std::to_string(parent_idx);
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
            if (parent.input_slot >= expr.inputs.size()) {
                throw std::runtime_error("Matmul/gemm root input slot is out of range.");
            }
            input_name = inputNameForSlot(local_slot) + ":root:" + expr.inputs[parent.input_slot].name;
        } else {
            throw std::runtime_error("Missing value id for matmul/gemm input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Matmul/gemm parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Matmul/gemm parent node missing resolved actual input dtype.");
        }

        stage_expr.inputs.push_back(NamedInput{input_name.empty() ? inputNameForSlot(local_slot) : input_name,
                                                local_slot,
                                                NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    auto bind_parent_to_local_scalar = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx == UINT32_MAX) {
            return;
        }
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul/gemm scalar node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        if (parent.op == ExprOp::SCALAR_FP) {
            ExprNode scalar_node = parent;
            scalar_node.input_slot = UINT32_MAX;
            stage_expr.nodes.push_back(std::move(scalar_node));
            return;
        }
        if (parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            if (parent.input_slot >= expr.inputs.size()) {
                throw std::runtime_error("Matmul/gemm dynamic scale parent input slot is out of range.");
            }
            input_value_ids.push_back(parent.input_slot);

            const NamedInput::Kind input_kind =
                (parent.op == ExprOp::RUNTIME_SCALAR) ? NamedInput::Kind::RuntimeScalarFp32 : NamedInput::Kind::TensorRuntimeScalar;

            stage_expr.inputs.push_back(NamedInput{expr.inputs[parent.input_slot].name, local_slot, input_kind});

            ExprNode input_node;
            input_node.op = parent.op;
            input_node.input_slot = local_slot;
            input_node.input_tensor_dtype = DataType::FP32;
            input_node.output_dtype = parent.output_dtype.has_value() ? parent.output_dtype.value() : DataType::FP32;
            input_node.compute_dtype = parent.compute_dtype;
            input_node.backward_output_dtype = parent.backward_output_dtype;
            input_node.backward_compute_dtype = parent.backward_compute_dtype;
            stage_expr.nodes.push_back(std::move(input_node));
            return;
        }

        // Arbitrary scalar subexpressions are materialized ahead of the GEMM stage as 1-element tensor values,
        // and direct tensor inputs may also be used as GEMM scales when they resolve to a single element.
        bind_parent_to_local_tensor_input(parent_idx, local_slot);
    };

    bool absorbed_lhs_transpose = false;
    bool absorbed_rhs_transpose = false;
    uint32_t effective_lhs_parent = node.lhs;
    uint32_t effective_rhs_parent = node.rhs;
    if (node.matmul_backward_epilogue == MatmulBackwardEpilogue::Default) {
        effective_lhs_parent = peelExplicitTransposeChain(expr, node.lhs, absorbed_lhs_transpose);
        effective_rhs_parent = peelExplicitTransposeChain(expr, node.rhs, absorbed_rhs_transpose);
    }

    const std::optional<DirectRaggedRuntimeExtent> lhs_ragged_extent =
        directRaggedRuntimeExtent(expr, effective_lhs_parent);
    const std::optional<DirectRaggedRuntimeExtent> rhs_ragged_extent =
        directRaggedRuntimeExtent(expr, effective_rhs_parent);
    if (lhs_ragged_extent.has_value() && rhs_ragged_extent.has_value() &&
        (lhs_ragged_extent->offsets_input_slot != rhs_ragged_extent->offsets_input_slot ||
         lhs_ragged_extent->batch_size != rhs_ragged_extent->batch_size ||
         lhs_ragged_extent->max_active_values != rhs_ragged_extent->max_active_values)) {
        throw std::runtime_error("Packed MATMUL operands carry incompatible row partitions.");
    }

    bind_parent_to_local_tensor_input(
        lhs_ragged_extent.has_value() ? lhs_ragged_extent->values_node : effective_lhs_parent,
        static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t lhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    bind_parent_to_local_tensor_input(
        rhs_ragged_extent.has_value() ? rhs_ragged_extent->values_node : effective_rhs_parent,
        static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t rhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    uint32_t aux_local = UINT32_MAX;
    if (node.op == ExprOp::GEMM) {
        bind_parent_to_local_tensor_input(node.aux, static_cast<uint32_t>(stage_expr.inputs.size()));
        aux_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    uint32_t alpha_local = UINT32_MAX;
    if (node.alpha_node != UINT32_MAX) {
        bind_parent_to_local_scalar(node.alpha_node, static_cast<uint32_t>(stage_expr.inputs.size()));
        alpha_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }
    uint32_t beta_local = UINT32_MAX;
    if (node.beta_node != UINT32_MAX) {
        bind_parent_to_local_scalar(node.beta_node, static_cast<uint32_t>(stage_expr.inputs.size()));
        beta_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    uint32_t epilogue_aux_local = UINT32_MAX;
    if (node.matmul_epilogue_aux != UINT32_MAX) {
        bind_parent_to_local_tensor_input(node.matmul_epilogue_aux, static_cast<uint32_t>(stage_expr.inputs.size()));
        epilogue_aux_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    }

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent =
        lhs_ragged_extent.has_value() ? lhs_ragged_extent : rhs_ragged_extent;
    uint32_t ragged_offsets_local_slot = UINT32_MAX;
    if (ragged_extent.has_value()) {
        ragged_offsets_local_slot = static_cast<uint32_t>(stage_expr.inputs.size());
        bind_parent_to_local_tensor_input(ragged_extent->offsets_node, ragged_offsets_local_slot);
    }

    ExprNode route = node;
    route.lhs = lhs_local;
    route.rhs = rhs_local;
    route.aux = aux_local;
    route.alpha_node = alpha_local;
    route.beta_node = beta_local;
    route.matmul_epilogue_aux = epilogue_aux_local;
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = ragged_offsets_local_slot;
        route.ragged_runtime_batch_size = ragged_extent->batch_size;
        route.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        route.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    }
    route.transpose_lhs = node.transpose_lhs ^ absorbed_lhs_transpose;
    route.transpose_rhs = node.transpose_rhs ^ absorbed_rhs_transpose;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    for (const PendingMatmulBgradOutput& bgrad : bgrad_outputs) {
        if (bgrad.reduce_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("Matmul bias-gradient output node index is out of range.");
        }
        ExprNode local_bgrad = expr.nodes.at(bgrad.reduce_node_idx);
        if (local_bgrad.op != ExprOp::REDUCE_SUM || local_bgrad.lhs != node_idx || local_bgrad.reduction_axes.size() != 1 ||
            local_bgrad.reduction_axes[0] != 0 || local_bgrad.squeeze_axes.size() != 1 || local_bgrad.squeeze_axes[0] != 0) {
            throw std::runtime_error("Matmul bias-gradient output must be reduce_sum(matmul_output, axis=0).");
        }
        local_bgrad.lhs = stage_expr.output_node;
        stage_expr.nodes.push_back(std::move(local_bgrad));
        stage_outputs.push_back(CompiledStageOutput{
            .name = bgrad.name,
            .local_node_idx = static_cast<uint32_t>(stage_expr.nodes.size() - 1),
            .value_id = bgrad.value_id,
        });
    }

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Matmul,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

std::shared_ptr<CompiledInPlaceRope> EquationCompiler::compileInPlaceRope(const PhysicalExpression& expr,
                                                                          const std::vector<CompiledStageOutput>& outputs) {
    if (outputs.empty()) {
        throw std::runtime_error("In-place RoPE stage requires at least one output.");
    }
    auto compiled = std::make_shared<CompiledInPlaceRope>();
    compiled->tensors.reserve(outputs.size());

    for (const CompiledStageOutput& output : outputs) {
        if (output.local_node_idx >= expr.nodes.size()) {
            throw std::runtime_error("In-place RoPE output node index out of range.");
        }
        const ExprNode& rope = expr.nodes.at(output.local_node_idx);
        if (rope.op != ExprOp::ROPE || rope.lhs == UINT32_MAX || rope.lhs >= expr.nodes.size()) {
            throw std::runtime_error("In-place RoPE stage output must be a ROPE node.");
        }
        const ExprNode& reshape = expr.nodes.at(rope.lhs);
        if (reshape.op != ExprOp::RESHAPE || reshape.lhs == UINT32_MAX || reshape.lhs >= expr.nodes.size()) {
            throw std::runtime_error("In-place RoPE stage expects ROPE(RESHAPE(INPUT)).");
        }
        const ExprNode& input = expr.nodes.at(reshape.lhs);
        if (input.op != ExprOp::INPUT || input.input_slot == UINT32_MAX) {
            throw std::runtime_error("In-place RoPE stage reshape source must be an INPUT node.");
        }
        if (!input.input_tensor_dtype.has_value() || !rope.output_dtype.has_value()) {
            throw std::runtime_error("In-place RoPE stage nodes must have resolved dtypes.");
        }
        if (input.input_tensor_dtype.value() != rope.output_dtype.value()) {
            throw std::runtime_error("In-place RoPE requires input and output dtype to match.");
        }
        RotaryPositionEmbeddingOptions options;
        options.sequence_axis = rope.rope_sequence_axis;
        options.head_dim_axis = rope.rope_head_dim_axis;
        options.rotary_dim = rope.rope_rotary_dim;
        options.base = rope.rope_base;
        options.position_offset = rope.rope_position_offset;
        options.interleaved = rope.rope_interleaved;
        options.inverse = rope.rope_inverse;
        options.scaling_kind = rope.rope_scaling_kind;
        options.scaling_factor = rope.rope_scaling_factor;
        options.original_max_position_embeddings = rope.rope_original_max_position_embeddings;
        options.attention_factor = rope.rope_attention_factor;
        options.yarn_beta_fast = rope.rope_yarn_beta_fast;
        options.yarn_beta_slow = rope.rope_yarn_beta_slow;
        options.llama3_low_freq_factor = rope.rope_llama3_low_freq_factor;
        options.llama3_high_freq_factor = rope.rope_llama3_high_freq_factor;
        options.long_rope_short_factors = rope.rope_long_rope_short_factors;
        options.long_rope_long_factors = rope.rope_long_rope_long_factors;
        options.output_dtype = rope.output_dtype;
        options.compute_dtype = rope.compute_dtype;
        compiled->tensors.push_back(CompiledInPlaceRopeTensor{
            .input_slot = input.input_slot,
            .logical_dims = reshape.reshape_dims,
            .options = options,
            .dtype = rope.output_dtype.value(),
        });
    }
    return compiled;
}

static void forceAttentionSeqLenLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention sequence-length local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error(std::string("Attention sequence-length local node must be an INPUT for ") + label + ".");
    }

    // Runtime sequence lengths are metadata tensors consumed by cuDNN SDPA, not floating-point expression values.
    // Keep both storage and logical metadata pinned to INT32 so dtype resolution for cloned/specialized backward
    // graphs cannot accidentally inherit the surrounding attention compute dtype.
    input_node.input_tensor_dtype = DataType::INT32;
    input_node.output_dtype = DataType::INT32;
    input_node.compute_dtype = DataType::INT32;
    input_node.backward_output_dtype = DataType::INT32;
    input_node.backward_compute_dtype = DataType::INT32;
}

static void forceAttentionCanonicalRowPartitionLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention row-partition local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT || !input_node.input_tensor_dtype.has_value()) {
        throw std::runtime_error(std::string("Attention row-partition local node must be a typed INPUT for ") + label + ".");
    }
    const DataType dtype = input_node.input_tensor_dtype.value();
    if (!isCanonicalRowPartitionOffsetDataType(dtype)) {
        throw std::runtime_error(std::string("Attention ") + label + " must use canonical UINT32 or UINT64 row-partition offsets.");
    }
    input_node.output_dtype = dtype;
    input_node.compute_dtype = dtype;
    input_node.backward_output_dtype = dtype;
    input_node.backward_compute_dtype = dtype;
}

static void forceAttentionFp8ScalarLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention FP8 scalar local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT) {
        throw std::runtime_error(std::string("Attention FP8 scalar local node must be an INPUT for ") + label + ".");
    }
    input_node.input_tensor_dtype = DataType::FP32;
    input_node.output_dtype = DataType::FP32;
    input_node.compute_dtype = DataType::FP32;
    input_node.backward_output_dtype = DataType::FP32;
    input_node.backward_compute_dtype = DataType::FP32;
}

static void forceAttentionDropoutLocalInputDType(PhysicalExpression& stage_expr, uint32_t local_idx, const char* label) {
    if (local_idx >= stage_expr.nodes.size()) {
        throw std::runtime_error(std::string("Attention dropout local input index out of range for ") + label + ".");
    }
    ExprNode& input_node = stage_expr.nodes.at(local_idx);
    if (input_node.op != ExprOp::INPUT && input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
        throw std::runtime_error(std::string("Attention dropout local node must be an INPUT or TENSOR_RUNTIME_SCALAR for ") + label + ".");
    }

    // cuDNN SDPA Philox dropout seed/offset are scalar INT64 metadata tensors, not floating expression values.
    // Pin local stage metadata so cloned/specialized backward graphs cannot inherit floating attention dtypes.
    if (input_node.op == ExprOp::INPUT) {
        input_node.input_tensor_dtype = DataType::INT64;
    }
    input_node.output_dtype = DataType::INT64;
    input_node.compute_dtype = DataType::INT64;
    input_node.backward_output_dtype = DataType::INT64;
    input_node.backward_compute_dtype = DataType::INT64;
}

static PhysicalExecutionStage buildAttentionStage(const PhysicalExpression& expr,
                                                  uint32_t node_idx,
                                                  uint32_t output_value_id,
                                                  const std::string& output_name,
                                                  const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isAttentionOp(node.op)) {
        throw std::runtime_error("buildAttentionStage called on non-attention node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX) {
        throw std::runtime_error("Attention node missing q/k/v input(s).");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(3 + (node.attention_use_bias ? 1 : 0) + (node.attention_use_padding_mask ? 2 : 0) +
                            (node.attention_use_ragged_offsets ? 2 : 0) + (node.attention_use_paged_kv_cache ? 2 : 0) +
                            (node.attention_dropout_probability > 0.0f ? 2 : 0) + (node.attention_use_fp8_forward_scaling ? 8 : 0));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) -> uint32_t {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Attention input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        if (parent.op == ExprOp::INPUT || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.op == ExprOp::INPUT ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            auto out_it = node_output_value_id.find(parent_idx);
            if (out_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for attention input.");
            }
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Attention parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Attention parent node missing resolved actual input dtype.");
        }

        const bool is_tensor_runtime_scalar = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR;
        stage_expr.inputs.push_back(
            NamedInput{inputNameForSlot(local_slot),
                       local_slot,
                       is_tensor_runtime_scalar ? NamedInput::Kind::TensorRuntimeScalar : NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = is_tensor_runtime_scalar ? ExprOp::TENSOR_RUNTIME_SCALAR : ExprOp::INPUT;
        input_node.input_slot = local_slot;
        if (!is_tensor_runtime_scalar) {
            input_node.input_tensor_dtype = actual_input_dtype.value();
        }
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const uint32_t q_local = bind_parent_to_local_tensor_input(node.lhs, 0);
    const uint32_t k_local = bind_parent_to_local_tensor_input(node.rhs, 1);
    const uint32_t v_local = bind_parent_to_local_tensor_input(node.aux, 2);
    uint32_t next_local_slot = 3;
    uint32_t bias_local = UINT32_MAX;
    if (node.attention_use_bias) {
        if (node.alpha_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using bias but missing bias input.");
        }
        bias_local = bind_parent_to_local_tensor_input(node.alpha_node, next_local_slot++);
    }
    uint32_t q_seq_len_local = UINT32_MAX;
    uint32_t kv_seq_len_local = UINT32_MAX;
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using padding mask but missing q/kv sequence length inputs.");
        }
        q_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_q_node, next_local_slot++);
        kv_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_kv_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, q_seq_len_local, "q_seq_len");
        forceAttentionSeqLenLocalInputDType(stage_expr, kv_seq_len_local, "kv_seq_len");
    }
    uint32_t q_ragged_offset_local = UINT32_MAX;
    uint32_t kv_ragged_offset_local = UINT32_MAX;
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using ragged offsets but missing q/kv ragged offset inputs.");
        }
        q_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_q_node, next_local_slot++);
        kv_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_kv_node, next_local_slot++);
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, q_ragged_offset_local, "q_ragged_offsets");
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, kv_ragged_offset_local, "kv_ragged_offsets");
    }
    uint32_t page_table_k_local = UINT32_MAX;
    uint32_t page_table_v_local = UINT32_MAX;
    if (node.attention_use_paged_kv_cache) {
        if (node.attention_page_table_k_node == UINT32_MAX || node.attention_page_table_v_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using paged KV cache but missing page-table inputs.");
        }
        page_table_k_local = bind_parent_to_local_tensor_input(node.attention_page_table_k_node, next_local_slot++);
        page_table_v_local = bind_parent_to_local_tensor_input(node.attention_page_table_v_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, page_table_k_local, "page_table_k");
        forceAttentionSeqLenLocalInputDType(stage_expr, page_table_v_local, "page_table_v");
    }

    uint32_t dropout_seed_local = UINT32_MAX;
    uint32_t dropout_offset_local = UINT32_MAX;
    if (node.attention_dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using dropout but missing seed/offset inputs.");
        }
        dropout_seed_local = bind_parent_to_local_tensor_input(node.attention_dropout_seed_node, next_local_slot++);
        dropout_offset_local = bind_parent_to_local_tensor_input(node.attention_dropout_offset_node, next_local_slot++);
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_seed_local, "dropout_seed");
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_offset_local, "dropout_offset");
    }

    uint32_t descale_q_local = UINT32_MAX;
    uint32_t descale_k_local = UINT32_MAX;
    uint32_t descale_v_local = UINT32_MAX;
    uint32_t descale_s_local = UINT32_MAX;
    uint32_t scale_s_local = UINT32_MAX;
    uint32_t scale_o_local = UINT32_MAX;
    uint32_t amax_s_local = UINT32_MAX;
    uint32_t amax_o_local = UINT32_MAX;
    if (node.attention_use_fp8_forward_scaling) {
        descale_q_local = bind_parent_to_local_tensor_input(node.attention_descale_q_node, next_local_slot++);
        descale_k_local = bind_parent_to_local_tensor_input(node.attention_descale_k_node, next_local_slot++);
        descale_v_local = bind_parent_to_local_tensor_input(node.attention_descale_v_node, next_local_slot++);
        descale_s_local = bind_parent_to_local_tensor_input(node.attention_descale_s_node, next_local_slot++);
        scale_s_local = bind_parent_to_local_tensor_input(node.attention_scale_s_node, next_local_slot++);
        scale_o_local = bind_parent_to_local_tensor_input(node.attention_scale_o_node, next_local_slot++);
        amax_s_local = bind_parent_to_local_tensor_input(node.attention_amax_s_node, next_local_slot++);
        amax_o_local = bind_parent_to_local_tensor_input(node.attention_amax_o_node, next_local_slot++);
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_q_local, "descale_q");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_k_local, "descale_k");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_v_local, "descale_v");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, descale_s_local, "descale_s");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, scale_s_local, "scale_s");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, scale_o_local, "scale_o");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, amax_s_local, "amax_s");
        forceAttentionFp8ScalarLocalInputDType(stage_expr, amax_o_local, "amax_o");
    }

    ExprNode route = node;
    route.lhs = q_local;
    route.rhs = k_local;
    route.aux = v_local;
    route.alpha_node = bias_local;
    route.beta_node = UINT32_MAX;
    route.attention_seq_len_q_node = q_seq_len_local;
    route.attention_seq_len_kv_node = kv_seq_len_local;
    route.attention_ragged_offset_q_node = q_ragged_offset_local;
    route.attention_ragged_offset_kv_node = kv_ragged_offset_local;
    route.attention_page_table_k_node = page_table_k_local;
    route.attention_page_table_v_node = page_table_v_local;
    route.attention_dropout_seed_node = dropout_seed_local;
    route.attention_dropout_offset_node = dropout_offset_local;
    route.attention_descale_q_node = descale_q_local;
    route.attention_descale_k_node = descale_k_local;
    route.attention_descale_v_node = descale_v_local;
    route.attention_descale_s_node = descale_s_local;
    route.attention_scale_s_node = scale_s_local;
    route.attention_scale_o_node = scale_o_local;
    route.attention_amax_s_node = amax_s_local;
    route.attention_amax_o_node = amax_o_local;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::Attention,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static PhysicalExecutionStage buildRmsNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isRmsNormBackwardOp(node.op)) {
        throw std::runtime_error("buildRmsNormBackwardStage called on non-RMSNorm-backward node.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(node.rms_norm_packed_row_capacity == 0 ? 3u : 4u);
    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };
    auto bind_parent = [&](uint32_t parent_idx, uint32_t local_slot, bool structural_input = false) -> uint32_t {
        if (parent_idx == UINT32_MAX || parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("RMSNorm backward node has invalid parent.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_dtype;
        if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_dtype = parent.input_tensor_dtype;
        } else {
            auto value_it = node_output_value_id.find(parent_idx);
            if (value_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for RMSNorm backward input.");
            }
            input_value_ids.push_back(value_it->second);
            actual_dtype = parent.output_dtype;
        }
        if (!actual_dtype.has_value()) {
            throw std::runtime_error("RMSNorm backward parent is missing resolved dtype.");
        }
        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_dtype;
        input_node.output_dtype = actual_dtype;
        if (structural_input) {
            input_node.compute_dtype = actual_dtype;
            input_node.backward_output_dtype = actual_dtype;
            input_node.backward_compute_dtype = actual_dtype;
        } else {
            input_node.compute_dtype = parent.compute_dtype;
            input_node.backward_output_dtype = parent.backward_output_dtype;
            input_node.backward_compute_dtype = parent.backward_compute_dtype;
        }
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const std::optional<DirectRaggedRuntimeExtent> ragged_extent = directRaggedRuntimeExtent(expr, node.lhs);
    if ((node.rms_norm_packed_row_capacity != 0) != ragged_extent.has_value()) {
        throw std::runtime_error("RMSNorm backward packed-row metadata and direct ragged extent disagree.");
    }

    const uint32_t x_local = bind_parent(ragged_extent.has_value() ? ragged_extent->values_node : node.lhs, 0);
    const uint32_t scale_local = bind_parent(node.rhs, 1);
    const uint32_t dy_local = bind_parent(node.aux, 2);
    if (ragged_extent.has_value()) {
        bind_parent(ragged_extent->offsets_node, 3, true);
    }

    ExprNode route = node;
    route.lhs = x_local;
    route.rhs = scale_local;
    route.aux = dy_local;
    if (ragged_extent.has_value()) {
        route.ragged_runtime_offsets_input_slot = 3;
        route.ragged_runtime_batch_size = ragged_extent->batch_size;
        route.ragged_runtime_max_active_values = ragged_extent->max_active_values;
        route.ragged_runtime_elements_per_value = ragged_extent->elements_per_value;
    } else {
        route.ragged_runtime_offsets_input_slot = UINT32_MAX;
        route.ragged_runtime_batch_size = 0;
        route.ragged_runtime_max_active_values = 0;
        route.ragged_runtime_elements_per_value = 0;
    }
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    const uint32_t route_local_idx = stage_expr.output_node;
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::RmsNormBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name,
                                        .local_node_idx = route_local_idx,
                                        .value_id = output_value_id}},
    };
}

// LN-C2B1: isolate an expression backward route at a physical boundary. The
// three gradient results share x, gamma, dY and the original HOST_EXTENT
// carrier; their distinct runtime value ids remain independent after merging.
static PhysicalExecutionStage buildLayerNormBackwardStage(
    const PhysicalExpression& expr,
    uint32_t node_idx,
    uint32_t output_value_id,
    const std::string& output_name,
    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes.at(node_idx);
    if (!isLayerNormBackwardOp(node.op)) {
        throw std::runtime_error("buildLayerNormBackwardStage received a non-LayerNorm-backward node.");
    }
    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    const std::optional<DirectRaggedRuntimeExtent> extent = directRaggedRuntimeExtent(expr, node.lhs);
    if (extent.has_value() != (node.layer_norm_packed_row_capacity != 0)) {
        throw std::runtime_error("LayerNorm backward packed capacity and direct extent disagree.");
    }
    auto bind_parent = [&](uint32_t parent_idx, uint32_t slot, bool structural = false) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("LayerNorm backward parent index out of range.");
        }
        const ExprNode& parent = expr.nodes[parent_idx];
        uint32_t value_id = UINT32_MAX;
        std::optional<DataType> dtype;
        if (const auto it = node_output_value_id.find(parent_idx); it != node_output_value_id.end()) {
            value_id = it->second;
            dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            value_id = parent.input_slot;
            dtype = parent.input_tensor_dtype;
        }
        if (value_id == UINT32_MAX || !dtype.has_value()) {
            throw std::runtime_error("LayerNorm backward input has no materialized value or resolved dtype.");
        }
        input_value_ids.push_back(value_id);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(slot), slot, NamedInput::Kind::Tensor});
        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = slot;
        input_node.input_tensor_dtype = dtype;
        input_node.output_dtype = dtype;
        input_node.compute_dtype = structural ? dtype : parent.compute_dtype.value_or(dtype.value());
        input_node.backward_output_dtype = dtype;
        input_node.backward_compute_dtype = input_node.compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };
    bind_parent(extent.has_value() ? extent->values_node : node.lhs, 0);
    bind_parent(node.rhs, 1);
    bind_parent(node.aux, 2);
    if (extent.has_value()) bind_parent(extent->offsets_node, 3, true);
    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = 2;
    route.ragged_runtime_offsets_input_slot = extent.has_value() ? 3u : UINT32_MAX;
    route.ragged_runtime_batch_size = extent.has_value() ? extent->batch_size : 0u;
    route.ragged_runtime_max_active_values = extent.has_value() ? extent->max_active_values : 0u;
    route.ragged_runtime_elements_per_value = extent.has_value() ? extent->elements_per_value : 0u;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::LayerNormBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = {CompiledStageOutput{.name = output_name,
                                        .local_node_idx = static_cast<uint32_t>(3u + (extent.has_value() ? 1u : 0u)),
                                        .value_id = output_value_id}},
    };
}

static std::string layerNormBackwardMergeKey(const PhysicalExecutionStage& stage) {
    const ExprNode& node = stage.expr.nodes.at(stage.expr.output_node);
    std::string key = "layernorm_bwd";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    key += ";hidden=" + std::to_string(node.layer_norm_normalized_feature_count);
    key += ";packed=" + std::to_string(node.layer_norm_packed_row_capacity);
    key += ";batch=" + std::to_string(node.ragged_runtime_batch_size);
    key += ";eps=" + formatFloatCanonical(node.layer_norm_epsilon);
    key += ";compute=" + optionalDTypeSignature(node.compute_dtype);
    return key;
}

static void mergeLayerNormBackwardStages(std::vector<PhysicalExecutionStage>& stages) {
    std::unordered_map<std::string, size_t> first_by_key;
    std::vector<PhysicalExecutionStage> merged;
    merged.reserve(stages.size());
    for (PhysicalExecutionStage& stage : stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::LayerNormBackward) {
            merged.push_back(std::move(stage));
            continue;
        }
        const std::string key = layerNormBackwardMergeKey(stage);
        const auto it = first_by_key.find(key);
        if (it == first_by_key.end()) {
            first_by_key.emplace(key, merged.size());
            merged.push_back(std::move(stage));
            continue;
        }
        PhysicalExecutionStage& target = merged.at(it->second);
        if (stage.outputs.size() != 1 || stage.input_value_ids != target.input_value_ids) {
            throw std::runtime_error("LayerNorm backward merge has incompatible input ownership.");
        }
        const uint32_t local_idx = static_cast<uint32_t>(target.expr.nodes.size());
        target.expr.nodes.push_back(stage.expr.nodes.at(stage.expr.output_node));
        CompiledStageOutput output = stage.outputs.front();
        output.local_node_idx = local_idx;
        target.outputs.push_back(std::move(output));
    }
    stages = std::move(merged);
}

static std::string rmsNormBackwardMergeKey(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::RmsNormBackward || stage.expr.output_node >= stage.expr.nodes.size()) {
        throw std::runtime_error("rmsNormBackwardMergeKey expected an RMSNorm-backward stage.");
    }
    const ExprNode& node = stage.expr.nodes.at(stage.expr.output_node);
    std::string key = "rmsnorm_bwd";
    for (uint32_t value_id : stage.input_value_ids) key += ":" + std::to_string(value_id);
    key += ";hidden=" + std::to_string(node.rms_norm_normalized_feature_count);
    key += ";packedRows=" + std::to_string(node.rms_norm_packed_row_capacity);
    key += ";raggedBatch=" + std::to_string(node.ragged_runtime_batch_size);
    key += ";eps=" + formatFloatCanonical(node.rms_norm_epsilon);
    key += ";compute=" + optionalDTypeSignature(node.compute_dtype);
    return key;
}

static void mergeRmsNormBackwardStages(std::vector<PhysicalExecutionStage>& stages) {
    std::unordered_map<std::string, size_t> first_by_key;
    std::vector<PhysicalExecutionStage> merged;
    merged.reserve(stages.size());
    for (PhysicalExecutionStage& stage : stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::RmsNormBackward) {
            merged.push_back(std::move(stage));
            continue;
        }
        const std::string key = rmsNormBackwardMergeKey(stage);
        auto it = first_by_key.find(key);
        if (it == first_by_key.end()) {
            first_by_key.emplace(key, merged.size());
            merged.push_back(std::move(stage));
            continue;
        }
        PhysicalExecutionStage& target = merged.at(it->second);
        if (stage.outputs.size() != 1 || stage.expr.output_node >= stage.expr.nodes.size()) {
            throw std::runtime_error("RMSNorm-backward stage merge expected one source output.");
        }
        ExprNode route = stage.expr.nodes.at(stage.expr.output_node);
        const uint32_t new_local_idx = static_cast<uint32_t>(target.expr.nodes.size());
        target.expr.nodes.push_back(std::move(route));
        CompiledStageOutput output = stage.outputs.front();
        output.local_node_idx = new_local_idx;
        target.outputs.push_back(std::move(output));
    }
    stages = std::move(merged);
}

static PhysicalExecutionStage buildAttentionBackwardStage(const PhysicalExpression& expr,
                                                          uint32_t node_idx,
                                                          uint32_t output_value_id,
                                                          const std::string& output_name,
                                                          const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isAttentionBackwardOp(node.op)) {
        throw std::runtime_error("buildAttentionBackwardStage called on non-attention-backward node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX || node.alpha_node == UINT32_MAX) {
        throw std::runtime_error("Attention-backward node missing q/k/v/dO input(s).");
    }
    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS && !node.attention_use_bias) {
        throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention node.");
    }
    if (node.attention_use_ragged_offsets && node.attention_use_bias && !experimentalCudnnRaggedBiasBackwardProbeEnabled()) {
        throw std::runtime_error(
            "cuDNN primary SDPA backward does not support ragged offsets with additive bias; ragged additive bias is forward-only "
            "until a supported dBias/backward path is implemented. Set THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD=1 "
            "to bypass this guard for cuDNN support-surface probing only.");
    }
    if (node.attention_use_paged_kv_cache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
        throw std::runtime_error(
            "Attention-backward with paged KV cache is not enabled; the paged KV path is inference-only until training semantics are "
            "defined.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(4 + (node.attention_use_bias ? 1 : 0) + (node.attention_use_padding_mask ? 2 : 0) +
                            (node.attention_use_ragged_offsets ? 2 : 0) + (node.attention_use_paged_kv_cache ? 2 : 0) +
                            (node.attention_dropout_probability > 0.0f ? 2 : 0));

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) -> uint32_t {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Attention-backward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        if (parent.op == ExprOp::INPUT || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.op == ExprOp::INPUT ? parent.input_tensor_dtype : parent.output_dtype;
        } else {
            auto out_it = node_output_value_id.find(parent_idx);
            if (out_it == node_output_value_id.end()) {
                throw std::runtime_error("Missing value id for attention-backward input.");
            }
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Attention-backward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Attention-backward parent node missing resolved actual input dtype.");
        }

        const bool is_tensor_runtime_scalar = parent.op == ExprOp::TENSOR_RUNTIME_SCALAR;
        stage_expr.inputs.push_back(
            NamedInput{inputNameForSlot(local_slot),
                       local_slot,
                       is_tensor_runtime_scalar ? NamedInput::Kind::TensorRuntimeScalar : NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = is_tensor_runtime_scalar ? ExprOp::TENSOR_RUNTIME_SCALAR : ExprOp::INPUT;
        input_node.input_slot = local_slot;
        if (!is_tensor_runtime_scalar) {
            input_node.input_tensor_dtype = actual_input_dtype.value();
        }
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
        return static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    };

    const uint32_t q_local = bind_parent_to_local_tensor_input(node.lhs, 0);
    const uint32_t k_local = bind_parent_to_local_tensor_input(node.rhs, 1);
    const uint32_t v_local = bind_parent_to_local_tensor_input(node.aux, 2);
    const uint32_t dO_local = bind_parent_to_local_tensor_input(node.alpha_node, 3);
    uint32_t next_local_slot = 4;
    uint32_t bias_local = UINT32_MAX;
    if (node.attention_use_bias) {
        if (node.beta_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using bias but missing bias input.");
        }
        bias_local = bind_parent_to_local_tensor_input(node.beta_node, next_local_slot++);
    }
    uint32_t q_seq_len_local = UINT32_MAX;
    uint32_t kv_seq_len_local = UINT32_MAX;
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using padding mask but missing q/kv sequence length inputs.");
        }
        q_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_q_node, next_local_slot++);
        kv_seq_len_local = bind_parent_to_local_tensor_input(node.attention_seq_len_kv_node, next_local_slot++);
        forceAttentionSeqLenLocalInputDType(stage_expr, q_seq_len_local, "q_seq_len");
        forceAttentionSeqLenLocalInputDType(stage_expr, kv_seq_len_local, "kv_seq_len");
    }
    uint32_t q_ragged_offset_local = UINT32_MAX;
    uint32_t kv_ragged_offset_local = UINT32_MAX;
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using ragged offsets but missing q/kv ragged offset inputs.");
        }
        q_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_q_node, next_local_slot++);
        kv_ragged_offset_local = bind_parent_to_local_tensor_input(node.attention_ragged_offset_kv_node, next_local_slot++);
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, q_ragged_offset_local, "q_ragged_offsets");
        forceAttentionCanonicalRowPartitionLocalInputDType(stage_expr, kv_ragged_offset_local, "kv_ragged_offsets");
    }

    uint32_t dropout_seed_local = UINT32_MAX;
    uint32_t dropout_offset_local = UINT32_MAX;
    if (node.attention_dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using dropout but missing seed/offset inputs.");
        }
        dropout_seed_local = bind_parent_to_local_tensor_input(node.attention_dropout_seed_node, next_local_slot++);
        dropout_offset_local = bind_parent_to_local_tensor_input(node.attention_dropout_offset_node, next_local_slot++);
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_seed_local, "dropout_seed");
        forceAttentionDropoutLocalInputDType(stage_expr, dropout_offset_local, "dropout_offset");
    }

    ExprNode route = node;
    route.lhs = q_local;
    route.rhs = k_local;
    route.aux = v_local;
    route.alpha_node = dO_local;
    route.beta_node = bias_local;
    if (route.op == ExprOp::ATTENTION_BACKWARD_BIAS) {
        // cuDNN writes dBias in the same native dtype as the Q path for Thor's attention stages.
        // Keep the stage output dtype pinned to the local Q dtype even when the original additive-bias
        // tensor is FP32, so merged backward stages do not hand an FP32 output tensor to cuDNN.
        route.output_dtype = stage_expr.nodes.at(q_local).output_dtype;
    }
    route.attention_seq_len_q_node = q_seq_len_local;
    route.attention_seq_len_kv_node = kv_seq_len_local;
    route.attention_ragged_offset_q_node = q_ragged_offset_local;
    route.attention_ragged_offset_kv_node = kv_ragged_offset_local;
    route.attention_dropout_seed_node = dropout_seed_local;
    route.attention_dropout_offset_node = dropout_offset_local;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::AttentionBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static std::string attentionBackwardMergeKey(const PhysicalExecutionStage& stage) {
    if (stage.kind != PhysicalExecutionStage::Kind::AttentionBackward || stage.expr.output_node >= stage.expr.nodes.size()) {
        throw std::runtime_error("attentionBackwardMergeKey expected an attention-backward stage.");
    }
    const ExprNode& node = stage.expr.nodes[stage.expr.output_node];
    std::string key = "attn_bwd";
    for (uint32_t value_id : stage.input_value_ids) {
        key += ":" + std::to_string(value_id);
    }
    key += ";qL=" + std::to_string(static_cast<int>(node.attention_q_layout));
    key += ";kL=" + std::to_string(static_cast<int>(node.attention_k_layout));
    key += ";vL=" + std::to_string(static_cast<int>(node.attention_v_layout));
    key += ";oL=" + std::to_string(static_cast<int>(node.attention_o_layout));
    key += ";mask=" + std::to_string(static_cast<int>(node.attention_mask_kind));
    key += ";left=" + std::to_string(node.attention_diagonal_left_bound);
    key += ";right=" + std::to_string(node.attention_diagonal_right_bound);
    key += ";hasScale=" + std::to_string(node.attention_has_scale ? 1 : 0);
    key += ";scale=" + formatFloatCanonical(node.attention_scale);
    key += ";alibi=" + std::to_string(node.attention_use_alibi_mask ? 1 : 0);
    key += ";bias=" + std::to_string(node.attention_use_bias ? 1 : 0);
    key += ";padding=" + std::to_string(node.attention_use_padding_mask ? 1 : 0);
    key += ";ragged=" + std::to_string(node.attention_use_ragged_offsets ? 1 : 0);
    key += ";paged=" + std::to_string(node.attention_use_paged_kv_cache ? 1 : 0);
    key += ";pagedMax=" + std::to_string(node.attention_paged_kv_max_sequence_length);
    key += ";dropout=" + formatFloatCanonical(node.attention_dropout_probability);
    key += ";compute=" + optionalDTypeSignature(node.compute_dtype);
    return key;
}

static void mergeAttentionBackwardStages(std::vector<PhysicalExecutionStage>& stages) {
    std::unordered_map<std::string, size_t> first_by_key;
    std::vector<PhysicalExecutionStage> merged;
    merged.reserve(stages.size());

    for (PhysicalExecutionStage& stage : stages) {
        if (stage.kind != PhysicalExecutionStage::Kind::AttentionBackward) {
            merged.push_back(std::move(stage));
            continue;
        }

        const std::string key = attentionBackwardMergeKey(stage);
        auto it = first_by_key.find(key);
        if (it == first_by_key.end()) {
            first_by_key.emplace(key, merged.size());
            merged.push_back(std::move(stage));
            continue;
        }

        PhysicalExecutionStage& target = merged.at(it->second);
        if (stage.outputs.size() != 1 || stage.expr.output_node >= stage.expr.nodes.size()) {
            throw std::runtime_error("Attention-backward stage merge expected one source output.");
        }
        ExprNode route = stage.expr.nodes.at(stage.expr.output_node);
        const uint32_t new_local_idx = static_cast<uint32_t>(target.expr.nodes.size());
        target.expr.nodes.push_back(std::move(route));
        CompiledStageOutput out = stage.outputs.front();
        out.local_node_idx = new_local_idx;
        target.outputs.push_back(std::move(out));
    }

    stages = std::move(merged);
}

static PhysicalExecutionStage buildConvolutionStage(const PhysicalExpression& expr,
                                                    uint32_t node_idx,
                                                    uint32_t output_value_id,
                                                    const std::string& output_name,
                                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isConvolutionOp(node.op)) {
        throw std::runtime_error("buildConvolutionStage called on non-convolution node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("Convolution node missing required inputs.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2u);

    auto inputNameForSlot = [](uint32_t slot) { return std::string("__arg") + std::to_string(slot); };

    auto bind_parent_to_local_tensor_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("Convolution input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for convolution input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("Convolution parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("Convolution parent node missing resolved actual input dtype.");
        }

        stage_expr.inputs.push_back(NamedInput{inputNameForSlot(local_slot), local_slot, NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_tensor_input(node.lhs, static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t lhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);
    bind_parent_to_local_tensor_input(node.rhs, static_cast<uint32_t>(stage_expr.inputs.size()));
    const uint32_t rhs_local = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    ExprNode route = node;
    route.lhs = lhs_local;
    route.rhs = rhs_local;
    route.aux = UINT32_MAX;
    route.alpha_node = UINT32_MAX;
    route.beta_node = UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = static_cast<uint32_t>(stage_expr.nodes.size() - 1);

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(
        CompiledStageOutput{.name = output_name, .local_node_idx = stage_expr.output_node, .value_id = output_value_id});

    return PhysicalExecutionStage{.kind = PhysicalExecutionStage::Kind::Convolution,
                                  .expr = std::move(stage_expr),
                                  .input_value_ids = std::move(input_value_ids),
                                  .outputs = std::move(stage_outputs)};
}

static PhysicalExecutionStage buildConvolutionBackwardStage(const PhysicalExpression& expr,
                                                            uint32_t node_idx,
                                                            uint32_t output_value_id,
                                                            const std::string& output_name,
                                                            const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isConvolutionBackwardOp(node.op)) {
        throw std::runtime_error("buildConvolutionBackwardStage called on unsupported node.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX) {
        throw std::runtime_error("ConvolutionBackward node missing lhs or rhs input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ConvolutionBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ConvolutionBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ConvolutionBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ConvolutionBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = 2,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ConvolutionBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static PhysicalExecutionStage buildReduceMinMaxBackwardStage(const PhysicalExpression& expr,
                                                             uint32_t node_idx,
                                                             uint32_t output_value_id,
                                                             const std::string& output_name,
                                                             const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isReduceMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("buildReduceMinMaxBackwardStage called on unsupported node.");
    }
    const bool segmented =
        node.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD;
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ReduceMinMaxBackward node missing input, grad, or offsets input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    if (segmented) {
        stage_expr.inputs.push_back(NamedInput{"__arg2", 2});
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(segmented ? 3 : 2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ReduceMinMaxBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ReduceMinMaxBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ReduceMinMaxBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ReduceMinMaxBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);
    if (segmented) {
        bind_parent_to_local_input(node.aux, 2);
    }

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = segmented ? 2 : UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    const uint32_t output_node = segmented ? 3 : 2;
    stage_expr.output_node = output_node;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ReduceMinMaxBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

static PhysicalExecutionStage buildScanMinMaxBackwardStage(const PhysicalExpression& expr,
                                                           uint32_t node_idx,
                                                           uint32_t output_value_id,
                                                           const std::string& output_name,
                                                           const std::unordered_map<uint32_t, uint32_t>& node_output_value_id) {
    const ExprNode& node = expr.nodes[node_idx];
    if (!isScanMinMaxBackwardOp(node.op)) {
        throw std::runtime_error("buildScanMinMaxBackwardStage called on unsupported node.");
    }
    const bool segmented = node.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || node.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD;
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || (segmented && node.aux == UINT32_MAX)) {
        throw std::runtime_error("ScanMinMaxBackward node missing input, grad, or offsets input.");
    }

    PhysicalExpression stage_expr;
    stage_expr.inputs.push_back(NamedInput{"__arg0", 0});
    stage_expr.inputs.push_back(NamedInput{"__arg1", 1});
    if (segmented) {
        stage_expr.inputs.push_back(NamedInput{"__arg2", 2});
    }

    std::vector<uint32_t> input_value_ids;
    input_value_ids.reserve(segmented ? 3 : 2);

    auto bind_parent_to_local_input = [&](uint32_t parent_idx, uint32_t local_slot) {
        if (parent_idx >= expr.nodes.size()) {
            throw std::runtime_error("ScanMinMaxBackward input node index out of range.");
        }

        const ExprNode& parent = expr.nodes[parent_idx];
        std::optional<DataType> actual_input_dtype = std::nullopt;

        auto out_it = node_output_value_id.find(parent_idx);
        if (out_it != node_output_value_id.end()) {
            input_value_ids.push_back(out_it->second);
            actual_input_dtype = parent.output_dtype;
        } else if (parent.op == ExprOp::INPUT) {
            input_value_ids.push_back(parent.input_slot);
            actual_input_dtype = parent.input_tensor_dtype;
        } else {
            throw std::runtime_error("Missing value id for ScanMinMaxBackward input.");
        }

        if (!parent.output_dtype.has_value()) {
            throw std::runtime_error("ScanMinMaxBackward parent node missing resolved output_dtype.");
        }
        if (!actual_input_dtype.has_value()) {
            throw std::runtime_error("ScanMinMaxBackward parent node missing resolved actual input dtype.");
        }

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = local_slot;
        input_node.input_tensor_dtype = actual_input_dtype.value();
        input_node.output_dtype = parent.output_dtype;
        input_node.compute_dtype = parent.compute_dtype;
        input_node.backward_output_dtype = parent.backward_output_dtype;
        input_node.backward_compute_dtype = parent.backward_compute_dtype;
        stage_expr.nodes.push_back(std::move(input_node));
    };

    bind_parent_to_local_input(node.lhs, 0);
    bind_parent_to_local_input(node.rhs, 1);
    if (segmented) {
        bind_parent_to_local_input(node.aux, 2);
    }

    ExprNode route = node;
    route.lhs = 0;
    route.rhs = 1;
    route.aux = segmented ? 2 : UINT32_MAX;
    stage_expr.nodes.push_back(std::move(route));
    stage_expr.output_node = segmented ? 3 : 2;

    std::vector<CompiledStageOutput> stage_outputs;
    stage_outputs.push_back(CompiledStageOutput{
        .name = output_name,
        .local_node_idx = stage_expr.output_node,
        .value_id = output_value_id,
    });

    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::ScanMinMaxBackward,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}

struct PlannedExecution {
    std::vector<PhysicalExecutionStage> stages;
    std::vector<CompiledStageOutput> final_outputs;
    std::vector<CompiledValueAlias> value_aliases;
};

static bool regionContainsShapeOnlyOp(const PhysicalExpression& expr, const std::unordered_set<uint32_t>& region_nodes) {
    for (uint32_t node_idx : region_nodes) {
        if (node_idx >= expr.nodes.size()) {
            throw std::runtime_error("regionContainsShapeOnlyOp node index out of range.");
        }
        const ExprNode& node = expr.nodes[node_idx];
        if (node.op == ExprOp::RESHAPE || node.op == ExprOp::STRIDED_VIEW || node.op == ExprOp::UNSQUEEZE || node.op == ExprOp::SQUEEZE) {
            return true;
        }
    }
    return false;
}

static bool regionSupportsTiledTransposeMaterialization(const PhysicalExpression& expr, const std::unordered_set<uint32_t>& region_nodes) {
    if (region_nodes.empty()) {
        return false;
    }
    if (regionContainsShapeOnlyOp(expr, region_nodes)) {
        return false;
    }
    // Dropout's mask follows each element's index (DropOutMask.h), which the tiled transpose emitter does not carry;
    // such a region materializes in its own layout and is transposed after.
    for (uint32_t node_idx : region_nodes) {
        if (node_idx < expr.nodes.size() && expr.nodes[node_idx].op == ExprOp::DROPOUT) {
            return false;
        }
    }

    // The tiled transpose materializer evaluates the fused expression in the
    // producer's logical row-major index space and only changes the final store
    // pattern.  That is valid for ordinary flat elementwise regions with any
    // number of same-shaped tensor inputs: all tensor operands are still read at
    // the same logical flat index, and the computed scalar is staged through the
    // padded shared-memory tile before being written transposed.
    //
    // Broadcast / mixed-shape fused regions are accepted here too.  At stamp
    // time they are compiled through the specialized broadcast emitter, which
    // uses the pre-transpose logical output index space for input-offset math
    // and still stores through the tiled transposed materializer.
    return true;
}

static bool isStorageAliasOp(ExprOp op) { return op == ExprOp::RESHAPE || op == ExprOp::STRIDED_VIEW; }

static bool isHostExtentMetadataAlias(const ExprNode& node) {
    return node.op == ExprOp::RAGGED_VALUEWISE_EXTENT &&
           node.ragged_runtime_extent_source == RaggedRuntimeExtentSource::HOST_EXTENT;
}

// An extent marker that needs no launch: HOST_EXTENT ones, and a DEVICE_OFFSETS one directly over a ragged direct
// Conv1D's output or input gradient. Those stages write the active values of their packed output and nothing past them,
// which is all the marker's identity kernel would copy, so the marker reuses the stage's output.
// Likewise a DEVICE_OFFSETS marker directly over a packed-row matmul whose output rows are its packed rows (those of
// A): the marker's kernel would copy the active rows the matmul has just written. The matmul also writes zero rows up
// to its bucket, as it does behind a HOST_EXTENT marker; what lies past the active values is undefined either way.
// Only a marker that is itself a stage boundary is asked: one with valuewise work fused onto it runs in that kernel.
static bool isExtentMetadataAlias(const PhysicalExpression& expr, const ExprNode& node) {
    if (isHostExtentMetadataAlias(node)) {
        return true;
    }
    if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT || node.ragged_runtime_extent_source != RaggedRuntimeExtentSource::DEVICE_OFFSETS ||
        node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        return false;
    }
    const ExprNode& values = expr.nodes[node.lhs];
    if (values.op == ExprOp::DIRECT_CONV1D || values.op == ExprOp::DIRECT_CONV1D_BACKWARD_X) {
        return true;
    }
    const bool same_dtype = !node.output_dtype.has_value() || !values.output_dtype.has_value() ||
                            node.output_dtype.value() == values.output_dtype.value();
    return isMatmulOp(values.op) && values.matmul_packed_row_binding == MatmulPackedRowBinding::RowsA && !values.transpose_lhs &&
           values.matmul_packed_row_capacity != 0 && values.matmul_packed_row_capacity == node.ragged_runtime_max_active_values &&
           same_dtype;
}

static bool reshapeAliasPreservesDType(const PhysicalExpression& expr, uint32_t reshape_idx) {
    if (reshape_idx >= expr.nodes.size()) {
        throw std::runtime_error("reshapeAliasPreservesDType node index out of range.");
    }
    const ExprNode& reshape_node = expr.nodes[reshape_idx];
    if (!isStorageAliasOp(reshape_node.op)) {
        return false;
    }
    if (reshape_node.lhs == UINT32_MAX || reshape_node.lhs >= expr.nodes.size()) {
        throw std::runtime_error("Storage alias node is missing a valid source while checking dtype preservation.");
    }
    if (!reshape_node.output_dtype.has_value()) {
        throw std::runtime_error("Storage alias node missing resolved output dtype.");
    }
    const ExprNode& source_node = expr.nodes[reshape_node.lhs];
    if (!source_node.output_dtype.has_value()) {
        throw std::runtime_error("Storage alias source node missing resolved output dtype.");
    }
    return reshape_node.output_dtype.value() == source_node.output_dtype.value();
}

static bool isMatmulBiasGradientReduction(const PhysicalExpression& expr, uint32_t node_idx, uint32_t& matmul_idx) {
    if (node_idx >= expr.nodes.size()) {
        return false;
    }
    const ExprNode& node = expr.nodes.at(node_idx);
    if (node.op != ExprOp::REDUCE_SUM || node.lhs == UINT32_MAX || node.lhs >= expr.nodes.size()) {
        return false;
    }
    if (node.reduction_axes.size() != 1 || node.reduction_axes[0] != 0 || node.squeeze_axes.size() != 1 || node.squeeze_axes[0] != 0) {
        return false;
    }
    const ExprNode& source = expr.nodes.at(node.lhs);
    if (!isMatmulOp(source.op) || source.matmul_backward_epilogue == MatmulBackwardEpilogue::Default) {
        return false;
    }
    matmul_idx = node.lhs;
    return true;
}

static std::vector<uint32_t> computeNodeUseCounts(const PhysicalExpression& expr) {
    std::vector<uint32_t> use_counts(expr.nodes.size(), 0);
    auto bump = [&](uint32_t idx) {
        if (idx != UINT32_MAX && idx < use_counts.size()) {
            ++use_counts[idx];
        }
    };
    for (const ExprNode& node : expr.nodes) {
        if (!Expression::isLeafOp(node.op)) {
            bump(node.lhs);
        }
        if (Expression::isBinaryOp(node.op)) {
            bump(node.rhs);
        }
        if (node.op == ExprOp::WHERE || node.op == ExprOp::DROPOUT) {
            bump(node.rhs);
            bump(node.aux);
        }
        if (node.op == ExprOp::RAGGED_CONV1D_CAUSAL || node.op == ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_DATA ||
            node.op == ExprOp::RAGGED_CONV1D_CAUSAL_BACKWARD_FILTER || node.op == ExprOp::DIRECT_CONV1D ||
            isDirectConv1dBackwardOp(node.op)) {
            bump(node.rhs);
            bump(node.aux);
        }
        if (node.op == ExprOp::GEMM || node.op == ExprOp::ATTENTION_BACKWARD_Q || node.op == ExprOp::ATTENTION_BACKWARD_K ||
            node.op == ExprOp::ATTENTION_BACKWARD_V || node.op == ExprOp::ATTENTION_BACKWARD_BIAS) {
            bump(node.aux);
        }
        if (node.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            for (uint32_t input_node : node.cuda_kernel_input_nodes) {
                bump(input_node);
            }
        }
        bump(node.alpha_node);
        bump(node.beta_node);
        bump(node.matmul_epilogue_aux);
        bump(node.rope_effective_sequence_length_node);
        bump(node.rope_position_ids_node);
        bump(node.attention_seq_len_q_node);
        bump(node.attention_seq_len_kv_node);
        bump(node.attention_ragged_offset_q_node);
        bump(node.attention_ragged_offset_kv_node);
        bump(node.attention_page_table_k_node);
        bump(node.attention_page_table_v_node);
        bump(node.attention_dropout_seed_node);
        bump(node.attention_dropout_offset_node);
    }
    return use_counts;
}

struct InPlaceRopeMaterializationCandidate {
    uint32_t rope_root = UINT32_MAX;
    uint32_t source_node = UINT32_MAX;
    std::vector<uint64_t> logical_dims;
};

static std::optional<InPlaceRopeMaterializationCandidate> classifySplitProjectionInPlaceRopeCandidate(
    const PhysicalExpression& expr, uint32_t rope_root, const std::vector<uint32_t>& node_use_counts) {
    if (rope_root >= expr.nodes.size()) {
        return std::nullopt;
    }
    const ExprNode& rope = expr.nodes.at(rope_root);
    if (rope.op != ExprOp::ROPE || rope.lhs == UINT32_MAX || rope.lhs >= expr.nodes.size()) {
        return std::nullopt;
    }
    if (!rope.rope_allow_in_place_materialization || rope.rope_effective_sequence_length_node != UINT32_MAX ||
        rope.rope_position_ids_node != UINT32_MAX) {
        return std::nullopt;
    }
    if (!rope.output_dtype.has_value()) {
        return std::nullopt;
    }
    const ExprNode& reshape = expr.nodes.at(rope.lhs);
    if (reshape.op != ExprOp::RESHAPE || reshape.lhs == UINT32_MAX || reshape.lhs >= expr.nodes.size()) {
        return std::nullopt;
    }
    if (!reshapeAliasPreservesDType(expr, rope.lhs) || reshape.reshape_dims.size() != 4) {
        return std::nullopt;
    }
    if (node_use_counts.at(rope.lhs) != 1) {
        return std::nullopt;
    }
    const ExprNode& source = expr.nodes.at(reshape.lhs);
    if (!isMatmulOp(source.op) || !source.output_dtype.has_value() || source.output_dtype.value() != rope.output_dtype.value()) {
        return std::nullopt;
    }
    // This optimization mutates the projection output in-place. Only use it for private split-Q/K projection
    // materializations whose dense reshape is the sole consumer. Bias/GEMM projections and strided views intentionally
    // fall back to the normal out-of-place grouped RoPE path.
    if (source.op != ExprOp::MATMUL || node_use_counts.at(reshape.lhs) != 1) {
        return std::nullopt;
    }
    return InPlaceRopeMaterializationCandidate{.rope_root = rope_root, .source_node = reshape.lhs, .logical_dims = reshape.reshape_dims};
}

static bool sameRopeOptionsForInPlaceGrouping(const PhysicalExpression& expr,
                                              const std::vector<InPlaceRopeMaterializationCandidate>& candidates) {
    if (candidates.empty()) {
        return false;
    }
    const ExprNode& first = expr.nodes.at(candidates.front().rope_root);
    for (const InPlaceRopeMaterializationCandidate& candidate : candidates) {
        const ExprNode& node = expr.nodes.at(candidate.rope_root);
        if (node.rope_sequence_axis != first.rope_sequence_axis || node.rope_head_dim_axis != first.rope_head_dim_axis ||
            node.rope_rotary_dim != first.rope_rotary_dim || node.rope_base != first.rope_base ||
            node.rope_position_offset != first.rope_position_offset || node.rope_interleaved != first.rope_interleaved ||
            node.rope_inverse != first.rope_inverse || node.rope_scaling_kind != first.rope_scaling_kind ||
            node.rope_scaling_factor != first.rope_scaling_factor ||
            node.rope_original_max_position_embeddings != first.rope_original_max_position_embeddings ||
            node.rope_attention_factor != first.rope_attention_factor || node.rope_yarn_beta_fast != first.rope_yarn_beta_fast ||
            node.rope_yarn_beta_slow != first.rope_yarn_beta_slow ||
            node.rope_llama3_low_freq_factor != first.rope_llama3_low_freq_factor ||
            node.rope_llama3_high_freq_factor != first.rope_llama3_high_freq_factor ||
            node.rope_long_rope_short_factors != first.rope_long_rope_short_factors ||
            node.rope_long_rope_long_factors != first.rope_long_rope_long_factors ||
            node.rope_allow_in_place_materialization != first.rope_allow_in_place_materialization) {
            return false;
        }
    }
    return true;
}

static PhysicalExecutionStage buildInPlaceRopeStage(const PhysicalExpression& expr,
                                                    const std::vector<InPlaceRopeMaterializationCandidate>& candidates,
                                                    const std::unordered_map<uint32_t, uint32_t>& node_output_value_id,
                                                    const std::unordered_map<uint32_t, uint32_t>& rope_output_value_ids) {
    if (candidates.empty()) {
        throw std::runtime_error("buildInPlaceRopeStage requires at least one candidate.");
    }

    PhysicalExpression stage_expr;
    std::vector<uint32_t> input_value_ids;
    std::vector<CompiledStageOutput> stage_outputs;
    input_value_ids.reserve(candidates.size());
    stage_outputs.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {
        const InPlaceRopeMaterializationCandidate& candidate = candidates[i];
        auto value_it = node_output_value_id.find(candidate.source_node);
        if (value_it == node_output_value_id.end()) {
            throw std::runtime_error("In-place RoPE candidate source has not been materialized.");
        }
        input_value_ids.push_back(value_it->second);

        const ExprNode& source = expr.nodes.at(candidate.source_node);
        stage_expr.inputs.push_back(NamedInput{"__arg" + std::to_string(i), static_cast<uint32_t>(i), NamedInput::Kind::Tensor});

        ExprNode input_node;
        input_node.op = ExprOp::INPUT;
        input_node.input_slot = static_cast<uint32_t>(i);
        input_node.input_tensor_dtype = source.output_dtype;
        input_node.output_dtype = source.output_dtype;
        input_node.compute_dtype = source.compute_dtype;
        const uint32_t input_local = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(input_node));

        ExprNode reshape_node;
        reshape_node.op = ExprOp::RESHAPE;
        reshape_node.lhs = input_local;
        reshape_node.reshape_dims = candidate.logical_dims;
        reshape_node.output_dtype = source.output_dtype;
        reshape_node.compute_dtype = source.compute_dtype;
        const uint32_t reshape_local = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(reshape_node));

        ExprNode rope_node = expr.nodes.at(candidate.rope_root);
        rope_node.lhs = reshape_local;
        const uint32_t rope_local = static_cast<uint32_t>(stage_expr.nodes.size());
        stage_expr.nodes.push_back(std::move(rope_node));

        auto out_it = rope_output_value_ids.find(candidate.rope_root);
        if (out_it == rope_output_value_ids.end()) {
            throw std::runtime_error("In-place RoPE candidate missing output value id.");
        }
        stage_outputs.push_back(CompiledStageOutput{.name = "", .local_node_idx = rope_local, .value_id = out_it->second});
    }

    stage_expr.output_node = stage_outputs.front().local_node_idx;
    return PhysicalExecutionStage{
        .kind = PhysicalExecutionStage::Kind::InPlaceRope,
        .expr = std::move(stage_expr),
        .input_value_ids = std::move(input_value_ids),
        .outputs = std::move(stage_outputs),
    };
}


static void lowerOutputStorageDTypes(PhysicalExpression& expr, std::vector<NamedOutput>& outputs) {
    std::map<std::pair<uint32_t, DataType>, uint32_t> lowered_casts;

    for (NamedOutput& output : outputs) {
        if (!output.materialization.storage_dtype.has_value()) {
            continue;
        }
        if (output.node_idx >= expr.nodes.size()) {
            throw std::runtime_error("PhysicalOutputs contains output node_idx out of range.");
        }

        const DataType requested_dtype = output.materialization.storage_dtype.value();
        const std::optional<DataType> actual_dtype = materializedValueStorageDType(expr, output.node_idx);
        if (!actual_dtype.has_value()) {
            throw std::runtime_error("Named output storage dtype lowering requires resolved producer dtype metadata.");
        }
        if (actual_dtype.value() == requested_dtype) {
            continue;
        }

        const auto key = std::make_pair(output.node_idx, requested_dtype);
        auto existing = lowered_casts.find(key);
        if (existing != lowered_casts.end()) {
            output.node_idx = existing->second;
            continue;
        }

        ExprNode cast_node{};
        cast_node.op = ExprOp::CAST;
        cast_node.lhs = output.node_idx;
        cast_node.output_dtype = requested_dtype;
        cast_node.compute_dtype = requested_dtype;
        cast_node.backward_output_dtype = requested_dtype;
        cast_node.backward_compute_dtype = requested_dtype;
#ifdef THOR_DEBUG
        // Output-materialization casts are compiler-inserted wrappers around an
        // existing logical value. Preserve that value's provenance so BR0 does
        // not relabel a backward/replay terminal cast as ordinary forward work.
        cast_node.execution_provenance = expr.nodes.at(output.node_idx).execution_provenance;
#endif
        const uint32_t cast_idx = static_cast<uint32_t>(expr.nodes.size());
        expr.nodes.push_back(std::move(cast_node));
        lowered_casts.emplace(key, cast_idx);
        output.node_idx = cast_idx;
    }
}

static PlannedExecution planExecution(const PhysicalOutputs& outputs) {
    if (!outputs.expr) {
        throw std::runtime_error("Cannot split null PhysicalOutputs expression.");
    }
    if (outputs.outputs.empty()) {
        throw std::runtime_error("Cannot split empty PhysicalOutputs.");
    }

    PhysicalExpression expr = *outputs.expr;
    std::vector<NamedOutput> requested_outputs = outputs.outputs;
    if (expr.nodes.empty()) {
        throw std::runtime_error("Cannot split empty PhysicalExpression.");
    }

    for (const NamedOutput& output : requested_outputs) {
        if (output.node_idx >= expr.nodes.size()) {
            throw std::runtime_error("PhysicalOutputs contains output node_idx out of range.");
        }
    }
    lowerOutputStorageDTypes(expr, requested_outputs);
    validateRaggedRuntimeExtentConsumers(expr);

    const std::vector<uint32_t> node_use_counts = computeNodeUseCounts(expr);

    // Authoritative planner runtime-value identity: one mapping per physical node.
    // Equal structure does not permit two different node ids to share a value id.
    std::unordered_map<uint32_t, uint32_t> node_output_value_id;

    struct TerminalRaggedExtentKey {
        uint32_t partition_input_slot = UINT32_MAX;
        RaggedRuntimeExtentSource source = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
        uint64_t batch_size = 0;
        uint64_t max_active_values = 0;
        uint64_t elements_per_value = 0;

        [[nodiscard]] bool operator==(const TerminalRaggedExtentKey& other) const {
            return partition_input_slot == other.partition_input_slot && source == other.source &&
                   batch_size == other.batch_size && max_active_values == other.max_active_values &&
                   elements_per_value == other.elements_per_value;
        }

        [[nodiscard]] bool operator<(const TerminalRaggedExtentKey& other) const {
            if (partition_input_slot != other.partition_input_slot) return partition_input_slot < other.partition_input_slot;
            if (source != other.source) return source < other.source;
            if (batch_size != other.batch_size) return batch_size < other.batch_size;
            if (max_active_values != other.max_active_values) return max_active_values < other.max_active_values;
            return elements_per_value < other.elements_per_value;
        }
    };

    // This signature is launch-domain compatibility metadata only. It may decide
    // whether distinct outputs can share one fused execution stage, but it never
    // defines authored/runtime value identity.
    using TerminalRaggedExtentSignature = std::set<TerminalRaggedExtentKey>;

    auto terminalRaggedExtentSignature = [&](const std::unordered_set<uint32_t>& region) {
        TerminalRaggedExtentSignature signature;
        for (uint32_t node_idx : region) {
            if (node_idx >= expr.nodes.size()) {
                throw std::runtime_error("Terminal ragged-extent region contains an out-of-range node.");
            }
            const ExprNode& node = expr.nodes[node_idx];
            if (node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
                continue;
            }
            if (node.rhs == UINT32_MAX || node.rhs >= expr.nodes.size()) {
                throw std::runtime_error("Terminal ragged runtime extent is missing its partition input.");
            }
            const ExprNode& partition = expr.nodes[node.rhs];
            if (partition.op != ExprOp::INPUT) {
                throw std::runtime_error("Terminal ragged runtime extent partition carrier must be a direct input.");
            }
            signature.insert(TerminalRaggedExtentKey{
                .partition_input_slot = partition.input_slot,
                .source = node.ragged_runtime_extent_source,
                .batch_size = node.ragged_runtime_batch_size,
                .max_active_values = node.ragged_runtime_max_active_values,
                .elements_per_value = node.ragged_runtime_elements_per_value,
            });
        }
        return signature;
    };

    auto terminalRaggedExtentsCompatible = [](const TerminalRaggedExtentSignature& lhs,
                                              const TerminalRaggedExtentSignature& rhs) {
        // A terminal fused group has one launch domain.  Do not treat the absence
        // of a root-level ragged marker as a wildcard: pointwise wrappers around a
        // ragged value can hide the marker below the terminal root.  Merging such a
        // region with a different row width is exactly how two otherwise-valid
        // terminal gradients can become one invalid mixed-width fused kernel.
        return lhs == rhs;
    };

    struct TerminalFusedGroup {
        std::unordered_set<uint32_t> region_nodes;
        std::unordered_set<uint32_t> dependency_value_ids;
        std::vector<RequestedStageOutput> outputs;
        TerminalRaggedExtentSignature ragged_extent_signature;
        bool emitted = false;
    };

    std::vector<std::optional<TerminalFusedGroup>> terminal_groups;
    // Exact pending-root scheduling is keyed only by physical node identity.
    // Group membership is an execution optimization and does not alias value ids.
    std::map<uint32_t, size_t> pending_terminal_root_to_group;

    PlannedExecution planned;
    uint32_t next_value_id = expr.numInputs();

    std::unordered_map<uint32_t, std::string> final_output_name_by_node;
    for (const NamedOutput& output : requested_outputs) {
        final_output_name_by_node.emplace(output.node_idx, output.name);
    }

    std::unordered_map<uint32_t, std::vector<PendingMatmulBgradOutput>> pending_matmul_bgrad_outputs;
    for (const NamedOutput& output : requested_outputs) {
        uint32_t matmul_idx = UINT32_MAX;
        if (isMatmulBiasGradientReduction(expr, output.node_idx, matmul_idx)) {
            pending_matmul_bgrad_outputs[matmul_idx].push_back(PendingMatmulBgradOutput{
                .reduce_node_idx = output.node_idx,
                .value_id = UINT32_MAX,
                .name = output.name,
            });
        }
    }

    auto takePendingMatmulBgradOutputs = [&](uint32_t matmul_idx) -> std::vector<PendingMatmulBgradOutput> {
        std::vector<PendingMatmulBgradOutput> result;
        auto pending_it = pending_matmul_bgrad_outputs.find(matmul_idx);
        if (pending_it == pending_matmul_bgrad_outputs.end()) {
            return result;
        }
        std::unordered_set<uint32_t> seen_reduce_nodes;
        for (PendingMatmulBgradOutput& output : pending_it->second) {
            if (!seen_reduce_nodes.insert(output.reduce_node_idx).second) {
                continue;
            }
            auto existing_it = node_output_value_id.find(output.reduce_node_idx);
            if (existing_it != node_output_value_id.end()) {
                output.value_id = existing_it->second;
            } else {
                output.value_id = next_value_id++;
                node_output_value_id[output.reduce_node_idx] = output.value_id;
            }
            result.push_back(output);
        }
        return result;
    };

    // Merge compatible work into one pending execution group while retaining one
    // RequestedStageOutput/value id for every distinct physical root.
    auto mergeIntoPendingTerminalGroup = [&](const std::unordered_set<uint32_t>& region,
                                               const std::unordered_set<uint32_t>& dependency_value_ids,
                                               const RequestedStageOutput& requested_output,
                                               const TerminalRaggedExtentSignature& requested_ragged_extent_signature)
        -> std::optional<size_t> {
        std::vector<size_t> overlapping_groups;
        for (size_t i = 0; i < terminal_groups.size(); ++i) {
            if (!terminal_groups[i].has_value() || terminal_groups[i]->emitted) {
                continue;
            }
            if (setsOverlap(terminal_groups[i]->dependency_value_ids, dependency_value_ids)) {
                overlapping_groups.push_back(i);
            }
        }

        auto target_it = std::find_if(overlapping_groups.begin(), overlapping_groups.end(), [&](size_t group_idx) {
            return terminal_groups[group_idx].has_value() &&
                   terminalRaggedExtentsCompatible(terminal_groups[group_idx]->ragged_extent_signature, requested_ragged_extent_signature);
        });
        if (target_it == overlapping_groups.end()) {
            return std::nullopt;
        }

        const size_t target = *target_it;
        TerminalFusedGroup& target_group = *terminal_groups[target];
        target_group.region_nodes.insert(region.begin(), region.end());
        target_group.dependency_value_ids.insert(dependency_value_ids.begin(), dependency_value_ids.end());
        target_group.outputs.push_back(requested_output);
        pending_terminal_root_to_group[requested_output.old_root_idx] = target;

        for (size_t src_idx : overlapping_groups) {
            if (src_idx == target || !terminal_groups[src_idx].has_value()) {
                continue;
            }

            TerminalFusedGroup& src_group = *terminal_groups[src_idx];
            if (!terminalRaggedExtentsCompatible(target_group.ragged_extent_signature, src_group.ragged_extent_signature)) {
                continue;
            }
            target_group.region_nodes.insert(src_group.region_nodes.begin(), src_group.region_nodes.end());
            target_group.dependency_value_ids.insert(src_group.dependency_value_ids.begin(), src_group.dependency_value_ids.end());
            target_group.outputs.insert(target_group.outputs.end(), src_group.outputs.begin(), src_group.outputs.end());

            for (const RequestedStageOutput& output : src_group.outputs) {
                pending_terminal_root_to_group[output.old_root_idx] = target;
            }

            terminal_groups[src_idx].reset();
        }

        return target;
    };

    std::function<void(size_t)> materializeTerminalGroup;
    std::function<void(uint32_t)> emitForDependency;
    std::function<uint32_t(uint32_t)> emitHostExtentMetadataAlias;
    std::function<void(uint32_t)> emitCudaKernelStage;
    std::function<uint32_t(uint32_t, std::optional<uint32_t>)> emitStorageAlias;
    std::function<bool(uint32_t, uint32_t, const std::string&)> tryEmitTiledTransposeMaterializedFusedStage;
    std::function<std::unordered_set<uint32_t>(const std::vector<uint32_t>&)> tryEmitGroupedRopeMaterialization;

    materializeTerminalGroup = [&](size_t group_idx) {
        if (group_idx >= terminal_groups.size() || !terminal_groups[group_idx].has_value()) {
            throw std::runtime_error("materializeTerminalGroup group_idx out of range or inactive.");
        }

        TerminalFusedGroup& group = *terminal_groups[group_idx];
        if (group.emitted) {
            return;
        }

        if (group.outputs.empty()) {
            throw std::runtime_error("materializeTerminalGroup found empty terminal group.");
        }

        planned.stages.push_back(buildFusedStage(expr, group.region_nodes, group.outputs, node_output_value_id));
        group.emitted = true;
    };

    emitHostExtentMetadataAlias = [&](uint32_t marker_idx) -> uint32_t {
        auto existing_it = node_output_value_id.find(marker_idx);
        if (existing_it != node_output_value_id.end()) {
            return existing_it->second;
        }
        if (marker_idx >= expr.nodes.size()) {
            throw std::runtime_error("HOST_EXTENT metadata alias node index out of range.");
        }
        const ExprNode& marker = expr.nodes[marker_idx];
        if (!isExtentMetadataAlias(expr, marker)) {
            throw std::runtime_error("emitHostExtentMetadataAlias called on a marker that needs a launch.");
        }
        if (marker.lhs == UINT32_MAX || marker.lhs >= expr.nodes.size()) {
            throw std::runtime_error("HOST_EXTENT metadata alias is missing its values source.");
        }

        const ExprNode& source = expr.nodes[marker.lhs];
        uint32_t source_value_id = UINT32_MAX;
        if (source.op == ExprOp::INPUT && !inputRequiresMaterialization(source)) {
            source_value_id = source.input_slot;
        } else {
            emitForDependency(marker.lhs);
            auto source_it = node_output_value_id.find(marker.lhs);
            if (source_it == node_output_value_id.end()) {
                throw std::runtime_error("HOST_EXTENT metadata alias source was not materialized.");
            }
            source_value_id = source_it->second;
        }

        // HOST_EXTENT carries authoritative host partition metadata for host-dispatched
        // consumers. It has no device launch semantics and does not transform storage.
        // Reuse the values producer directly instead of emitting a full-capacity CUDA
        // identity kernel merely to preserve the logical row-partition annotation.
        node_output_value_id[marker_idx] = source_value_id;
        return source_value_id;
    };

    emitStorageAlias = [&](uint32_t reshape_idx, std::optional<uint32_t> forced_value_id) -> uint32_t {
        auto existing_it = node_output_value_id.find(reshape_idx);
        if (existing_it != node_output_value_id.end()) {
            return existing_it->second;
        }
        if (reshape_idx >= expr.nodes.size()) {
            throw std::runtime_error("Reshape alias node index out of range.");
        }
        const ExprNode& reshape_node = expr.nodes[reshape_idx];
        if (!isStorageAliasOp(reshape_node.op)) {
            throw std::runtime_error("emitStorageAlias called on a non-alias node.");
        }
        if (!reshapeAliasPreservesDType(expr, reshape_idx)) {
            throw std::runtime_error("emitStorageAlias called on a reshape that requires dtype conversion.");
        }
        if (reshape_node.lhs == UINT32_MAX || reshape_node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Reshape alias node is missing a valid source.");
        }
        const std::vector<uint64_t>& alias_dims =
            reshape_node.op == ExprOp::STRIDED_VIEW ? reshape_node.view_dims : reshape_node.reshape_dims;
        if (alias_dims.empty()) {
            throw std::runtime_error("Storage alias node is missing output dimensions.");
        }
        std::vector<uint64_t> alias_strides;
        uint64_t alias_offset = 0;
        if (reshape_node.op == ExprOp::STRIDED_VIEW) {
            alias_strides = reshape_node.view_strides;
            alias_offset = reshape_node.view_element_offset;
            if (alias_strides.size() != alias_dims.size()) {
                throw std::runtime_error("Strided-view alias dimensions and strides must have the same rank.");
            }
        }

        const uint32_t source_node_idx = reshape_node.lhs;
        const ExprNode& source_node = expr.nodes[source_node_idx];
        uint32_t source_value_id = UINT32_MAX;
        if (isStorageAliasOp(source_node.op) && reshapeAliasPreservesDType(expr, source_node_idx)) {
            source_value_id = emitStorageAlias(source_node_idx, std::nullopt);
        } else if (source_node.op == ExprOp::INPUT && !inputRequiresMaterialization(source_node)) {
            source_value_id = source_node.input_slot;
        } else {
            emitForDependency(source_node_idx);
            auto source_it = node_output_value_id.find(source_node_idx);
            if (source_it == node_output_value_id.end()) {
                throw std::runtime_error("Failed to materialize source value for reshape alias.");
            }
            source_value_id = source_it->second;
        }

        const uint32_t alias_value_id = forced_value_id.has_value() ? forced_value_id.value() : next_value_id++;
        node_output_value_id[reshape_idx] = alias_value_id;
        planned.value_aliases.push_back(CompiledValueAlias{
            .value_id = alias_value_id,
            .source_value_id = source_value_id,
            .dimensions = alias_dims,
            .strides = std::move(alias_strides),
            .element_offset = alias_offset,
        });
        return alias_value_id;
    };

    tryEmitTiledTransposeMaterializedFusedStage = [&](uint32_t transpose_idx, uint32_t output_value_id, const std::string& output_name) {
        if (transpose_idx >= expr.nodes.size()) {
            throw std::runtime_error("Transpose node index out of range while planning fused transposed materialization.");
        }
        const ExprNode& transpose_node = expr.nodes[transpose_idx];
        if (!isTransposeOp(transpose_node.op)) {
            return false;
        }
        if (transpose_node.lhs == UINT32_MAX || transpose_node.lhs >= expr.nodes.size()) {
            throw std::runtime_error("Transpose node missing lhs while planning fused transposed materialization.");
        }

        const uint32_t materialized_parent_idx = transpose_node.lhs;
        const ExprNode& materialized_parent = expr.nodes[materialized_parent_idx];
        if (isStageBoundaryOp(materialized_parent.op)) {
            emitForDependency(materialized_parent_idx);
            if (node_output_value_id.find(materialized_parent_idx) == node_output_value_id.end()) {
                throw std::runtime_error("Failed to materialize transpose parent boundary stage.");
            }
            node_output_value_id[transpose_idx] = output_value_id;
            planned.stages.push_back(buildInputTransposedMaterializationStage(
                expr, materialized_parent_idx, output_value_id, output_name, node_output_value_id));
            return true;
        }

        std::unordered_set<uint32_t> forced_transpose_boundaries;
        for (uint32_t logical_transpose_idx : collectReachableLogicalTransposeNodes(expr, materialized_parent_idx)) {
            forced_transpose_boundaries.insert(logical_transpose_idx);
        }
        for (uint32_t forced_transpose_idx : forced_transpose_boundaries) {
            emitForDependency(forced_transpose_idx);
        }

        std::unordered_set<uint32_t> region;
        collectFusableRegionStoppingAt(expr, materialized_parent_idx, forced_transpose_boundaries, region);
        if (regionContainsShapeOnlyOp(expr, region)) {
            return false;
        }

        std::unordered_set<uint32_t> boundary_nodes;
        collectBoundaryDependencies(expr, region, boundary_nodes);
        for (uint32_t boundary_root : boundary_nodes) {
            emitForDependency(boundary_root);
        }

        if (!regionSupportsTiledTransposeMaterialization(expr, region)) {
            return false;
        }

        node_output_value_id[transpose_idx] = output_value_id;
        std::vector<RequestedStageOutput> requested_outputs{RequestedStageOutput{
            .name = output_name,
            .old_root_idx = materialized_parent_idx,
            .value_id = output_value_id,
            .materialized_layout = MaterializedTensorLayout::Transposed,
        }};
        planned.stages.push_back(buildFusedStage(expr, region, requested_outputs, node_output_value_id));
        return true;
    };

    tryEmitGroupedRopeMaterialization = [&](const std::vector<uint32_t>& roots) -> std::unordered_set<uint32_t> {
        std::vector<uint32_t> rope_roots;
        rope_roots.reserve(roots.size());
        for (uint32_t root_candidate : roots) {
            if (root_candidate == UINT32_MAX || root_candidate >= expr.nodes.size()) {
                continue;
            }
            if (node_output_value_id.find(root_candidate) != node_output_value_id.end()) {
                continue;
            }
            if (expr.nodes[root_candidate].op == ExprOp::ROPE) {
                rope_roots.push_back(root_candidate);
            }
        }
        if (rope_roots.size() < 2) {
            return {};
        }

        std::vector<InPlaceRopeMaterializationCandidate> in_place_candidates;
        in_place_candidates.reserve(rope_roots.size());
        bool all_in_place_candidates = true;
        for (uint32_t rope_root : rope_roots) {
            std::optional<InPlaceRopeMaterializationCandidate> candidate =
                classifySplitProjectionInPlaceRopeCandidate(expr, rope_root, node_use_counts);
            if (!candidate.has_value()) {
                all_in_place_candidates = false;
                break;
            }
            in_place_candidates.push_back(std::move(candidate.value()));
        }
        if (all_in_place_candidates && sameRopeOptionsForInPlaceGrouping(expr, in_place_candidates)) {
            for (const InPlaceRopeMaterializationCandidate& candidate : in_place_candidates) {
                emitForDependency(candidate.source_node);
            }

            std::unordered_map<uint32_t, uint32_t> rope_output_value_ids;
            std::unordered_set<uint32_t> emitted_roots;
            for (uint32_t rope_root : rope_roots) {
                if (node_output_value_id.find(rope_root) != node_output_value_id.end()) {
                    return {};
                }
                const uint32_t value_id = next_value_id++;
                node_output_value_id[rope_root] = value_id;
                rope_output_value_ids.emplace(rope_root, value_id);
                emitted_roots.insert(rope_root);
            }

            planned.stages.push_back(buildInPlaceRopeStage(expr, in_place_candidates, node_output_value_id, rope_output_value_ids));
            return emitted_roots;
        }

        std::unordered_set<uint32_t> merged_region;
        std::unordered_set<uint32_t> boundary_nodes;

        for (uint32_t rope_root : rope_roots) {
            if (node_output_value_id.find(rope_root) != node_output_value_id.end()) {
                return {};
            }

            std::unordered_set<uint32_t> region;
            collectFusableRegion(expr, rope_root, region);
            std::unordered_set<uint32_t> deps;
            collectBoundaryDependencies(expr, region, deps);

            for (uint32_t dep : deps) {
                if (dep >= expr.nodes.size()) {
                    throw std::runtime_error("Grouped RoPE dependency node index out of range.");
                }
                // Grouped RoPE materialization only covers dense Q/K producers. A STRIDED_VIEW dependency
                // keeps the ordinary path (attention rejects non-dense operands at stamp time anyway).
                if (expr.nodes[dep].op == ExprOp::STRIDED_VIEW) {
                    return {};
                }
            }

            merged_region.insert(region.begin(), region.end());
            boundary_nodes.insert(deps.begin(), deps.end());
        }

        for (uint32_t boundary_root : boundary_nodes) {
            emitForDependency(boundary_root);
        }

        std::vector<RequestedStageOutput> requested_outputs;
        requested_outputs.reserve(rope_roots.size());
        std::unordered_set<uint32_t> emitted_roots;
        for (uint32_t rope_root : rope_roots) {
            if (node_output_value_id.find(rope_root) != node_output_value_id.end()) {
                return {};
            }
            const uint32_t value_id = next_value_id++;
            node_output_value_id[rope_root] = value_id;
            requested_outputs.push_back(RequestedStageOutput{
                .name = "",
                .old_root_idx = rope_root,
                .value_id = value_id,
            });
            emitted_roots.insert(rope_root);
        }

        planned.stages.push_back(buildFusedStage(expr, merged_region, requested_outputs, node_output_value_id));
        return emitted_roots;
    };

    emitCudaKernelStage = [&](uint32_t root_idx) {
        if (root_idx >= expr.nodes.size()) {
            throw std::runtime_error("emitCudaKernelStage root index out of range.");
        }
        const ExprNode& root = expr.nodes[root_idx];
        if (root.op != ExprOp::CUDA_KERNEL_OUTPUT) {
            throw std::runtime_error("emitCudaKernelStage called on non-CUDA-kernel output node.");
        }

        const uint32_t spec_idx = root.cuda_kernel_spec_index;
        if (spec_idx >= expr.cuda_kernel_expressions.size() || !expr.cuda_kernel_expressions[spec_idx]) {
            throw std::runtime_error("emitCudaKernelStage references missing CUDA kernel spec.");
        }

        bool already_emitted = true;
        std::vector<uint32_t> kernel_output_nodes;
        for (uint32_t node_idx = 0; node_idx < expr.nodes.size(); ++node_idx) {
            const ExprNode& candidate = expr.nodes[node_idx];
            if (candidate.op == ExprOp::CUDA_KERNEL_OUTPUT && candidate.cuda_kernel_spec_index == spec_idx &&
                candidate.cuda_kernel_input_nodes == root.cuda_kernel_input_nodes) {
                kernel_output_nodes.push_back(node_idx);
                if (node_output_value_id.find(node_idx) == node_output_value_id.end()) {
                    already_emitted = false;
                }
            }
        }
        if (already_emitted) {
            return;
        }

        for (uint32_t input_node_idx : root.cuda_kernel_input_nodes) {
            if (input_node_idx >= expr.nodes.size()) {
                throw std::runtime_error("CudaKernelExpression input dependency node index out of range.");
            }
            const ExprNode& parent = expr.nodes[input_node_idx];
            if ((parent.op != ExprOp::INPUT && parent.op != ExprOp::RUNTIME_SCALAR && parent.op != ExprOp::TENSOR_RUNTIME_SCALAR) ||
                inputRequiresMaterialization(parent)) {
                emitForDependency(input_node_idx);
            }
        }

        std::sort(kernel_output_nodes.begin(), kernel_output_nodes.end(), [&](uint32_t a, uint32_t b) {
            return expr.nodes[a].cuda_kernel_output_index < expr.nodes[b].cuda_kernel_output_index;
        });

        std::vector<RequestedStageOutput> requested_outputs;
        requested_outputs.reserve(kernel_output_nodes.size());
        for (uint32_t node_idx : kernel_output_nodes) {
            uint32_t value_id;
            auto existing_it = node_output_value_id.find(node_idx);
            if (existing_it != node_output_value_id.end()) {
                value_id = existing_it->second;
            } else {
                value_id = next_value_id++;
                node_output_value_id[node_idx] = value_id;
            }
            auto final_name_it = final_output_name_by_node.find(node_idx);
            requested_outputs.push_back(RequestedStageOutput{
                .name = final_name_it == final_output_name_by_node.end() ? std::string{} : final_name_it->second,
                .old_root_idx = node_idx,
                .value_id = value_id,
            });
        }

        planned.stages.push_back(buildCudaKernelStage(expr, requested_outputs, node_output_value_id));
    };

    emitForDependency = [&](uint32_t root_idx) {
        auto existing_value_it = node_output_value_id.find(root_idx);
        if (existing_value_it != node_output_value_id.end()) {
            // A terminal fused output receives its value id as soon as it is
            // registered so that overlapping terminal regions can merge.  That
            // does not mean the producer stage has been emitted yet.  If a
            // later stage-boundary output consumes that exact node, materialize
            // the pending terminal group before returning; otherwise the
            // consumer can be scheduled ahead of its producer and stamping the
            // execution plan will fail because the input value does not exist.
            auto pending_it = pending_terminal_root_to_group.find(root_idx);
            if (pending_it != pending_terminal_root_to_group.end()) {
                materializeTerminalGroup(pending_it->second);
            }
            return;
        }

        const ExprNode& root = expr.nodes[root_idx];
        if (isExtentMetadataAlias(expr, root)) {
            emitHostExtentMetadataAlias(root_idx);
            return;
        }
        if (isStorageAliasOp(root.op) && reshapeAliasPreservesDType(expr, root_idx)) {
            emitStorageAlias(root_idx, std::nullopt);
            return;
        }
        if (isTransposeOp(root.op)) {
            const uint32_t stage_out_id = next_value_id++;
            if (tryEmitTiledTransposeMaterializedFusedStage(root_idx, stage_out_id, "")) {
                return;
            }
            --next_value_id;
        }

        if (root.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            emitCudaKernelStage(root_idx);
            return;
        }

        uint32_t embedding_root_idx = UINT32_MAX;
        if (canBuildEmbeddingRootFusedStage(expr, root_idx, embedding_root_idx)) {
            const uint32_t out_id = next_value_id++;
            node_output_value_id[root_idx] = out_id;
            planned.stages.push_back(buildEmbeddingRootFusedStage(expr, root_idx, out_id, "", node_output_value_id));
            return;
        }

        if (isStageBoundaryOp(root.op)) {
            auto ensureBoundaryParentEmitted = [&](uint32_t parent_idx, const char* label) {
                if (parent_idx >= expr.nodes.size()) {
                    throw std::runtime_error(std::string("Stage-boundary ") + label + " out of range.");
                }
                const ExprNode& parent = expr.nodes[parent_idx];
                if (parent.op != ExprOp::INPUT || inputRequiresMaterialization(parent)) {
                    emitForDependency(parent_idx);
                }
            };

            auto ensureScaleDependencyEmitted = [&](uint32_t parent_idx, const char* label) {
                if (parent_idx == UINT32_MAX) {
                    return;
                }
                if (parent_idx >= expr.nodes.size()) {
                    throw std::runtime_error(std::string("Stage-boundary ") + label + " out of range.");
                }
                const ExprNode& parent = expr.nodes[parent_idx];
                if (parent.op == ExprOp::INPUT || parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR ||
                    parent.op == ExprOp::SCALAR_FP) {
                    return;
                }
                emitForDependency(parent_idx);
            };

            uint32_t lhs_dependency_idx = root.lhs;
            uint32_t rhs_dependency_idx = root.rhs;
            if (isMatmulOp(root.op) && root.matmul_backward_epilogue == MatmulBackwardEpilogue::Default) {
                bool ignored = false;
                lhs_dependency_idx = peelExplicitTransposeChain(expr, root.lhs, ignored);
                rhs_dependency_idx = peelExplicitTransposeChain(expr, root.rhs, ignored);
            }
            if (isMatmulOp(root.op) || isRmsNormOp(root.op) || isLayerNormOp(root.op) || isDirectConv1dOp(root.op) ||
                isDirectConv1dBackwardOp(root.op)) {
                if (const auto extent = directRaggedRuntimeExtent(expr, lhs_dependency_idx); extent.has_value()) {
                    lhs_dependency_idx = extent->values_node;
                }
                if (isMatmulOp(root.op)) {
                    if (const auto extent = directRaggedRuntimeExtent(expr, rhs_dependency_idx); extent.has_value()) {
                        rhs_dependency_idx = extent->values_node;
                    }
                }
            }

            std::unordered_set<uint32_t> grouped_rope_roots;
            if (root.op == ExprOp::ATTENTION) {
                grouped_rope_roots = tryEmitGroupedRopeMaterialization({root.lhs, root.rhs});
            }

            if (!grouped_rope_roots.contains(lhs_dependency_idx)) {
                ensureBoundaryParentEmitted(lhs_dependency_idx, "lhs");
            }
            if (isReduceMinMaxBackwardOp(root.op) || isScanMinMaxBackwardOp(root.op) || isMatmulOp(root.op) || isEmbeddingLookupOp(root.op) ||
                root.op == ExprOp::SEGMENTED_SCAN || isSegmentedReduceOp(root.op) || isAttentionOp(root.op) || isAttentionBackwardOp(root.op) ||
                isLayerNormOp(root.op) || isLayerNormBackwardOp(root.op) || isRmsNormBackwardOp(root.op) || root.op == ExprOp::RAGGED_SOFTMAX_BACKWARD ||
                isConvolutionOp(root.op) || isRaggedConv1dCausalBackwardDataOp(root.op) ||
                isRaggedConv1dCausalBackwardFilterOp(root.op) || isDirectConv1dOp(root.op) || isDirectConv1dBackwardOp(root.op)) {
                // A fold's filter operand is a scalar constant inside its stage, as a constant bias is.
                if (!grouped_rope_roots.contains(rhs_dependency_idx) &&
                    !((isDirectConv1dOp(root.op) || isDirectConv1dBackwardOp(root.op)) && root.direct_conv1d_fold)) {
                    ensureBoundaryParentEmitted(rhs_dependency_idx, "rhs");
                }
            }
            if (isAttentionOp(root.op) || isAttentionBackwardOp(root.op) || isLayerNormOp(root.op) || isLayerNormBackwardOp(root.op) || isRmsNormBackwardOp(root.op) ||
                isRaggedConv1dCausalBackwardDataOp(root.op) ||
                isRaggedConv1dCausalBackwardFilterOp(root.op)) {
                ensureBoundaryParentEmitted(root.aux, "aux");
            }
            if (root.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || root.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD ||
                root.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || root.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD) {
                ensureBoundaryParentEmitted(root.aux, "offsets");
            }
            if (isDirectConv1dOp(root.op) && expr.nodes.at(root.aux).op != ExprOp::SCALAR_FP) {
                ensureBoundaryParentEmitted(root.aux, "bias");
            }
            if (isDirectConv1dBackwardOp(root.op)) {
                // A ragged dY is read through its extent marker's values (the stage reads active values only).
                uint32_t dy_dependency_idx = root.aux;
                if (const auto extent = directRaggedRuntimeExtent(expr, dy_dependency_idx); extent.has_value()) {
                    dy_dependency_idx = extent->values_node;
                }
                ensureBoundaryParentEmitted(dy_dependency_idx, "dY");
                if (expr.nodes.at(root.alpha_node).op != ExprOp::SCALAR_FP) {
                    ensureBoundaryParentEmitted(root.alpha_node, "bias");
                }
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_bias) {
                ensureBoundaryParentEmitted(root.alpha_node, "bias");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_padding_mask) {
                ensureBoundaryParentEmitted(root.attention_seq_len_q_node, "q_seq_len");
                ensureBoundaryParentEmitted(root.attention_seq_len_kv_node, "kv_seq_len");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_ragged_offsets) {
                ensureBoundaryParentEmitted(root.attention_ragged_offset_q_node, "q_ragged_offsets");
                ensureBoundaryParentEmitted(root.attention_ragged_offset_kv_node, "kv_ragged_offsets");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_dropout_probability > 0.0f) {
                ensureBoundaryParentEmitted(root.attention_dropout_seed_node, "dropout_seed");
                ensureBoundaryParentEmitted(root.attention_dropout_offset_node, "dropout_offset");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_fp8_forward_scaling) {
                ensureBoundaryParentEmitted(root.attention_descale_q_node, "descale_q");
                ensureBoundaryParentEmitted(root.attention_descale_k_node, "descale_k");
                ensureBoundaryParentEmitted(root.attention_descale_v_node, "descale_v");
                ensureBoundaryParentEmitted(root.attention_descale_s_node, "descale_s");
                ensureBoundaryParentEmitted(root.attention_scale_s_node, "scale_s");
                ensureBoundaryParentEmitted(root.attention_scale_o_node, "scale_o");
                ensureBoundaryParentEmitted(root.attention_amax_s_node, "amax_s");
                ensureBoundaryParentEmitted(root.attention_amax_o_node, "amax_o");
            }
            if (isAttentionBackwardOp(root.op)) {
                ensureBoundaryParentEmitted(root.alpha_node, "dO");
                if (root.attention_use_bias) {
                    ensureBoundaryParentEmitted(root.beta_node, "bias");
                }
                if (root.attention_use_padding_mask) {
                    ensureBoundaryParentEmitted(root.attention_seq_len_q_node, "q_seq_len");
                    ensureBoundaryParentEmitted(root.attention_seq_len_kv_node, "kv_seq_len");
                }
                if (root.attention_use_ragged_offsets) {
                    ensureBoundaryParentEmitted(root.attention_ragged_offset_q_node, "q_ragged_offsets");
                    ensureBoundaryParentEmitted(root.attention_ragged_offset_kv_node, "kv_ragged_offsets");
                }
                if (root.attention_dropout_probability > 0.0f) {
                    ensureBoundaryParentEmitted(root.attention_dropout_seed_node, "dropout_seed");
                    ensureBoundaryParentEmitted(root.attention_dropout_offset_node, "dropout_offset");
                }
            }
            if (root.op == ExprOp::ROPE && root.rope_effective_sequence_length_node != UINT32_MAX) {
                ensureBoundaryParentEmitted(root.rope_effective_sequence_length_node, "RoPE effective sequence length");
            }
            if (root.op == ExprOp::ROPE && root.rope_position_ids_node != UINT32_MAX) {
                ensureBoundaryParentEmitted(root.rope_position_ids_node, "RoPE position ids");
            }
            if (root.op == ExprOp::GEMM) {
                ensureBoundaryParentEmitted(root.aux, "aux");
                ensureScaleDependencyEmitted(root.alpha_node, "alpha");
                ensureScaleDependencyEmitted(root.beta_node, "beta");
            }
            if (isMatmulOp(root.op) && root.matmul_epilogue_aux != UINT32_MAX) {
                ensureBoundaryParentEmitted(root.matmul_epilogue_aux, "backward epilogue aux");
            }

            if (isScanOp(root.op)) {
                const uint32_t paired_node_idx = findPairedScanNode(expr, root_idx);
                if (paired_node_idx != UINT32_MAX && node_output_value_id.find(paired_node_idx) == node_output_value_id.end()) {
                    const uint32_t first_value_id = next_value_id++;
                    const uint32_t second_value_id = next_value_id++;
                    node_output_value_id[root_idx] = first_value_id;
                    node_output_value_id[paired_node_idx] = second_value_id;
                    planned.stages.push_back(buildScanStage(expr,
                                                            std::vector<RequestedStageOutput>{
                                                                RequestedStageOutput{
                                                                    .name = "",
                                                                    .old_root_idx = root_idx,
                                                                    .value_id = first_value_id,
                                                                },
                                                                RequestedStageOutput{
                                                                    .name = "",
                                                                    .old_root_idx = paired_node_idx,
                                                                    .value_id = second_value_id,
                                                                },
                                                            },
                                                            node_output_value_id));
                    return;
                }
            }

            uint32_t stage_out_id = next_value_id++;
            node_output_value_id[root_idx] = stage_out_id;
            if (isReduceMinMaxBackwardOp(root.op)) {
                planned.stages.push_back(buildReduceMinMaxBackwardStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isScanMinMaxBackwardOp(root.op)) {
                planned.stages.push_back(buildScanMinMaxBackwardStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isSegmentedReduceOp(root.op)) {
                planned.stages.push_back(buildSegmentedReductionStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isSegmentedBroadcastOp(root.op)) {
                planned.stages.push_back(buildSegmentedBroadcastStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isRaggedConv1dCausalOp(root.op)) {
                planned.stages.push_back(buildRaggedConv1dCausalStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isRaggedConv1dCausalBackwardDataOp(root.op)) {
                planned.stages.push_back(
                    buildRaggedConv1dCausalBackwardDataStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isRaggedConv1dCausalBackwardFilterOp(root.op)) {
                planned.stages.push_back(
                    buildRaggedConv1dCausalBackwardFilterStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isScanOp(root.op)) {
                planned.stages.push_back(buildScanStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isSoftmaxOp(root.op)) {
                planned.stages.push_back(buildSoftmaxStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isRmsNormOp(root.op)) {
                planned.stages.push_back(buildRmsNormStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isDirectConv1dOp(root.op)) {
                planned.stages.push_back(buildDirectConv1dStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isDirectConv1dBackwardOp(root.op)) {
                planned.stages.push_back(buildDirectConv1dBackwardStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isLayerNormOp(root.op)) {
                planned.stages.push_back(buildLayerNormStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isLayerNormBackwardOp(root.op)) {
                planned.stages.push_back(buildLayerNormBackwardStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isRmsNormBackwardOp(root.op)) {
                planned.stages.push_back(buildRmsNormBackwardStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isMatmulOp(root.op)) {
                std::vector<PendingMatmulBgradOutput> bgrad_outputs = takePendingMatmulBgradOutputs(root_idx);
                planned.stages.push_back(buildMatmulStage(expr, root_idx, stage_out_id, "", node_output_value_id, bgrad_outputs));
            } else if (isAttentionOp(root.op)) {
                planned.stages.push_back(buildAttentionStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isAttentionBackwardOp(root.op)) {
                planned.stages.push_back(buildAttentionBackwardStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isConvolutionBackwardOp(root.op)) {
                planned.stages.push_back(buildConvolutionBackwardStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isConvolutionForwardOp(root.op)) {
                planned.stages.push_back(buildConvolutionStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            } else if (isTransposeOp(root.op)) {
                throw std::runtime_error("Internal error: explicit transpose was not lowered to fused tiled-transpose materialization.");
            } else {
                planned.stages.push_back(buildReductionStage(expr, root_idx, stage_out_id, "", node_output_value_id));
            }
            return;
        }

        std::unordered_set<uint32_t> forced_transpose_boundaries = collectUnsupportedLogicalTransposeBoundaries(expr, root_idx);
        for (uint32_t forced_transpose_idx : forced_transpose_boundaries) {
            emitForDependency(forced_transpose_idx);
        }

        std::unordered_set<uint32_t> region;
        collectFusableRegionStoppingAt(expr, root_idx, forced_transpose_boundaries, region);

        std::unordered_set<uint32_t> boundary_nodes;
        collectBoundaryDependencies(expr, region, boundary_nodes);
        for (uint32_t boundary_root : boundary_nodes) {
            emitForDependency(boundary_root);
        }

        uint32_t out_id = next_value_id++;
        node_output_value_id[root_idx] = out_id;

        RequestedStageOutput requested_output{
            .name = "",
            .old_root_idx = root_idx,
            .value_id = out_id,
        };

        if (forced_transpose_boundaries.empty()) {
            std::unordered_set<uint32_t> dependency_value_ids;
            collectExternalValueIds(expr, region, node_output_value_id, dependency_value_ids);
            TerminalRaggedExtentSignature ragged_extent_signature = terminalRaggedExtentSignature(region);
            std::optional<size_t> pending_group = mergeIntoPendingTerminalGroup(
                region, dependency_value_ids, requested_output, ragged_extent_signature);
            if (pending_group.has_value()) {
                // Preserve authored runtime identity while retaining the old common-input
                // execution fusion: the dependency receives its own value id/output, but
                // shares the pending fused launch. Stage-local CSE may still reuse the
                // actual pure arithmetic inside that stage.
                materializeTerminalGroup(*pending_group);
                return;
            }
        }

        std::vector<RequestedStageOutput> requested_outputs{requested_output};
        planned.stages.push_back(buildFusedStage(expr, region, requested_outputs, node_output_value_id));
    };

    auto addOrMergeTerminalGroup = [&](std::unordered_set<uint32_t> region,
                                       std::unordered_set<uint32_t> dependency_value_ids,
                                       RequestedStageOutput requested_output,
                                       TerminalRaggedExtentSignature requested_ragged_extent_signature) {
        if (mergeIntoPendingTerminalGroup(region, dependency_value_ids, requested_output, requested_ragged_extent_signature).has_value()) {
            return;
        }

        TerminalFusedGroup new_group;
        new_group.region_nodes = std::move(region);
        new_group.dependency_value_ids = std::move(dependency_value_ids);
        new_group.outputs.push_back(requested_output);
        new_group.ragged_extent_signature = std::move(requested_ragged_extent_signature);

        const size_t new_idx = terminal_groups.size();
        terminal_groups.push_back(std::move(new_group));
        pending_terminal_root_to_group[requested_output.old_root_idx] = new_idx;
    };

    for (const NamedOutput& named_output : requested_outputs) {
        const ExprNode& root = expr.nodes[named_output.node_idx];

        // A terminal output that is already a directly-available tensor input
        // does not need a fused copy stage or a new value id.  Reuse the root
        // input slot.  This is also important for multi-output autodiff graphs:
        // an upstream seed can be both a passthrough gradient output and the
        // input to a reduction for another gradient.  Assigning a deferred copy
        // value here would shadow the available root slot and let the reduction
        // consume a value whose producer has not run yet.
        if (root.op == ExprOp::INPUT && !inputRequiresMaterialization(root)) {
            node_output_value_id[named_output.node_idx] = root.input_slot;
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = root.input_slot,
            });
            continue;
        }

        if (isExtentMetadataAlias(expr, root)) {
            const uint32_t value_id = emitHostExtentMetadataAlias(named_output.node_idx);
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = value_id,
            });
            continue;
        }

        auto existing_value_it = node_output_value_id.find(named_output.node_idx);
        if (existing_value_it != node_output_value_id.end()) {
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = existing_value_it->second,
            });
            continue;
        }

        uint32_t bgrad_matmul_idx = UINT32_MAX;
        if (isMatmulBiasGradientReduction(expr, named_output.node_idx, bgrad_matmul_idx)) {
            emitForDependency(bgrad_matmul_idx);
            auto bgrad_value_it = node_output_value_id.find(named_output.node_idx);
            if (bgrad_value_it == node_output_value_id.end()) {
                throw std::runtime_error("Matmul bias-gradient reduction was not exposed as a matmul stage output.");
            }
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = bgrad_value_it->second,
            });
            continue;
        }

        if (isStorageAliasOp(root.op) && reshapeAliasPreservesDType(expr, named_output.node_idx)) {
            const uint32_t alias_value_id = emitStorageAlias(named_output.node_idx, std::nullopt);
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = alias_value_id,
            });
            continue;
        }

        if (isTransposeOp(root.op)) {
            const uint32_t stage_out_id = next_value_id++;
            if (tryEmitTiledTransposeMaterializedFusedStage(named_output.node_idx, stage_out_id, named_output.name)) {
                planned.final_outputs.push_back(CompiledStageOutput{
                    .name = named_output.name,
                    .local_node_idx = UINT32_MAX,
                    .value_id = stage_out_id,
                });
                continue;
            }
            --next_value_id;
        }

        if (root.op == ExprOp::CUDA_KERNEL_OUTPUT) {
            emitCudaKernelStage(named_output.node_idx);
            auto value_it = node_output_value_id.find(named_output.node_idx);
            if (value_it == node_output_value_id.end()) {
                throw std::runtime_error("CudaKernelExpression final output missing value id after stage emission.");
            }
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = value_it->second,
            });
            continue;
        }

        uint32_t embedding_root_idx = UINT32_MAX;
        if (canBuildEmbeddingRootFusedStage(expr, named_output.node_idx, embedding_root_idx)) {
            const uint32_t out_id = next_value_id++;
            node_output_value_id[named_output.node_idx] = out_id;
            planned.stages.push_back(
                buildEmbeddingRootFusedStage(expr, named_output.node_idx, out_id, named_output.name, node_output_value_id));
            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = out_id,
            });
            continue;
        }

        if (isStageBoundaryOp(root.op)) {
            auto already_emitted_it = node_output_value_id.find(named_output.node_idx);
            if (already_emitted_it != node_output_value_id.end()) {
                planned.final_outputs.push_back(CompiledStageOutput{
                    .name = named_output.name,
                    .local_node_idx = UINT32_MAX,
                    .value_id = already_emitted_it->second,
                });
                continue;
            }

            auto ensureBoundaryParentEmitted = [&](uint32_t parent_idx, const char* label) {
                if (parent_idx >= expr.nodes.size()) {
                    throw std::runtime_error(std::string("Stage-boundary ") + label + " out of range.");
                }
                const ExprNode& parent = expr.nodes[parent_idx];
                if (parent.op != ExprOp::INPUT || inputRequiresMaterialization(parent)) {
                    emitForDependency(parent_idx);
                }
            };

            auto ensureScaleDependencyEmitted = [&](uint32_t parent_idx, const char* label) {
                if (parent_idx == UINT32_MAX) {
                    return;
                }
                if (parent_idx >= expr.nodes.size()) {
                    throw std::runtime_error(std::string("Stage-boundary ") + label + " out of range.");
                }
                const ExprNode& parent = expr.nodes[parent_idx];
                if (parent.op == ExprOp::INPUT || parent.op == ExprOp::RUNTIME_SCALAR || parent.op == ExprOp::TENSOR_RUNTIME_SCALAR ||
                    parent.op == ExprOp::SCALAR_FP) {
                    return;
                }
                emitForDependency(parent_idx);
            };

            uint32_t lhs_dependency_idx = root.lhs;
            uint32_t rhs_dependency_idx = root.rhs;
            if (isMatmulOp(root.op) && root.matmul_backward_epilogue == MatmulBackwardEpilogue::Default) {
                bool ignored = false;
                lhs_dependency_idx = peelExplicitTransposeChain(expr, root.lhs, ignored);
                rhs_dependency_idx = peelExplicitTransposeChain(expr, root.rhs, ignored);
            }
            if (isMatmulOp(root.op) || isRmsNormOp(root.op) || isLayerNormOp(root.op) || isDirectConv1dOp(root.op) ||
                isDirectConv1dBackwardOp(root.op)) {
                if (const auto extent = directRaggedRuntimeExtent(expr, lhs_dependency_idx); extent.has_value()) {
                    lhs_dependency_idx = extent->values_node;
                }
                if (isMatmulOp(root.op)) {
                    if (const auto extent = directRaggedRuntimeExtent(expr, rhs_dependency_idx); extent.has_value()) {
                        rhs_dependency_idx = extent->values_node;
                    }
                }
            }

            std::unordered_set<uint32_t> grouped_rope_roots;
            if (root.op == ExprOp::ATTENTION) {
                grouped_rope_roots = tryEmitGroupedRopeMaterialization({root.lhs, root.rhs});
            }

            if (!grouped_rope_roots.contains(lhs_dependency_idx)) {
                ensureBoundaryParentEmitted(lhs_dependency_idx, "lhs");
            }
            if (isReduceMinMaxBackwardOp(root.op) || isScanMinMaxBackwardOp(root.op) || isMatmulOp(root.op) || isEmbeddingLookupOp(root.op) ||
                root.op == ExprOp::SEGMENTED_SCAN || isSegmentedReduceOp(root.op) || isAttentionOp(root.op) || isAttentionBackwardOp(root.op) ||
                isLayerNormOp(root.op) || isLayerNormBackwardOp(root.op) || isRmsNormBackwardOp(root.op) || isConvolutionOp(root.op) ||
                isRaggedConv1dCausalBackwardDataOp(root.op) ||
                isRaggedConv1dCausalBackwardFilterOp(root.op) || isDirectConv1dOp(root.op) || isDirectConv1dBackwardOp(root.op)) {
                // A fold's filter operand is a scalar constant inside its stage, as a constant bias is.
                if (!grouped_rope_roots.contains(rhs_dependency_idx) &&
                    !((isDirectConv1dOp(root.op) || isDirectConv1dBackwardOp(root.op)) && root.direct_conv1d_fold)) {
                    ensureBoundaryParentEmitted(rhs_dependency_idx, "rhs");
                }
            }
            if (isAttentionOp(root.op) || isAttentionBackwardOp(root.op) || isLayerNormOp(root.op) || isLayerNormBackwardOp(root.op) || isRmsNormBackwardOp(root.op) ||
                isRaggedConv1dCausalBackwardDataOp(root.op) ||
                isRaggedConv1dCausalBackwardFilterOp(root.op)) {
                ensureBoundaryParentEmitted(root.aux, "aux");
            }
            if (root.op == ExprOp::SEGMENTED_SCAN_MIN_BACKWARD || root.op == ExprOp::SEGMENTED_SCAN_MAX_BACKWARD ||
                root.op == ExprOp::SEGMENTED_REDUCE_MIN_BACKWARD || root.op == ExprOp::SEGMENTED_REDUCE_MAX_BACKWARD) {
                ensureBoundaryParentEmitted(root.aux, "offsets");
            }
            if (isDirectConv1dOp(root.op) && expr.nodes.at(root.aux).op != ExprOp::SCALAR_FP) {
                ensureBoundaryParentEmitted(root.aux, "bias");
            }
            if (isDirectConv1dBackwardOp(root.op)) {
                // A ragged dY is read through its extent marker's values (the stage reads active values only).
                uint32_t dy_dependency_idx = root.aux;
                if (const auto extent = directRaggedRuntimeExtent(expr, dy_dependency_idx); extent.has_value()) {
                    dy_dependency_idx = extent->values_node;
                }
                ensureBoundaryParentEmitted(dy_dependency_idx, "dY");
                if (expr.nodes.at(root.alpha_node).op != ExprOp::SCALAR_FP) {
                    ensureBoundaryParentEmitted(root.alpha_node, "bias");
                }
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_bias) {
                ensureBoundaryParentEmitted(root.alpha_node, "bias");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_padding_mask) {
                ensureBoundaryParentEmitted(root.attention_seq_len_q_node, "q_seq_len");
                ensureBoundaryParentEmitted(root.attention_seq_len_kv_node, "kv_seq_len");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_ragged_offsets) {
                ensureBoundaryParentEmitted(root.attention_ragged_offset_q_node, "q_ragged_offsets");
                ensureBoundaryParentEmitted(root.attention_ragged_offset_kv_node, "kv_ragged_offsets");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_dropout_probability > 0.0f) {
                ensureBoundaryParentEmitted(root.attention_dropout_seed_node, "dropout_seed");
                ensureBoundaryParentEmitted(root.attention_dropout_offset_node, "dropout_offset");
            }
            if (root.op == ExprOp::ATTENTION && root.attention_use_fp8_forward_scaling) {
                ensureBoundaryParentEmitted(root.attention_descale_q_node, "descale_q");
                ensureBoundaryParentEmitted(root.attention_descale_k_node, "descale_k");
                ensureBoundaryParentEmitted(root.attention_descale_v_node, "descale_v");
                ensureBoundaryParentEmitted(root.attention_descale_s_node, "descale_s");
                ensureBoundaryParentEmitted(root.attention_scale_s_node, "scale_s");
                ensureBoundaryParentEmitted(root.attention_scale_o_node, "scale_o");
                ensureBoundaryParentEmitted(root.attention_amax_s_node, "amax_s");
                ensureBoundaryParentEmitted(root.attention_amax_o_node, "amax_o");
            }
            if (isAttentionBackwardOp(root.op)) {
                ensureBoundaryParentEmitted(root.alpha_node, "dO");
                if (root.attention_use_bias) {
                    ensureBoundaryParentEmitted(root.beta_node, "bias");
                }
                if (root.attention_use_padding_mask) {
                    ensureBoundaryParentEmitted(root.attention_seq_len_q_node, "q_seq_len");
                    ensureBoundaryParentEmitted(root.attention_seq_len_kv_node, "kv_seq_len");
                }
                if (root.attention_use_ragged_offsets) {
                    ensureBoundaryParentEmitted(root.attention_ragged_offset_q_node, "q_ragged_offsets");
                    ensureBoundaryParentEmitted(root.attention_ragged_offset_kv_node, "kv_ragged_offsets");
                }
                if (root.attention_dropout_probability > 0.0f) {
                    ensureBoundaryParentEmitted(root.attention_dropout_seed_node, "dropout_seed");
                    ensureBoundaryParentEmitted(root.attention_dropout_offset_node, "dropout_offset");
                }
            }
            if (root.op == ExprOp::ROPE && root.rope_effective_sequence_length_node != UINT32_MAX) {
                ensureBoundaryParentEmitted(root.rope_effective_sequence_length_node, "RoPE effective sequence length");
            }
            if (root.op == ExprOp::ROPE && root.rope_position_ids_node != UINT32_MAX) {
                ensureBoundaryParentEmitted(root.rope_position_ids_node, "RoPE position ids");
            }
            if (root.op == ExprOp::GEMM) {
                ensureBoundaryParentEmitted(root.aux, "aux");
                ensureScaleDependencyEmitted(root.alpha_node, "alpha");
                ensureScaleDependencyEmitted(root.beta_node, "beta");
            }
            if (isMatmulOp(root.op) && root.matmul_epilogue_aux != UINT32_MAX) {
                ensureBoundaryParentEmitted(root.matmul_epilogue_aux, "backward epilogue aux");
            }

            if (isScanOp(root.op)) {
                const uint32_t paired_node_idx = findPairedScanNode(expr, named_output.node_idx);
                auto paired_final_name_it = paired_node_idx == UINT32_MAX ? final_output_name_by_node.end()
                                                                          : final_output_name_by_node.find(paired_node_idx);
                if (paired_final_name_it != final_output_name_by_node.end() &&
                    node_output_value_id.find(paired_node_idx) == node_output_value_id.end()) {
                    const uint32_t first_value_id = next_value_id++;
                    const uint32_t second_value_id = next_value_id++;
                    node_output_value_id[named_output.node_idx] = first_value_id;
                    node_output_value_id[paired_node_idx] = second_value_id;
                    std::vector<RequestedStageOutput> requested_scan_outputs;
                    requested_scan_outputs.push_back(RequestedStageOutput{
                        .name = named_output.name,
                        .old_root_idx = named_output.node_idx,
                        .value_id = first_value_id,
                    });
                    requested_scan_outputs.push_back(RequestedStageOutput{
                        .name = paired_final_name_it->second,
                        .old_root_idx = paired_node_idx,
                        .value_id = second_value_id,
                    });
                    planned.stages.push_back(buildScanStage(expr, requested_scan_outputs, node_output_value_id));
                    planned.final_outputs.push_back(CompiledStageOutput{
                        .name = named_output.name,
                        .local_node_idx = UINT32_MAX,
                        .value_id = first_value_id,
                    });
                    continue;
                }
            }

            uint32_t stage_out_id = next_value_id++;
            node_output_value_id[named_output.node_idx] = stage_out_id;
            if (isReduceMinMaxBackwardOp(root.op)) {
                planned.stages.push_back(
                    buildReduceMinMaxBackwardStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isScanMinMaxBackwardOp(root.op)) {
                planned.stages.push_back(
                    buildScanMinMaxBackwardStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isSegmentedReduceOp(root.op)) {
                planned.stages.push_back(
                    buildSegmentedReductionStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isSegmentedBroadcastOp(root.op)) {
                planned.stages.push_back(
                    buildSegmentedBroadcastStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isRaggedConv1dCausalOp(root.op)) {
                planned.stages.push_back(
                    buildRaggedConv1dCausalStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isRaggedConv1dCausalBackwardDataOp(root.op)) {
                planned.stages.push_back(buildRaggedConv1dCausalBackwardDataStage(
                    expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isRaggedConv1dCausalBackwardFilterOp(root.op)) {
                planned.stages.push_back(buildRaggedConv1dCausalBackwardFilterStage(
                    expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isScanOp(root.op)) {
                planned.stages.push_back(
                    buildScanStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isSoftmaxOp(root.op)) {
                planned.stages.push_back(
                    buildSoftmaxStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isRmsNormOp(root.op)) {
                planned.stages.push_back(
                    buildRmsNormStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isDirectConv1dOp(root.op)) {
                planned.stages.push_back(
                    buildDirectConv1dStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isDirectConv1dBackwardOp(root.op)) {
                planned.stages.push_back(
                    buildDirectConv1dBackwardStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isLayerNormOp(root.op)) {
                planned.stages.push_back(
                    buildLayerNormStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isLayerNormBackwardOp(root.op)) {
                planned.stages.push_back(
                    buildLayerNormBackwardStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isRmsNormBackwardOp(root.op)) {
                planned.stages.push_back(
                    buildRmsNormBackwardStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isEmbeddingLookupOp(root.op)) {
                planned.stages.push_back(
                    buildEmbeddingLookupStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isMatmulOp(root.op)) {
                std::vector<PendingMatmulBgradOutput> bgrad_outputs = takePendingMatmulBgradOutputs(named_output.node_idx);
                planned.stages.push_back(
                    buildMatmulStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id, bgrad_outputs));
            } else if (isAttentionOp(root.op)) {
                planned.stages.push_back(
                    buildAttentionStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isAttentionBackwardOp(root.op)) {
                planned.stages.push_back(
                    buildAttentionBackwardStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isConvolutionBackwardOp(root.op)) {
                planned.stages.push_back(
                    buildConvolutionBackwardStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isConvolutionForwardOp(root.op)) {
                planned.stages.push_back(
                    buildConvolutionStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            } else if (isTransposeOp(root.op)) {
                throw std::runtime_error(
                    "Internal error: explicit transpose output was not lowered to fused tiled-transpose materialization.");
            } else {
                planned.stages.push_back(
                    buildReductionStage(expr, named_output.node_idx, stage_out_id, named_output.name, node_output_value_id));
            }

            planned.final_outputs.push_back(CompiledStageOutput{
                .name = named_output.name,
                .local_node_idx = UINT32_MAX,
                .value_id = stage_out_id,
            });
            continue;
        }

        std::unordered_set<uint32_t> forced_transpose_boundaries =
            collectUnsupportedLogicalTransposeBoundaries(expr, named_output.node_idx);
        for (uint32_t forced_transpose_idx : forced_transpose_boundaries) {
            emitForDependency(forced_transpose_idx);
        }

        std::unordered_set<uint32_t> region;
        const bool allow_internal_strided_view = root.op == ExprOp::RAGGED_VALUEWISE_EXTENT;
        collectFusableRegionStoppingAt(
            expr, named_output.node_idx, forced_transpose_boundaries, region, allow_internal_strided_view);

        std::unordered_set<uint32_t> boundary_nodes;
        collectBoundaryDependencies(expr, region, boundary_nodes);
        for (uint32_t boundary_root : boundary_nodes) {
            emitForDependency(boundary_root);
        }

        uint32_t out_id = next_value_id++;
        node_output_value_id[named_output.node_idx] = out_id;

        RequestedStageOutput requested_output{
            .name = named_output.name,
            .old_root_idx = named_output.node_idx,
            .value_id = out_id,
        };

        if (forced_transpose_boundaries.empty()) {
            std::unordered_set<uint32_t> dependency_value_ids;
            collectExternalValueIds(expr, region, node_output_value_id, dependency_value_ids);
            TerminalRaggedExtentSignature ragged_extent_signature = terminalRaggedExtentSignature(region);
            addOrMergeTerminalGroup(std::move(region),
                                    std::move(dependency_value_ids),
                                    requested_output,
                                    std::move(ragged_extent_signature));
        } else {
            std::vector<RequestedStageOutput> requested_outputs{requested_output};
            planned.stages.push_back(buildFusedStage(expr, region, requested_outputs, node_output_value_id));
        }

        planned.final_outputs.push_back(CompiledStageOutput{
            .name = named_output.name,
            .local_node_idx = UINT32_MAX,
            .value_id = out_id,
        });
    }

    for (size_t i = 0; i < terminal_groups.size(); ++i) {
        if (!terminal_groups[i].has_value()) {
            continue;
        }
        materializeTerminalGroup(i);
    }

    mergeLayerNormBackwardStages(planned.stages);
    mergeDirectConv1dBackwardStages(planned.stages);
    mergeRmsNormBackwardStages(planned.stages);
    mergeAttentionBackwardStages(planned.stages);

    // Planner invariant: every staged input must be either a root input, an
    // alias of an already-available value, or an output of an earlier stage.
    // Enforce this at compile/planning time so an ordering bug cannot escape as
    // the much less actionable runtime error "Missing input value for staged
    // execution plan."
    std::unordered_set<uint32_t> available_value_ids;
    available_value_ids.reserve(expr.numInputs() + planned.value_aliases.size() + planned.stages.size() * 2u);
    for (uint32_t input_slot = 0; input_slot < expr.numInputs(); ++input_slot) {
        available_value_ids.insert(input_slot);
    }

    auto makeAvailableAliases = [&]() {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const CompiledValueAlias& alias : planned.value_aliases) {
                if (available_value_ids.contains(alias.value_id) || !available_value_ids.contains(alias.source_value_id)) {
                    continue;
                }
                available_value_ids.insert(alias.value_id);
                changed = true;
            }
        }
    };

    makeAvailableAliases();
    for (size_t stage_idx = 0; stage_idx < planned.stages.size(); ++stage_idx) {
        const PhysicalExecutionStage& stage = planned.stages[stage_idx];
        makeAvailableAliases();
        for (uint32_t input_value_id : stage.input_value_ids) {
            if (!available_value_ids.contains(input_value_id)) {
                throw std::runtime_error(
                    "Internal error: staged execution plan is not topologically ordered. stage_idx=" +
                    std::to_string(stage_idx) + " stage_kind=" + std::to_string(static_cast<int>(stage.kind)) +
                    " missing_value_id=" + std::to_string(input_value_id));
            }
        }
        for (const CompiledStageOutput& output : stage.outputs) {
            available_value_ids.insert(output.value_id);
        }
    }
    makeAvailableAliases();
    for (const CompiledStageOutput& output : planned.final_outputs) {
        if (!available_value_ids.contains(output.value_id)) {
            throw std::runtime_error(
                "Internal error: staged execution plan final output is unavailable. output=" + output.name +
                " value_id=" + std::to_string(output.value_id));
        }
    }

    return planned;
}

std::vector<PhysicalExecutionStage> EquationCompiler::splitAtReductionBoundaries(const PhysicalOutputs& outputs) {
    return planExecution(outputs).stages;
}

detail::EquationCompilerPlanForTests detail::planEquationCompilerForTests(const PhysicalOutputs& outputs) {
    PlannedExecution planned = planExecution(outputs);
    return detail::EquationCompilerPlanForTests{
        .stages = std::move(planned.stages),
        .final_outputs = std::move(planned.final_outputs),
    };
}

std::shared_ptr<CompiledOutputs> EquationCompiler::compile(const PhysicalOutputs& outputs,
                                                           const EquationSignature& sig,
                                                           bool broadcast_support) {
    if (!outputs.expr) {
        throw std::runtime_error("Cannot compile Outputs with null expression graph.");
    }

    if (outputs.outputs.empty()) {
        throw std::runtime_error("Cannot compile Outputs with no requested outputs.");
    }

    ensureCudaContextCurrent(sig.device_num);

    auto compiled = std::make_shared<CompiledOutputs>();
    compiled->signature = sig;
    compiled->broadcast_support = broadcast_support;

    PlannedExecution planned = planExecution(outputs);
    compiled->stages.reserve(planned.stages.size());

    std::unordered_set<uint32_t> ragged_backward_retention_seed_value_ids;

    auto registerPaddedRaggedRepresentation = [&](uint32_t value_id,
                                                  uint32_t offsets_value_id,
                                                  const CompiledPaddedRaggedSequenceLayout& layout) {
        CompiledPaddedRaggedValueRepresentation representation;
        representation.offsets_value_id = offsets_value_id;
        representation.layout = layout;
        representation.width_capacities = makeRaggedConv1dWidthCapacities(layout.max_values_per_row);
        const uint64_t key = paddedRaggedRepresentationKey(value_id, offsets_value_id);
        auto [it, inserted] = compiled->padded_ragged_values.emplace(key, representation);
        if (!inserted && it->second != representation) {
            throw std::runtime_error(
                "A logical Expression value was assigned conflicting padded-ragged physical representations.");
        }
    };

    for (const PhysicalExecutionStage& stage : planned.stages) {
#ifdef THOR_DEBUG
        const size_t compiled_stage_begin = compiled->stages.size();
#endif
        std::shared_ptr<CompiledEquation> flat;
        std::shared_ptr<CompiledReduction> reduction;
        switch (stage.kind) {
            case PhysicalExecutionStage::Kind::FusedKernel:
                flat = compileFusedStage(stage, sig);
                compiled->stages.emplace_back(stage.expr,
                                              flat,
                                              stage.input_value_ids,
                                              stage.outputs,
                                              stage.parameter_fan_overrides,
                                              stage.logical_node_multiplicities);
                break;
            case PhysicalExecutionStage::Kind::CudaKernel: {
                if (stage.expr.cuda_kernel_expressions.size() != 1 || !stage.expr.cuda_kernel_expressions[0]) {
                    throw std::runtime_error("CudaKernel physical stage requires exactly one kernel spec.");
                }
                std::shared_ptr<const CudaKernelExpression> cuda_expr = stage.expr.cuda_kernel_expressions[0];
                std::shared_ptr<CompiledCudaKernel> compiled_kernel = cuda_expr->compile(sig.device_num);
                std::vector<DataType> output_dtypes;
                output_dtypes.reserve(stage.outputs.size());
                for (const CompiledStageOutput& output : stage.outputs) {
                    if (output.local_node_idx >= stage.expr.nodes.size()) {
                        throw std::runtime_error("CudaKernel physical stage output node index out of range.");
                    }
                    const ExprNode& node = stage.expr.nodes[output.local_node_idx];
                    if (!node.output_dtype.has_value()) {
                        throw std::runtime_error("CudaKernel physical stage output node missing dtype.");
                    }
                    output_dtypes.push_back(node.output_dtype.value());
                }
                compiled->stages.emplace_back(stage.expr,
                                              cuda_expr,
                                              compiled_kernel,
                                              output_dtypes,
                                              stage.input_value_ids,
                                              stage.outputs,
                                              stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Reduction:
                reduction = compileReduction(stage.expr);
                compiled->stages.emplace_back(reduction, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            case PhysicalExecutionStage::Kind::ArgMinMax: {
                std::shared_ptr<CompiledArgMinMax> arg_minmax = compileArgMinMax(stage.expr);
                compiled->stages.emplace_back(arg_minmax, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::SegmentedReduction: {
                std::shared_ptr<CompiledSegmentedReduction> segmented_reduction = compileSegmentedReduction(stage.expr);
                compiled->stages.emplace_back(segmented_reduction, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::SegmentedBroadcast: {
                std::shared_ptr<CompiledSegmentedBroadcast> segmented_broadcast = compileSegmentedBroadcast(stage.expr);
                compiled->stages.emplace_back(segmented_broadcast, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::RaggedConv1dCausal: {
                std::shared_ptr<CompiledRaggedConv1dCausal> ragged_conv1d = compileRaggedConv1dCausal(stage.expr);
                compiled->stages.emplace_back(ragged_conv1d, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                if (stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                    throw std::runtime_error(
                        "RaggedConv1dCausal compiler stage must have values, filter, offsets, and one output.");
                }
                const uint32_t offsets_value_id = stage.input_value_ids[2];
                registerPaddedRaggedRepresentation(
                    stage.input_value_ids[0], offsets_value_id, ragged_conv1d->padded_input_layout);
                registerPaddedRaggedRepresentation(
                    stage.outputs[0].value_id, offsets_value_id, ragged_conv1d->padded_output_layout);
                break;
            }
            case PhysicalExecutionStage::Kind::RaggedConv1dCausalBackwardData: {
                std::shared_ptr<CompiledRaggedConv1dCausalBackwardData> dgrad =
                    compileRaggedConv1dCausalBackwardData(stage.expr);
                compiled->stages.emplace_back(dgrad, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                if (stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                    throw std::runtime_error(
                        "RaggedConv1dCausalBackwardData compiler stage must have filter, grad_output, offsets, and one output.");
                }
                const uint32_t offsets_value_id = stage.input_value_ids[2];
                registerPaddedRaggedRepresentation(
                    stage.input_value_ids[1], offsets_value_id, dgrad->padded_grad_output_layout);
                registerPaddedRaggedRepresentation(stage.outputs[0].value_id, offsets_value_id, dgrad->padded_output_layout);
                ragged_backward_retention_seed_value_ids.insert(stage.outputs[0].value_id);
                break;
            }
            case PhysicalExecutionStage::Kind::RaggedConv1dCausalBackwardFilter: {
                std::shared_ptr<CompiledRaggedConv1dCausalBackwardFilter> wgrad =
                    compileRaggedConv1dCausalBackwardFilter(stage.expr);
                compiled->stages.emplace_back(wgrad, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                if (stage.input_value_ids.size() != 3 || stage.outputs.size() != 1) {
                    throw std::runtime_error(
                        "RaggedConv1dCausalBackwardFilter compiler stage must have input, grad_output, offsets, and one output.");
                }
                const uint32_t offsets_value_id = stage.input_value_ids[2];
                registerPaddedRaggedRepresentation(stage.input_value_ids[0], offsets_value_id, wgrad->padded_input_layout);
                registerPaddedRaggedRepresentation(
                    stage.input_value_ids[1], offsets_value_id, wgrad->padded_grad_output_layout);
                break;
            }
            case PhysicalExecutionStage::Kind::Scan: {
                std::shared_ptr<CompiledScan> scan = compileScan(stage.expr);
                compiled->stages.emplace_back(stage.expr, scan, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Softmax: {
                std::shared_ptr<CompiledSoftmax> softmax = compileSoftmax(stage.expr);
                compiled->stages.emplace_back(softmax, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::RmsNorm: {
                std::shared_ptr<CompiledRmsNorm> rms_norm = compileRmsNorm(stage.expr);
                compiled->stages.emplace_back(rms_norm, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::DirectConv1d: {
                std::shared_ptr<CompiledDirectConv1d> direct_conv1d = compileDirectConv1dStage(stage.expr);
                // A fold has no filter input.
                const size_t expected_inputs =
                    (direct_conv1d->fold ? 1u : 2u) + (direct_conv1d->hasBiasTensor() ? 1u : 0u) + (direct_conv1d->ragged() ? 1u : 0u);
                if (stage.input_value_ids.size() != expected_inputs || stage.outputs.size() != 1) {
                    throw std::runtime_error("DirectConv1d compiler stage input or output count does not match its compiled binding.");
                }
                compiled->stages.emplace_back(
                    stage.expr, direct_conv1d, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::DirectConv1dBackward: {
                std::shared_ptr<CompiledDirectConv1dBackward> backward = compileDirectConv1dBackwardStage(stage.expr);
                if (stage.input_value_ids.size() != backward->stageInputCount() || stage.outputs.empty() || stage.outputs.size() > 3) {
                    throw std::runtime_error("DirectConv1dBackward compiler stage input or output count does not match its compiled binding.");
                }
                compiled->stages.emplace_back(stage.expr, backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::LayerNorm: {
                std::shared_ptr<CompiledLayerNorm> layer_norm = compileLayerNorm(stage.expr);
                compiled->stages.emplace_back(layer_norm, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::LayerNormBackward: {
                std::shared_ptr<CompiledLayerNormBackward> backward = compileLayerNormBackward(stage.expr);
                compiled->stages.emplace_back(
                    stage.expr, backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::RmsNormBackward: {
                std::shared_ptr<CompiledRmsNormBackward> rms_norm_backward = compileRmsNormBackward(stage.expr);
                compiled->stages.emplace_back(
                    stage.expr, rms_norm_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::EmbeddingLookup: {
                std::shared_ptr<CompiledEmbeddingLookup> embedding_lookup = compileEmbeddingLookup(stage.expr);
                compiled->stages.emplace_back(embedding_lookup, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Matmul: {
                std::shared_ptr<CompiledMatmul> matmul = compileMatmul(stage.expr, stage.outputs);
                compiled->stages.emplace_back(matmul, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::InPlaceRope: {
                std::shared_ptr<CompiledInPlaceRope> in_place_rope = compileInPlaceRope(stage.expr, stage.outputs);
                compiled->stages.emplace_back(in_place_rope, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Attention: {
                std::shared_ptr<CompiledAttention> attention = compileAttention(stage.expr);
                compiled->stages.emplace_back(attention, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::AttentionBackward: {
                std::shared_ptr<CompiledAttentionBackward> attention_backward = compileAttentionBackward(stage.expr);
                compiled->stages.emplace_back(
                    stage.expr, attention_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::Convolution: {
                std::shared_ptr<CompiledConvolution> convolution = compileConvolution(stage.expr);
                compiled->stages.emplace_back(convolution, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::ConvolutionBackward: {
                std::shared_ptr<CompiledConvolutionBackward> convolution_backward = compileConvolutionBackward(stage.expr);
                compiled->stages.emplace_back(convolution_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::ReduceMinMaxBackward: {
                std::shared_ptr<CompiledReduceMinMaxBackward> reduce_minmax_backward = compileReduceMinMaxBackward(stage.expr);
                compiled->stages.emplace_back(reduce_minmax_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            case PhysicalExecutionStage::Kind::ScanMinMaxBackward: {
                std::shared_ptr<CompiledScanMinMaxBackward> scan_minmax_backward = compileScanMinMaxBackward(stage.expr);
                compiled->stages.emplace_back(scan_minmax_backward, stage.input_value_ids, stage.outputs, stage.parameter_fan_overrides);
                break;
            }
            default:
                throw std::runtime_error("Unknown stage kind in EquationCompiler::compile(PhysicalOutputs).");
        }
#ifdef THOR_DEBUG
        const ExpressionExecutionProvenance provenance = expressionExecutionProvenance(stage.expr);
        for (size_t compiled_stage_idx = compiled_stage_begin; compiled_stage_idx < compiled->stages.size();
             ++compiled_stage_idx) {
            compiled->stages[compiled_stage_idx].execution_provenance = provenance;
        }
#endif
    }

    // A pure RAGGED_VALUEWISE_EXTENT stage is metadata, not a
    // physical value transform. When its values operand already has a retained
    // padded representation, propagate that representation through the marker
    // so stamping can elide the identity kernel and defer packed materialization
    // until a genuine representation boundary.
    for (const CompiledExecutionStage& stage : compiled->stages) {
        if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || stage.outputs.size() != 1 ||
            stage.input_value_ids.empty()) {
            continue;
        }
        if (stage.outputs[0].local_node_idx >= stage.expr.nodes.size()) {
            continue;
        }
        const ExprNode& marker = stage.expr.nodes[stage.outputs[0].local_node_idx];
        if (marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT || marker.lhs >= stage.expr.nodes.size() ||
            marker.rhs >= stage.expr.nodes.size()) {
            continue;
        }
        size_t non_input_nodes = 0;
        for (const ExprNode& node : stage.expr.nodes) {
            if (node.op != ExprOp::INPUT) {
                ++non_input_nodes;
            }
        }
        if (non_input_nodes != 1) {
            continue;
        }
        const ExprNode& values_input = stage.expr.nodes[marker.lhs];
        const ExprNode& offsets_input = stage.expr.nodes[marker.rhs];
        if (values_input.op != ExprOp::INPUT || offsets_input.op != ExprOp::INPUT ||
            values_input.input_slot >= stage.input_value_ids.size() || offsets_input.input_slot >= stage.input_value_ids.size()) {
            continue;
        }
        const uint32_t source_value_id = stage.input_value_ids[values_input.input_slot];
        const uint32_t offsets_value_id = stage.input_value_ids[offsets_input.input_slot];
        const uint64_t source_key = paddedRaggedRepresentationKey(source_value_id, offsets_value_id);
        auto source_it = compiled->padded_ragged_values.find(source_key);
        if (source_it == compiled->padded_ragged_values.end()) {
            continue;
        }
        CompiledPaddedRaggedValueRepresentation propagated = source_it->second;
        const uint64_t output_key = paddedRaggedRepresentationKey(stage.outputs[0].value_id, offsets_value_id);
        auto existing_it = compiled->padded_ragged_values.find(output_key);
        if (existing_it == compiled->padded_ragged_values.end()) {
            compiled->padded_ragged_values.emplace(output_key, std::move(propagated));
        } else if (existing_it->second != propagated) {
            throw std::runtime_error("Extent-marker output already has a conflicting padded-ragged representation.");
        }
        if (ragged_backward_retention_seed_value_ids.contains(source_value_id)) {
            // Preserve the dgrad output's authoritative backward-region seed across a pure
            // runtime-extent marker in case planning materializes that marker as
            // its own metadata stage instead of fusing it into the derivative.
            ragged_backward_retention_seed_value_ids.insert(stage.outputs[0].value_id);
        }
    }

    // Retain padded-ragged physical values through shape-preserving
    // active-local fused regions that are semantically connected to a ragged
    // Conv1D or ragged Conv1D dgrad. Forward and backward deliberately share
    // one physical contract: inactive tails are undefined, and no sanitation is
    // required because an active output never observes another logical element.
    //
    // Representation *capability* alone is not enough to anchor a stage: a
    // packed root may feed both a ragged branch and an ordinary dense branch.
    // The seed therefore comes from a candidate output that is already a
    // Conv1D padded value (including a Conv1D input produced by the candidate),
    // or from an explicit RAGGED_VALUEWISE_EXTENT output marker. We then walk
    // backward only through candidate fused producers. Runtime stamping still
    // validates actual operand shapes, so bias/scalar producer branches that
    // are reached by this conservative graph walk simply remain packed.
    struct PaddedPointwiseInfo {
        std::optional<uint32_t> marker_offsets_value_id;
        uint64_t marker_elements_per_value = 0;
    };
    // Retained padded pointwise contract. This list describes *physical locality*,
    // not differentiability: every output element produced by one of these ops
    // depends only on values at the same logical element (plus scalar/channel
    // broadcasts). Forward regions use that property; backward regions deliberately
    // reuses the exact same property for autodiff-generated local derivatives.
    // Reductions, normalization, scans, views that change element identity, and
    // other neighborhood/partition-observing operations must remain boundaries.
    auto retainedPaddedRaggedActiveLocalOp = [](ExprOp op) {
        switch (op) {
            case ExprOp::INPUT:
            case ExprOp::RUNTIME_SCALAR:
            case ExprOp::TENSOR_RUNTIME_SCALAR:
            case ExprOp::SCALAR_FP:
            case ExprOp::ADD:
            case ExprOp::SUB:
            case ExprOp::MUL:
            case ExprOp::DIV:
            case ExprOp::POW:
            case ExprOp::EQUAL:
            case ExprOp::NOT_EQUAL:
            case ExprOp::LESS:
            case ExprOp::LESS_EQUAL:
            case ExprOp::GREATER:
            case ExprOp::GREATER_EQUAL:
            case ExprOp::LOGICAL_AND:
            case ExprOp::LOGICAL_OR:
            case ExprOp::LOGICAL_NOT:
            case ExprOp::CAST:
            case ExprOp::WHERE:
            case ExprOp::NEG:
            case ExprOp::ABS:
            case ExprOp::CEIL:
            case ExprOp::FLOOR:
            case ExprOp::ROUND:
            case ExprOp::TRUNC:
            case ExprOp::SIN:
            case ExprOp::COS:
            case ExprOp::TAN:
            case ExprOp::ASIN:
            case ExprOp::ACOS:
            case ExprOp::ATAN:
            case ExprOp::SINH:
            case ExprOp::COSH:
            case ExprOp::ASINH:
            case ExprOp::ACOSH:
            case ExprOp::ATANH:
            case ExprOp::ERF:
            case ExprOp::ERFC:
            case ExprOp::ERFCX:
            case ExprOp::ERFINV:
            case ExprOp::ERFCINV:
            case ExprOp::TGAMMA:
            case ExprOp::LGAMMA:
            case ExprOp::DIGAMMA:
            case ExprOp::EXP:
            case ExprOp::EXPM1:
            case ExprOp::EXP2:
            case ExprOp::EXP10:
            case ExprOp::LN:
            case ExprOp::LOG1P:
            case ExprOp::LOG2:
            case ExprOp::LOG10:
            case ExprOp::SQRT:
            case ExprOp::TANH:
            case ExprOp::NORMCDF:
            case ExprOp::MIN:
            case ExprOp::MAX:
            case ExprOp::MIN_GRAD_LEFT:
            case ExprOp::MIN_GRAD_RIGHT:
            case ExprOp::MAX_GRAD_LEFT:
            case ExprOp::MAX_GRAD_RIGHT:
            case ExprOp::RAGGED_VALUEWISE_EXTENT:
                return true;
            default:
                return false;
        }
    };

    std::vector<std::optional<PaddedPointwiseInfo>> padded_pointwise_info(compiled->stages.size());
    std::unordered_map<uint32_t, uint32_t> t8b_candidate_producer_by_value_id;
    for (uint32_t stage_idx = 0; stage_idx < compiled->stages.size(); ++stage_idx) {
        const CompiledExecutionStage& stage = compiled->stages[stage_idx];
        if (stage.kind != CompiledExecutionStage::Kind::FusedKernel || !stage.flat || stage.outputs.size() != 1) {
            continue;
        }
        bool supported = true;
        size_t value_ops = 0;
        for (const ExprNode& node : stage.expr.nodes) {
            if (!retainedPaddedRaggedActiveLocalOp(node.op)) {
                supported = false;
                break;
            }
            if (node.op != ExprOp::INPUT && node.op != ExprOp::RUNTIME_SCALAR &&
                node.op != ExprOp::TENSOR_RUNTIME_SCALAR && node.op != ExprOp::SCALAR_FP &&
                node.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
                ++value_ops;
            }
        }
        // A pure extent marker remains metadata and must not turn into a
        // physical pointwise launch.
        if (!supported || value_ops == 0) {
            continue;
        }

        PaddedPointwiseInfo info;
        for (const CompiledStageOutput& output : stage.outputs) {
            if (output.local_node_idx >= stage.expr.nodes.size()) {
                supported = false;
                break;
            }
            const ExprNode& marker = stage.expr.nodes[output.local_node_idx];
            if (marker.op != ExprOp::RAGGED_VALUEWISE_EXTENT) {
                continue;
            }
            if (marker.rhs >= stage.expr.nodes.size()) {
                supported = false;
                break;
            }
            const ExprNode& offsets_input = stage.expr.nodes[marker.rhs];
            if (offsets_input.op != ExprOp::INPUT || offsets_input.input_slot >= stage.input_value_ids.size() ||
                marker.ragged_runtime_elements_per_value == 0) {
                supported = false;
                break;
            }
            const uint32_t offsets_value_id = stage.input_value_ids[offsets_input.input_slot];
            if (!info.marker_offsets_value_id.has_value()) {
                info.marker_offsets_value_id = offsets_value_id;
                info.marker_elements_per_value = marker.ragged_runtime_elements_per_value;
            } else if (info.marker_offsets_value_id.value() != offsets_value_id ||
                       info.marker_elements_per_value != marker.ragged_runtime_elements_per_value) {
                supported = false;
                break;
            }
        }
        if (!supported) {
            continue;
        }
        padded_pointwise_info[stage_idx] = info;
        for (const CompiledStageOutput& output : stage.outputs) {
            t8b_candidate_producer_by_value_id.emplace(output.value_id, stage_idx);
        }
    }

    auto samePaddedStructuralLayout = [](const CompiledPaddedRaggedValueRepresentation& lhs,
                                      const CompiledPaddedRaggedValueRepresentation& rhs) {
        return lhs.offsets_value_id == rhs.offsets_value_id &&
               lhs.layout.offset_dtype == rhs.layout.offset_dtype &&
               lhs.layout.batch_size == rhs.layout.batch_size &&
               lhs.layout.max_total_values == rhs.layout.max_total_values &&
               lhs.layout.max_values_per_row == rhs.layout.max_values_per_row &&
               lhs.layout.channels == rhs.layout.channels &&
               lhs.width_capacities == rhs.width_capacities;
    };
    auto representationWithDType = [](const CompiledPaddedRaggedValueRepresentation& anchor, DataType dtype) {
        CompiledPaddedRaggedValueRepresentation result = anchor;
        result.layout.values_dtype = dtype;
        return result;
    };
    auto representationForValueAndOffsets = [&](uint32_t value_id, uint32_t offsets_value_id)
        -> std::optional<CompiledPaddedRaggedValueRepresentation> {
        auto it = compiled->padded_ragged_values.find(paddedRaggedRepresentationKey(value_id, offsets_value_id));
        if (it == compiled->padded_ragged_values.end()) {
            return std::nullopt;
        }
        return it->second;
    };
    auto uniqueOutputSeed = [&](const CompiledExecutionStage& stage)
        -> std::optional<CompiledPaddedRaggedValueRepresentation> {
        std::optional<CompiledPaddedRaggedValueRepresentation> seed;
        for (const CompiledStageOutput& output : stage.outputs) {
            const uint64_t prefix = static_cast<uint64_t>(output.value_id) << 32U;
            for (const auto& [key, representation] : compiled->padded_ragged_values) {
                if ((key & 0xffffffff00000000ULL) != prefix) {
                    continue;
                }
                if (!seed.has_value()) {
                    seed = representation;
                } else if (!samePaddedStructuralLayout(seed.value(), representation)) {
                    // One logical output participates in multiple incompatible
                    // row partitions. Keep this producer packed and let each
                    // downstream ragged region establish its own entry adapter.
                    return std::nullopt;
                }
            }
        }
        return seed;
    };

    struct PaddedPointwiseDesiredStage {
        uint32_t offsets_value_id = UINT32_MAX;
        CompiledPaddedRaggedValueRepresentation anchor;
        bool blocked = false;
    };
    std::vector<std::optional<PaddedPointwiseDesiredStage>> desired(compiled->stages.size());
    auto offsetsInputIsStructuralOnly = [](const CompiledExecutionStage& stage, uint32_t offsets_value_id) {
        std::unordered_set<uint32_t> offsets_input_nodes;
        for (uint32_t node_idx = 0; node_idx < stage.expr.nodes.size(); ++node_idx) {
            const ExprNode& node = stage.expr.nodes[node_idx];
            if (node.op == ExprOp::INPUT && node.input_slot < stage.input_value_ids.size() &&
                stage.input_value_ids[node.input_slot] == offsets_value_id) {
                offsets_input_nodes.insert(node_idx);
            }
        }
        for (const ExprNode& node : stage.expr.nodes) {
            const bool structural_marker_rhs =
                node.op == ExprOp::RAGGED_VALUEWISE_EXTENT && offsets_input_nodes.contains(node.rhs);
            if (offsets_input_nodes.contains(node.lhs) || offsets_input_nodes.contains(node.aux) ||
                (offsets_input_nodes.contains(node.rhs) && !structural_marker_rhs)) {
                return false;
            }
        }
        return true;
    };
    auto mergeDesired = [&](uint32_t stage_idx, const CompiledPaddedRaggedValueRepresentation& anchor) {
        if (stage_idx >= desired.size() || !padded_pointwise_info[stage_idx].has_value()) {
            return false;
        }
        const CompiledExecutionStage& stage = compiled->stages[stage_idx];
        if (!offsetsInputIsStructuralOnly(stage, anchor.offsets_value_id)) {
            return false;
        }
        const PaddedPointwiseInfo& info = padded_pointwise_info[stage_idx].value();
        if (info.marker_offsets_value_id.has_value() && info.marker_offsets_value_id.value() != anchor.offsets_value_id) {
            return false;
        }
        if (info.marker_elements_per_value != 0 && info.marker_elements_per_value != anchor.layout.channels) {
            return false;
        }
        if (!desired[stage_idx].has_value()) {
            desired[stage_idx] = PaddedPointwiseDesiredStage{anchor.offsets_value_id, anchor, false};
            return true;
        }
        PaddedPointwiseDesiredStage& existing = desired[stage_idx].value();
        if (existing.blocked) {
            return false;
        }
        if (!samePaddedStructuralLayout(existing.anchor, anchor)) {
            // Valid graph, but this fused producer feeds incompatible ragged
            // partitions. It is a representation boundary, not an error.
            existing.blocked = true;
            return true;
        }
        return false;
    };

    // Seed from outputs that were already assigned a padded representation by
    // a ragged Conv1D. A root input may have such capability too, but roots are never
    // candidate stage outputs, which avoids accidentally converting an ordinary
    // dense branch just because the same input also feeds a ragged Conv1D.
    for (uint32_t stage_idx = 0; stage_idx < compiled->stages.size(); ++stage_idx) {
        if (!padded_pointwise_info[stage_idx].has_value()) {
            continue;
        }
        const CompiledExecutionStage& stage = compiled->stages[stage_idx];
        std::optional<CompiledPaddedRaggedValueRepresentation> seed = uniqueOutputSeed(stage);
        if (!seed.has_value() && padded_pointwise_info[stage_idx]->marker_offsets_value_id.has_value()) {
            const uint32_t offsets_value_id = padded_pointwise_info[stage_idx]->marker_offsets_value_id.value();
            for (uint32_t input_value_id : stage.input_value_ids) {
                std::optional<CompiledPaddedRaggedValueRepresentation> candidate =
                    representationForValueAndOffsets(input_value_id, offsets_value_id);
                if (!candidate.has_value()) {
                    continue;
                }
                if (!seed.has_value()) {
                    seed = candidate;
                } else if (!samePaddedStructuralLayout(seed.value(), candidate.value())) {
                    seed.reset();
                    break;
                }
            }
        }
        if (!seed.has_value()) {
            // A ragged Conv1D dgrad output is an authoritative retained
            // backward value. Allow an immediately consuming active-local stage
            // to inherit that representation even when the pointwise result is
            // itself the public gradient and therefore has no downstream Conv1D
            // input to seed it. Restrict this seed to dgrad outputs so an ordinary
            // dense branch that merely shares a root input with a ragged Conv1D
            // cannot become padded by capability alone.
            std::optional<CompiledPaddedRaggedValueRepresentation> dgrad_seed;
            bool incompatible_dgrad_seeds = false;
            for (uint32_t input_value_id : stage.input_value_ids) {
                if (!ragged_backward_retention_seed_value_ids.contains(input_value_id)) {
                    continue;
                }
                const uint64_t prefix = static_cast<uint64_t>(input_value_id) << 32U;
                for (const auto& [key, representation] : compiled->padded_ragged_values) {
                    if ((key & 0xffffffff00000000ULL) != prefix) {
                        continue;
                    }
                    if (!dgrad_seed.has_value()) {
                        dgrad_seed = representation;
                    } else if (!samePaddedStructuralLayout(dgrad_seed.value(), representation)) {
                        incompatible_dgrad_seeds = true;
                    }
                }
            }
            if (!incompatible_dgrad_seeds) {
                seed = dgrad_seed;
            }
        }
        if (seed.has_value()) {
            (void)mergeDesired(stage_idx, seed.value());
        }
    }

    // Walk backward through candidate pointwise producers so a chain immediately
    // before Conv1D can remain in the same physical region. The propagated
    // representation is only a capability; stamping still checks the actual
    // tensor shape and leaves bias/scalar producer branches packed.
    auto propagateDesiredPaddedLayoutsBackward = [&]() {
        bool any_changed = false;
        bool changed = true;
        while (changed) {
            changed = false;
            for (uint32_t stage_idx = 0; stage_idx < compiled->stages.size(); ++stage_idx) {
                if (!desired[stage_idx].has_value() || desired[stage_idx]->blocked) {
                    continue;
                }
                const CompiledExecutionStage& stage = compiled->stages[stage_idx];
                for (uint32_t input_value_id : stage.input_value_ids) {
                    auto producer_it = t8b_candidate_producer_by_value_id.find(input_value_id);
                    if (producer_it == t8b_candidate_producer_by_value_id.end()) {
                        continue;
                    }
                    const bool merged = mergeDesired(producer_it->second, desired[stage_idx]->anchor);
                    changed |= merged;
                    any_changed |= merged;
                }
            }
        }
        return any_changed;
    };
    (void)propagateDesiredPaddedLayoutsBackward();

    // Materialize the retained active-local compatibility region. Normalization is an explicit
    // representation boundary because the current cuDNN RMSNorm/LayerNorm plans reject
    // the strided normalized feature dimension exposed by retained [B,C,1,W] storage.
    auto materializeDesiredPaddedCapabilities = [&]() {
        bool changed = false;
        for (uint32_t stage_idx = 0; stage_idx < compiled->stages.size(); ++stage_idx) {
            if (!desired[stage_idx].has_value() || desired[stage_idx]->blocked) continue;
            const CompiledExecutionStage& stage = compiled->stages[stage_idx];
            const PaddedPointwiseDesiredStage& stage_desired = desired[stage_idx].value();
            for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
                CompiledPaddedRaggedValueRepresentation representation =
                    representationWithDType(stage_desired.anchor, stage.outputDType(output_idx));
                const uint64_t key =
                    paddedRaggedRepresentationKey(stage.outputs[output_idx].value_id, stage_desired.offsets_value_id);
                auto existing_it = compiled->padded_ragged_values.find(key);
                if (existing_it == compiled->padded_ragged_values.end()) {
                    compiled->padded_ragged_values.emplace(key, std::move(representation));
                    changed = true;
                } else if (existing_it->second != representation) {
                    throw std::runtime_error(
                        "Retained pointwise output has a conflicting padded-ragged representation.");
                }
            }
        }
        return changed;
    };
    (void)materializeDesiredPaddedCapabilities();

    auto insertPaddedRepresentation = [&](uint32_t value_id,
                                       const CompiledPaddedRaggedValueRepresentation& representation) {
        const uint64_t key = paddedRaggedRepresentationKey(value_id, representation.offsets_value_id);
        auto [it, inserted] = compiled->padded_ragged_values.emplace(key, representation);
        if (!inserted && it->second != representation) {
            throw std::runtime_error(
                "Encountered conflicting padded-ragged physical representations for one logical value.");
        }
    };

    for (uint32_t stage_idx = 0; stage_idx < compiled->stages.size(); ++stage_idx) {
        if (!desired[stage_idx].has_value() || desired[stage_idx]->blocked) {
            continue;
        }
        const CompiledExecutionStage& stage = compiled->stages[stage_idx];
        const PaddedPointwiseDesiredStage& stage_desired = desired[stage_idx].value();
        if (stage.flat->input_dtypes.size() != stage.input_value_ids.size()) {
            throw std::runtime_error("Fused stage input dtype metadata is inconsistent.");
        }
        for (size_t output_idx = 0; output_idx < stage.outputs.size(); ++output_idx) {
            insertPaddedRepresentation(
                stage.outputs[output_idx].value_id,
                representationWithDType(stage_desired.anchor, stage.outputDType(output_idx)));
        }
        compiled->padded_ragged_fused_stage_offsets.emplace(stage_idx, stage_desired.offsets_value_id);
    }


    compiled->final_outputs = std::move(planned.final_outputs);
    compiled->value_aliases = std::move(planned.value_aliases);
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
