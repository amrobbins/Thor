#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"

#include "Utilities/Common/CudnnExecutionWorkspace.h"
#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnRaggedAttentionMetadata.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"

#include <algorithm>
#include <array>
#ifdef THOR_DEBUG
#include <atomic>
#endif
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include <cuda_runtime.h>
#include <cudnn_frontend.h>

using namespace ThorImplementation;
using namespace std;

namespace {

#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
// Only in the explicit G4-C3 diagnostic build. The symbols come from the
// opt-in LD_PRELOAD probe; a normal production build contains none of this.
extern "C" {
void thor_sdpa_host_alloc_enter_cudnn(int phase) __attribute__((weak));
void thor_sdpa_host_alloc_leave_cudnn(int phase) __attribute__((weak));
void thor_sdpa_host_alloc_set_cudnn_stage(int phase, int stage) __attribute__((weak));
}
class ScopedCudnnSdpaAllocationAudit final {
   public:
    explicit ScopedCudnnSdpaAllocationAudit(int phase) noexcept : phase_(phase) {
        if (thor_sdpa_host_alloc_enter_cudnn)
            thor_sdpa_host_alloc_enter_cudnn(phase_);
    }
    ~ScopedCudnnSdpaAllocationAudit() {
        if (thor_sdpa_host_alloc_leave_cudnn)
            thor_sdpa_host_alloc_leave_cudnn(phase_);
    }
    ScopedCudnnSdpaAllocationAudit(const ScopedCudnnSdpaAllocationAudit&) = delete;
    ScopedCudnnSdpaAllocationAudit& operator=(const ScopedCudnnSdpaAllocationAudit&) = delete;
   private:
    int phase_;
};
#endif

// Stages for opt-in G4-C4 allocation attribution only; normal builds have
// neither these calls nor any additional execution-path work.
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
void setCudnnAllocationAuditStage(int phase, int stage) noexcept {
    if (thor_sdpa_host_alloc_set_cudnn_stage)
        thor_sdpa_host_alloc_set_cudnn_stage(phase, stage);
}
#endif

constexpr int64_t UID_Q = 10;
constexpr int64_t UID_K = 11;
constexpr int64_t UID_V = 12;
constexpr int64_t UID_O = 13;
constexpr int64_t UID_STATS = 14;
constexpr int64_t UID_BIAS = 15;
constexpr int64_t UID_DBIA = 16;
constexpr int64_t UID_DO = 17;
constexpr int64_t UID_DQ = 18;
constexpr int64_t UID_DK = 19;
constexpr int64_t UID_DV = 20;
constexpr int64_t UID_SEQ_Q = 21;
constexpr int64_t UID_SEQ_KV = 22;
constexpr int64_t UID_RAGGED_Q = 23;
constexpr int64_t UID_RAGGED_K = 24;
constexpr int64_t UID_RAGGED_V = 25;
constexpr int64_t UID_RAGGED_O = 26;
constexpr int64_t UID_RAGGED_DO = 27;
constexpr int64_t UID_RAGGED_DQ = 28;
constexpr int64_t UID_RAGGED_DK = 29;
constexpr int64_t UID_RAGGED_DV = 30;
constexpr int64_t UID_DROPOUT_SEED = 31;
constexpr int64_t UID_DROPOUT_OFFSET = 32;
constexpr int64_t UID_DROPOUT_MASK = 33;
constexpr int64_t UID_DROPOUT_SCALE = 34;
constexpr int64_t UID_PAGE_TABLE_K = 35;
constexpr int64_t UID_PAGE_TABLE_V = 36;
constexpr int64_t UID_DESCALE_Q = 40;
constexpr int64_t UID_DESCALE_K = 41;
constexpr int64_t UID_DESCALE_V = 42;
constexpr int64_t UID_DESCALE_S = 43;
constexpr int64_t UID_DESCALE_O = 44;
constexpr int64_t UID_DESCALE_DO = 45;
constexpr int64_t UID_DESCALE_DP = 46;
constexpr int64_t UID_SCALE_S = 50;
constexpr int64_t UID_SCALE_O = 51;
constexpr int64_t UID_SCALE_DQ = 52;
constexpr int64_t UID_SCALE_DK = 53;
constexpr int64_t UID_SCALE_DV = 54;
constexpr int64_t UID_SCALE_DP = 55;
constexpr int64_t UID_AMAX_S = 60;
constexpr int64_t UID_AMAX_O = 61;
constexpr int64_t UID_AMAX_DQ = 62;
constexpr int64_t UID_AMAX_DK = 63;
constexpr int64_t UID_AMAX_DV = 64;
constexpr int64_t UID_AMAX_DP = 65;

#ifdef THOR_DEBUG
struct AttentionTestExecutionCounters {
    uint32_t forwardCalls{0};
    uint32_t backwardCalls{0};
};

AttentionTestExecutionCounters& attentionTestExecutionCounters() {
    static AttentionTestExecutionCounters counters;
    return counters;
}
#endif

void throwInvalidAttention(const string& message) { throw invalid_argument("Invalid cuDNN attention descriptor: " + message); }

bool envFlagEnabled(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::string_view(value) == "1";
}

bool experimentalCudnnAttentionSupportSurfaceProbeEnabled() {
    return envFlagEnabled("THOR_EXPERIMENTAL_CUDNN_ATTENTION_SUPPORT_SURFACE") ||
           envFlagEnabled("THOR_RUN_EXPERIMENTAL_CUDNN_ATTENTION_SUPPORT_SURFACE") ||
           envFlagEnabled("THOR_RUN_EXPERIMENTAL_CUDNN_FP8_ATTENTION_SUPPORT_SURFACE");
}

bool experimentalCudnnRaggedBiasBackwardProbeEnabled() {
    const char* value = std::getenv("THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD");
    return (value != nullptr && std::string_view(value) == "1") || experimentalCudnnAttentionSupportSurfaceProbeEnabled();
}

vector<int64_t> asInt64(const vector<uint64_t>& values) {
    vector<int64_t> converted;
    converted.reserve(values.size());
    for (uint64_t value : values) {
        if (value > static_cast<uint64_t>(numeric_limits<int64_t>::max()))
            throwInvalidAttention("tensor dimension is too large for cuDNN Frontend int64 dimensions");
        converted.push_back(static_cast<int64_t>(value));
    }
    return converted;
}

// Runtime shape checks must not materialize new vectors for every cuDNN
// execution. Tensor exposes its immutable dimensions by const reference, and
// descriptor dimensions are already int64. Retain the historical overflow
// validation performed by asInt64(), including on shape-mismatch paths.
bool matchesInt64Dimensions(const vector<uint64_t>& actual, const vector<int64_t>& expected) {
    for (uint64_t value : actual) {
        if (value > static_cast<uint64_t>(numeric_limits<int64_t>::max()))
            throwInvalidAttention("tensor dimension is too large for cuDNN Frontend int64 dimensions");
    }
    if (actual.size() != expected.size())
        return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (static_cast<int64_t>(actual[i]) != expected[i])
            return false;
    }
    return true;
}

string joinInts(const vector<int64_t>& values) {
    ostringstream out;
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0)
            out << ',';
        out << values[i];
    }
    out << ']';
    return out.str();
}

void appendSpec(ostringstream& out, string_view name, const AttentionTensorSpec& spec) {
    out << name << ".dim=" << joinInts(spec.dimensions) << ';';
    out << name << ".stride=" << joinInts(spec.strides) << ';';
    out << name << ".dtype=" << TensorDescriptor::getElementTypeName(spec.dataType) << ';';
    out << name << ".ragged=" << spec.ragged << ';';
    out << name << ".packedT=" << spec.raggedPackedTokenCapacity << ';';
}

bool isFp8(DataType dtype) {
    return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2;
}

bool isFp16OrBf16(DataType dtype) {
    return dtype == DataType::FP16 || dtype == DataType::BF16;
}

bool hasBshdPackedStrides(const AttentionTensorSpec& spec) {
    if (spec.dimensions.size() != 4 || spec.strides.size() != 4)
        return false;
    const int64_t heads = spec.dimensions.at(1);
    const int64_t sequenceLength = spec.dimensions.at(2);
    const int64_t headDim = spec.dimensions.at(3);
    return spec.strides == vector<int64_t>{sequenceLength * heads * headDim, headDim, heads * headDim, 1};
}

int64_t semanticMaxTotalTokens(const AttentionTensorSpec& spec, string_view name) {
    if (spec.dimensions.size() != 4 || spec.dimensions[0] <= 0 || spec.dimensions[2] <= 0) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) +
                               "' requires positive semantic B and S dimensions.");
    }
    const int64_t batch = spec.dimensions[0];
    const int64_t sequenceLength = spec.dimensions[2];
    if (batch > numeric_limits<int64_t>::max() / sequenceLength) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) +
                               "' B*S capacity exceeds int64_t range.");
    }
    const int64_t semanticCapacity = batch * sequenceLength;
    if (!spec.ragged || spec.raggedPackedTokenCapacity == 0) {
        return semanticCapacity;
    }
    if (spec.raggedPackedTokenCapacity < 0) {
        throw invalid_argument(string("cuDNN ragged attention tensor '") + string(name) +
                               "' packed token capacity must be non-negative.");
    }
    // Packed storage may be deliberately over-provisioned. cuDNN's
    // max_total_seq_len is a logical token bound, so cap it by B*S_max.
    return min(spec.raggedPackedTokenCapacity, semanticCapacity);
}

void requireInitialized(const Tensor& tensor, string_view name) {
    if (!tensor.isInitialized())
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' is uninitialized");
}

void requireGpuTensor(const Tensor& tensor, string_view name, int gpuNum) {
    requireInitialized(tensor, name);
    const TensorPlacement placement = tensor.getPlacement();
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU)
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' must be on GPU memory");
    if (placement.getDeviceNum() != gpuNum)
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' is on GPU " + to_string(placement.getDeviceNum()) +
                               " but stream is on GPU " + to_string(gpuNum));
}

void requireOptionalGpuTensor(const optional<Tensor>& tensor, string_view name, int gpuNum) {
    if (!tensor.has_value())
        throw invalid_argument(string("cuDNN attention requires optional tensor '") + string(name) + "' but it was not provided");
    requireGpuTensor(tensor.value(), name, gpuNum);
}

// True when the spec's semantic [B,H,S,D] dimensions and strides describe this tensor's storage in another axis
// order (a BSHD tensor described to cuDNN as BHSD): every (extent, stride) pair of the tensor is one of the spec's.
// Extent-1 axes carry no stride information and are skipped.
bool specDescribesTensorLayout(const Tensor& tensor, const AttentionTensorSpec& spec) {
    const vector<uint64_t>& dims = tensor.getDimensionsRef();
    if (dims.size() != 4 || spec.dimensions.size() != 4 || spec.strides.size() != 4) {
        return false;
    }
    const vector<uint64_t> strides = tensor.getStridesElements();
    array<pair<int64_t, int64_t>, 4> actual{};
    array<pair<int64_t, int64_t>, 4> expected{};
    size_t actualCount = 0;
    size_t expectedCount = 0;
    for (size_t i = 0; i < 4; ++i) {
        if (dims[i] > static_cast<uint64_t>(numeric_limits<int64_t>::max()) ||
            strides[i] > static_cast<uint64_t>(numeric_limits<int64_t>::max()))
            throwInvalidAttention("tensor dimension or stride is too large for cuDNN Frontend int64 dimensions");
        if (dims[i] != 1) actual[actualCount++] = {static_cast<int64_t>(dims[i]), static_cast<int64_t>(strides[i])};
        if (spec.dimensions[i] != 1) expected[expectedCount++] = {spec.dimensions[i], spec.strides[i]};
    }
    if (actualCount != expectedCount) {
        return false;
    }
    sort(actual.begin(), actual.begin() + actualCount);
    sort(expected.begin(), expected.begin() + expectedCount);
    return equal(actual.begin(), actual.begin() + actualCount, expected.begin());
}

void requireTensorMatchesSpec(const Tensor& tensor, const AttentionTensorSpec& spec, string_view name) {
    requireInitialized(tensor, name);
    if (tensor.getDataType() != spec.dataType) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected " +
                               TensorDescriptor::getElementTypeName(spec.dataType) + ", got " +
                               TensorDescriptor::getElementTypeName(tensor.getDataType()));
    }
    const vector<uint64_t>& dims = tensor.getDimensionsRef();
    if (spec.ragged) {
        if (spec.dimensions.size() != 4) {
            throw invalid_argument(string("cuDNN ragged attention tensor '") + string(name) + "' descriptor must be rank 4.");
        }
        const int64_t packedTokenCapacity =
            spec.raggedPackedTokenCapacity > 0 ? spec.raggedPackedTokenCapacity
                                               : semanticMaxTotalTokens(spec, name);
        // Check both legal representations without constructing packed-shape
        // vectors on the successful execution path.
        const bool logicalShape = matchesInt64Dimensions(dims, spec.dimensions) || specDescribesTensorLayout(tensor, spec);
        const bool packedShape = dims.size() == 3 &&
                                 static_cast<int64_t>(dims[0]) == packedTokenCapacity &&
                                 static_cast<int64_t>(dims[1]) == spec.dimensions[1] &&
                                 static_cast<int64_t>(dims[2]) == spec.dimensions[3];
        if (!logicalShape && !packedShape) {
            const vector<int64_t> expectedPacked{packedTokenCapacity, spec.dimensions[1], spec.dimensions[3]};
            throw invalid_argument(string("cuDNN ragged attention tensor '") + string(name) +
                                   "' dimension mismatch. Expected BSHD " + joinInts(spec.dimensions) + " or packed THD " +
                                   joinInts(expectedPacked) + ", got " + joinInts(asInt64(dims)));
        }
    } else if (!matchesInt64Dimensions(dims, spec.dimensions) && !specDescribesTensorLayout(tensor, spec)) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts(spec.dimensions) + " (or a tensor whose layout those dimensions and strides " +
                               "describe), got " + joinInts(asInt64(dims)));
    }
}

void requireFp8ScaleScalarMatchesDescriptor(const Tensor& scalar, string_view name) {
    requireInitialized(scalar, name);
    if (scalar.getDataType() != DataType::FP32) {
        throw invalid_argument(string("cuDNN FP8 attention scalar '") + string(name) + "' dtype mismatch. Expected FP32, got " +
                               TensorDescriptor::getElementTypeName(scalar.getDataType()));
    }
    const vector<uint64_t>& dims = scalar.getDimensionsRef();
    if (dims.size() != 4 || dims[0] != 1 || dims[1] != 1 || dims[2] != 1 || dims[3] != 1) {
        throw invalid_argument(string("cuDNN FP8 attention scalar '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts({1, 1, 1, 1}) + ", got " + joinInts(asInt64(dims)));
    }
}

// Additive bias is a score-space tensor, not a packed/ragged tensor. Even when Q/K/V/O use ragged THD storage,
// the bias is indexed by local logical sequence coordinates over the descriptor's max sequence domain.
// cuDNN's primary SDPA forward path supports broadcasting each score-bias input dimension independently.
// For backward, production Thor only sends dense or batch/head-broadcast bias directly to cuDNN. Biases
// broadcast across Sq and/or Skv are materialized as dense score-space tensors before cuDNN backward, then
// dense dBias is reduced explicitly back to the original public bias shape.
vector<int64_t> denseScoreBiasDimensions(const CudnnAttentionDescriptor& descriptor) {
    return {descriptor.batchSize(), descriptor.queryHeads(), descriptor.queryLength(), descriptor.keyValueLength()};
}

vector<int64_t> contiguousStrides(const vector<int64_t>& dims) {
    vector<int64_t> strides(dims.size(), 1);
    for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
    }
    return strides;
}

vector<int64_t> denseScoreBiasStrides(const CudnnAttentionDescriptor& descriptor) { return contiguousStrides(denseScoreBiasDimensions(descriptor)); }

AttentionTensorSpec fullDenseScoreBiasSpec(const CudnnAttentionDescriptor& descriptor, DataType dataType) {
    AttentionTensorSpec spec;
    spec.dimensions = denseScoreBiasDimensions(descriptor);
    spec.strides = denseScoreBiasStrides(descriptor);
    spec.dataType = dataType;
    spec.ragged = false;
    return spec;
}

AttentionTensorSpec tensorSpecForBiasTensor(const Tensor& tensor) {
    AttentionTensorSpec spec;
    spec.dimensions = asInt64(tensor.getDimensions());
    spec.strides = asInt64(tensor.getStridesElements());
    spec.dataType = tensor.getDataType();
    spec.ragged = false;
    return spec;
}

const AttentionTensorSpec& scoreBiasSpecOrDefault(const CudnnAttentionDescriptor& descriptor,
                                                  DataType dataType,
                                                  AttentionTensorSpec& fallbackStorage) {
    if (descriptor.bias.has_value()) {
        return descriptor.bias.value();
    }
    fallbackStorage = fullDenseScoreBiasSpec(descriptor, dataType);
    return fallbackStorage;
}

const AttentionTensorSpec& scoreDBiasSpecOrDefault(const CudnnAttentionDescriptor& descriptor, AttentionTensorSpec& fallbackStorage) {
    if (descriptor.dBias.has_value()) {
        return descriptor.dBias.value();
    }
    fallbackStorage = fullDenseScoreBiasSpec(descriptor, descriptor.q.dataType);
    return fallbackStorage;
}

bool isSupportedAttentionDBiasDataType(DataType dtype, const CudnnAttentionDescriptor& descriptor) {
    return dtype == descriptor.q.dataType || dtype == descriptor.computeDataType;
}

DataType attentionForwardBiasDataType(const CudnnAttentionDescriptor& descriptor) {
    // cuDNN FP16/BF16 SDPA takes additive score bias in the compute dtype, while FP8 SDPA takes
    // additive score bias in the FP8 IO dtype.  Keeping this as an explicit helper makes the
    // support-surface probes exercise the same descriptor contract that production code would use.
    return descriptor.useFp8 ? descriptor.q.dataType : descriptor.computeDataType;
}

bool scoreBiasUsesSequenceBroadcast(const AttentionTensorSpec& spec, const CudnnAttentionDescriptor& descriptor) {
    const vector<int64_t> full = denseScoreBiasDimensions(descriptor);
    return spec.dimensions.size() == 4 &&
           ((spec.dimensions[2] == 1 && full[2] != 1) || (spec.dimensions[3] == 1 && full[3] != 1));
}

void validateScoreBiasSpec(const AttentionTensorSpec& spec,
                           const CudnnAttentionDescriptor& descriptor,
                           string_view name,
                           DataType expectedDataType,
                           bool allowBroadcast) {
    if (spec.dataType != expectedDataType) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected " +
                               TensorDescriptor::getElementTypeName(expectedDataType) + ", got " +
                               TensorDescriptor::getElementTypeName(spec.dataType));
    }
    if (spec.dimensions.size() != 4 || spec.strides.size() != 4) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) +
                               "' must be a rank-4 score-space tensor in [B,Hq,Sq,Skv] semantic order");
    }

    const vector<int64_t> full = denseScoreBiasDimensions(descriptor);
    const bool batchOk = spec.dimensions[0] == full[0] || (allowBroadcast && spec.dimensions[0] == 1);
    const bool headsOk = spec.dimensions[1] == full[1] || (allowBroadcast && spec.dimensions[1] == 1);
    const bool queryOk = spec.dimensions[2] == full[2] || (allowBroadcast && spec.dimensions[2] == 1);
    const bool keyValueOk = spec.dimensions[3] == full[3] || (allowBroadcast && spec.dimensions[3] == 1);
    if (!batchOk || !headsOk || !queryOk || !keyValueOk) {
        const string expected = allowBroadcast ? "[1|B,1|Hq,1|Sq,1|Skv]" : "[B,Hq,Sq,Skv]";
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) +
                               "' dimension mismatch. Expected additive-bias shape " + expected + " for B/Hq/Sq/Skv " +
                               joinInts(full) + ", got " + joinInts(spec.dimensions));
    }

    const vector<int64_t> expectedStrides = contiguousStrides(spec.dimensions);
    if (spec.strides != expectedStrides) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) +
                               "' stride mismatch. Expected contiguous additive-bias strides " + joinInts(expectedStrides) +
                               ", got " + joinInts(spec.strides));
    }
}

void requireBiasMatchesDescriptor(const Tensor& bias,
                                  const CudnnAttentionDescriptor& descriptor,
                                  string_view name,
                                  DataType expectedDataType,
                                  bool allowBroadcast) {
    requireInitialized(bias, name);
    const AttentionTensorSpec actual = tensorSpecForBiasTensor(bias);
    AttentionTensorSpec fallback;
    const AttentionTensorSpec& expected = scoreBiasSpecOrDefault(descriptor, expectedDataType, fallback);
    validateScoreBiasSpec(expected, descriptor, name, expectedDataType, allowBroadcast);
    if (actual.dataType != expected.dataType) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected " +
                               TensorDescriptor::getElementTypeName(expected.dataType) + ", got " +
                               TensorDescriptor::getElementTypeName(actual.dataType));
    }
    if (actual.dimensions != expected.dimensions) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts(expected.dimensions) + ", got " + joinInts(actual.dimensions));
    }
    if (actual.strides != expected.strides) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' stride mismatch. Expected " +
                               joinInts(expected.strides) + ", got " + joinInts(actual.strides));
    }
}

void requireAttentionBiasMatchesDescriptor(const Tensor& bias, const CudnnAttentionDescriptor& descriptor, string_view name) {
    requireBiasMatchesDescriptor(bias, descriptor, name, attentionForwardBiasDataType(descriptor), true);
}

void requireAttentionDBiasMatchesDescriptor(const Tensor& bias, const CudnnAttentionDescriptor& descriptor, string_view name) {
    // Thor currently exposes dBias only for the full dense score tensor; broadcast dBias reduction
    // should be added as a separate explicit reduction stage.  The dtype is part of the runtime
    // backward graph signature because some expression plans materialize native dBias in the IO dtype
    // while others route it through an FP32 terminal gradient path.
    requireInitialized(bias, name);
    const AttentionTensorSpec actual = tensorSpecForBiasTensor(bias);
    AttentionTensorSpec fallback;
    const AttentionTensorSpec& expected = scoreDBiasSpecOrDefault(descriptor, fallback);
    validateScoreBiasSpec(expected, descriptor, name, expected.dataType, false);
    if (!isSupportedAttentionDBiasDataType(expected.dataType, descriptor)) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) +
                               "' dtype mismatch. Expected dBias dtype to be either the q tensor dtype (" +
                               TensorDescriptor::getElementTypeName(descriptor.q.dataType) + ") or compute dtype (" +
                               TensorDescriptor::getElementTypeName(descriptor.computeDataType) + "), got " +
                               TensorDescriptor::getElementTypeName(expected.dataType));
    }
    if (actual.dataType != expected.dataType) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected " +
                               TensorDescriptor::getElementTypeName(expected.dataType) + ", got " +
                               TensorDescriptor::getElementTypeName(actual.dataType));
    }
    if (actual.dimensions != expected.dimensions) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts(expected.dimensions) + ", got " + joinInts(actual.dimensions));
    }
    if (actual.strides != expected.strides) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' stride mismatch. Expected " +
                               joinInts(expected.strides) + ", got " + joinInts(actual.strides));
    }
}

CudnnAttentionDescriptor descriptorWithRuntimeBiasSpec(const CudnnAttentionDescriptor& descriptor,
                                                       const optional<Tensor>& bias,
                                                       DataType expectedDataType) {
    CudnnAttentionDescriptor withBiasSpec = descriptor;
    if (withBiasSpec.useBias && !withBiasSpec.bias.has_value() && bias.has_value()) {
        withBiasSpec.bias = tensorSpecForBiasTensor(bias.value());
        validateScoreBiasSpec(withBiasSpec.bias.value(), withBiasSpec, "bias", expectedDataType, true);
    }
    return withBiasSpec;
}

CudnnAttentionDescriptor descriptorWithRuntimeDBiasSpec(const CudnnAttentionDescriptor& descriptor, const optional<Tensor>& dBias) {
    CudnnAttentionDescriptor withDBiasSpec = descriptor;
    if (withDBiasSpec.useBias && !withDBiasSpec.dBias.has_value() && dBias.has_value()) {
        withDBiasSpec.dBias = tensorSpecForBiasTensor(dBias.value());
        validateScoreBiasSpec(withDBiasSpec.dBias.value(), withDBiasSpec, "dBias", withDBiasSpec.dBias->dataType, false);
    }
    return withDBiasSpec;
}

void requireSeqLenMatchesDescriptor(const Tensor& seq_len, const CudnnAttentionDescriptor& descriptor, string_view name) {
    requireInitialized(seq_len, name);
    if (seq_len.getDataType() != DataType::INT32) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected INT32, got " +
                               TensorDescriptor::getElementTypeName(seq_len.getDataType()));
    }
    const vector<uint64_t>& dims = seq_len.getDimensionsRef();
    if (dims.size() != 1 || dims[0] != static_cast<uint64_t>(descriptor.batchSize())) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts({descriptor.batchSize()}) + ", got " + joinInts(asInt64(dims)));
    }
}

void requireRaggedOffsetMatchesDescriptor(const Tensor& offset, const CudnnAttentionDescriptor& descriptor, string_view name) {
    requireInitialized(offset, name);
    if (!isCudnnRaggedOffsetDataType(offset.getDataType())) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected INT32, got " +
                               TensorDescriptor::getElementTypeName(offset.getDataType()));
    }
    const vector<uint64_t>& dims = offset.getDimensionsRef();
    if (dims.size() != 1 || dims[0] != static_cast<uint64_t>(descriptor.batchSize() + 1)) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts({descriptor.batchSize() + 1}) + ", got " + joinInts(asInt64(dims)));
    }
}

uint64_t checkedAttentionProduct(int64_t lhs, int64_t rhs, string_view label) {
    if (lhs <= 0 || rhs <= 0) {
        throw invalid_argument(string(label) + " dimensions must be positive.");
    }
    const uint64_t a = static_cast<uint64_t>(lhs);
    const uint64_t b = static_cast<uint64_t>(rhs);
    if (a > numeric_limits<uint64_t>::max() / b) {
        throw invalid_argument(string(label) + " capacity overflows UINT64.");
    }
    return a * b;
}

void prepareCanonicalRaggedMetadata(const CudnnAttentionDescriptor& descriptor,
                                    const Tensor& qTensor,
                                    const Tensor& kTensor,
                                    const optional<Tensor>& qRowPartitionOffsets,
                                    const optional<Tensor>& kvRowPartitionOffsets,
                                    const optional<CudnnRaggedAttentionScratch>& scratch,
                                    Stream stream) {
    const bool queryRagged = descriptor.q.ragged || descriptor.o.ragged;
    const bool kvRagged = descriptor.k.ragged || descriptor.v.ragged;
    if (!queryRagged && !kvRagged) {
        return;
    }
    if (!scratch.has_value()) {
        throw invalid_argument("Ragged cuDNN attention requires preallocated backend metadata scratch.");
    }

    const uint64_t batch = static_cast<uint64_t>(descriptor.batchSize());
    if (queryRagged) {
        if (!qRowPartitionOffsets.has_value()) {
            throw invalid_argument("Ragged cuDNN attention Q/O requires a canonical query row partition.");
        }
        const auto& qDims = qTensor.getDimensionsRef();
        const uint64_t qCapacity =
            qDims.size() == 3 ? qDims.at(0)
                              : checkedAttentionProduct(descriptor.batchSize(), descriptor.queryLength(), "Ragged Q/O token");
        const uint64_t qElementsPerToken =
            checkedAttentionProduct(descriptor.queryHeads(), descriptor.qkHeadDim(), "Ragged Q element");
        const uint64_t oElementsPerToken =
            checkedAttentionProduct(descriptor.queryHeads(), descriptor.vHeadDim(), "Ragged O element");
        convertCanonicalRowPartitionForCudnnAttention(qRowPartitionOffsets.value(),
                                                      batch,
                                                      qCapacity,
                                                      qElementsPerToken,
                                                      oElementsPerToken,
                                                      scratch->seqLenQ,
                                                      scratch->qElementOffsets,
                                                      scratch->oElementOffsets,
                                                      stream);
    } else {
        // Dense BSHD queries are already physically token-contiguous.  Build the
        // uniform sequence lengths plus synthetic Q/O element offsets up front.
        // Forward needs only seqLenQ, while mixed backward binds the synthetic
        // offsets so cuDNN executes through its established all-ragged THD path
        // without copying the dense Q/O payloads.
        const uint64_t qElementsPerToken =
            checkedAttentionProduct(descriptor.queryHeads(), descriptor.qkHeadDim(), "Dense Q element");
        const uint64_t oElementsPerToken =
            checkedAttentionProduct(descriptor.queryHeads(), descriptor.vHeadDim(), "Dense O element");
        buildUniformCudnnAttentionMetadata(batch,
                                           static_cast<uint64_t>(descriptor.queryLength()),
                                           qElementsPerToken,
                                           oElementsPerToken,
                                           scratch->seqLenQ,
                                           scratch->qElementOffsets,
                                           scratch->oElementOffsets,
                                           stream);
    }

    const uint64_t kElementsPerToken =
        checkedAttentionProduct(descriptor.keyValueHeads(), descriptor.qkHeadDim(), kvRagged ? "Ragged K element" : "Dense K element");
    const uint64_t vElementsPerToken =
        checkedAttentionProduct(descriptor.keyValueHeads(), descriptor.vHeadDim(), kvRagged ? "Ragged V element" : "Dense V element");
    if (kvRagged) {
        if (!kvRowPartitionOffsets.has_value()) {
            throw invalid_argument("Ragged cuDNN attention K/V requires a canonical key/value row partition.");
        }
        const auto& kDims = kTensor.getDimensionsRef();
        const uint64_t kvCapacity =
            kDims.size() == 3 ? kDims.at(0)
                              : checkedAttentionProduct(descriptor.batchSize(), descriptor.keyValueLength(), "Ragged K/V token");
        convertCanonicalRowPartitionForCudnnAttention(kvRowPartitionOffsets.value(),
                                                      batch,
                                                      kvCapacity,
                                                      kElementsPerToken,
                                                      vElementsPerToken,
                                                      scratch->seqLenKv,
                                                      scratch->kElementOffsets,
                                                      scratch->vElementOffsets,
                                                      stream);
    } else {
        // Dense BSHD K/V are also token-contiguous.  The uniform sequence
        // lengths are consumed by mixed forward; mixed backward additionally
        // binds the synthetic element offsets so cuDNN can use one all-ragged
        // THD backend representation without copying the dense payloads.
        buildUniformCudnnAttentionMetadata(batch,
                                           static_cast<uint64_t>(descriptor.keyValueLength()),
                                           kElementsPerToken,
                                           vElementsPerToken,
                                           scratch->seqLenKv,
                                           scratch->kElementOffsets,
                                           scratch->vElementOffsets,
                                           stream);
    }
}

void requireDropoutScalarMatchesDescriptor(const Tensor& scalar, string_view name) {
    requireInitialized(scalar, name);
    if (scalar.getDataType() != DataType::INT64) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected INT64, got " +
                               TensorDescriptor::getElementTypeName(scalar.getDataType()));
    }
    const vector<uint64_t>& dims = scalar.getDimensionsRef();
    if (dims.size() != 4 || dims[0] != 1 || dims[1] != 1 || dims[2] != 1 || dims[3] != 1) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts({1, 1, 1, 1}) + ", got " + joinInts(asInt64(dims)));
    }
}

int64_t ceilDivPositive(int64_t numerator, int64_t denominator) {
    if (numerator <= 0 || denominator <= 0)
        throw invalid_argument("ceilDivPositive requires positive operands");
    return (numerator + denominator - 1) / denominator;
}

int64_t pagedKvBlockSizeForTable(const CudnnAttentionDescriptor& descriptor, string_view name) {
    const string label(name);
    if (label.find('V') != string::npos || label.find("_v") != string::npos || label.find("v_") != string::npos)
        return descriptor.v.dimensions.at(2);
    return descriptor.k.dimensions.at(2);
}

int64_t pagedKvPageCountForTable(const CudnnAttentionDescriptor& descriptor, string_view name) {
    return ceilDivPositive(descriptor.pagedKv.maxSequenceLengthKv, pagedKvBlockSizeForTable(descriptor, name));
}

void requirePagedKvTableMatchesDescriptor(const Tensor& table, const CudnnAttentionDescriptor& descriptor, string_view name) {
    requireInitialized(table, name);
    if (table.getDataType() != DataType::INT32) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dtype mismatch. Expected INT32, got " +
                               TensorDescriptor::getElementTypeName(table.getDataType()));
    }
    const vector<uint64_t>& dims = table.getDimensionsRef();
    const int64_t pages = pagedKvPageCountForTable(descriptor, name);
    if (dims.size() != 4 || dims[0] != static_cast<uint64_t>(descriptor.batchSize()) || dims[1] != 1 ||
        dims[2] != static_cast<uint64_t>(pages) || dims[3] != 1) {
        throw invalid_argument(string("cuDNN attention tensor '") + string(name) + "' dimension mismatch. Expected " +
                               joinInts({descriptor.batchSize(), 1, pages, 1}) + ", got " + joinInts(asInt64(dims)));
    }
}

namespace fe = cudnn_frontend;

fe::DataType_t toFrontendDataType(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
            return fe::DataType_t::HALF;
        case DataType::BF16:
            return fe::DataType_t::BFLOAT16;
        case DataType::FP32:
            return fe::DataType_t::FLOAT;
        case DataType::FP8_E4M3:
            return fe::DataType_t::FP8_E4M3;
        case DataType::FP8_E5M2:
            return fe::DataType_t::FP8_E5M2;
        case DataType::INT32:
            return fe::DataType_t::INT32;
        case DataType::INT64:
            return fe::DataType_t::INT64;
        default:
            throw invalid_argument("Unsupported cuDNN Frontend attention dtype: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

class AttentionPlanRepository {
   public:
    CudnnFrontendExecutablePlan prepareForward(const CudnnAttentionDescriptor& descriptor, Stream stream) {
        descriptor.validateForward();
        CudnnFrontendGraphFactory graphFactory = [this, descriptor]() { return makeForwardGraph(descriptor); };
        return prepare(descriptor, "forward", std::move(stream), std::move(graphFactory));
    }

    CudnnFrontendExecutablePlan prepareBackward(const CudnnAttentionDescriptor& descriptor, Stream stream) {
        descriptor.validateBackward();
        CudnnFrontendGraphFactory graphFactory = [this, descriptor]() { return makeBackwardGraph(descriptor); };
        return prepare(descriptor, "backward", std::move(stream), std::move(graphFactory));
    }

    CudnnFrontendPlanSelection selectForward(const CudnnAttentionDescriptor& descriptor, int gpuNum) {
        descriptor.validateForward();
        ScopedGpu scopedGpu(gpuNum);
        Stream stream(gpuNum);
        CudnnFrontendGraphFactory graphFactory = [this, descriptor]() { return makeForwardGraph(descriptor); };
        return select(descriptor, "forward", std::move(stream), std::move(graphFactory));
    }

    CudnnFrontendPlanSelection selectBackward(const CudnnAttentionDescriptor& descriptor, int gpuNum) {
        descriptor.validateBackward();
        ScopedGpu scopedGpu(gpuNum);
        Stream stream(gpuNum);
        CudnnFrontendGraphFactory graphFactory = [this, descriptor]() { return makeBackwardGraph(descriptor); };
        return select(descriptor, "backward", std::move(stream), std::move(graphFactory));
    }

    // thor_attention_selection_benchmark: the contest's candidates and an executable replayed from any selection, for a
    // descriptor that already passed prepare's validation.
    vector<CudnnFrontendPlanSelection> contestCandidates(const CudnnAttentionDescriptor& descriptor, bool backward, Stream stream) {
        ScopedGpu scopedGpu(stream.getGpuNum());
        ContestGraph contest = buildContestGraph(graphFactoryFor(descriptor, backward), stream, operationName(backward));
        vector<CudnnFrontendPlanSelection> selections;
        for (const AttentionContestCandidate& candidate : contest.candidates) {
            selections.push_back(candidate.selection);
        }
        return selections;
    }

    CudnnFrontendExecutablePlan replay(const CudnnAttentionDescriptor& descriptor,
                                       bool backward,
                                       const CudnnFrontendPlanSelection& selection,
                                       Stream stream) {
        ScopedGpu scopedGpu(stream.getGpuNum());
        return replayCudnnFrontendExecutablePlan(
            graphFactoryFor(descriptor, backward), selection, stream.getCudnnHandle(), operationName(backward));
    }

    void clear() { selections.clear(); }
    size_t size() const { return selections.size(); }
    uint64_t hitCount() const { return selections.hitCount(); }
    uint64_t missCount() const { return selections.missCount(); }

   private:
    static string operationName(bool backward) { return backward ? "SDPA backward" : "SDPA forward"; }

    CudnnFrontendGraphFactory graphFactoryFor(const CudnnAttentionDescriptor& descriptor, bool backward) {
        if (backward) {
            return [this, descriptor]() { return makeBackwardGraph(descriptor); };
        }
        return [this, descriptor]() { return makeForwardGraph(descriptor); };
    }

    shared_ptr<fe::graph::Tensor_attributes> tensor(shared_ptr<fe::graph::Graph>& graph,
                                                    string_view name,
                                                    int64_t uid,
                                                    const vector<int64_t>& dim,
                                                    const vector<int64_t>& stride,
                                                    DataType dtype) {
        return graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name(string(name))
                                 .set_uid(uid)
                                 .set_dim(dim)
                                 .set_stride(stride)
                                 .set_data_type(toFrontendDataType(dtype)));
    }

    shared_ptr<fe::graph::Tensor_attributes> ioTensor(shared_ptr<fe::graph::Graph>& graph,
                                                      string_view name,
                                                      int64_t uid,
                                                      const vector<int64_t>& dim,
                                                      const vector<int64_t>& stride) {
        // Match the cuDNN Frontend SDPA backward sample: IO tensors inherit the graph
        // io_data_type instead of redundantly setting per-tensor dtypes.  With
        // cudnn-frontend 1.23 + cuDNN 9.21, explicitly re-setting the IO tensor
        // dtype on the backward graph can trigger an internal reshape-mode
        // attribute BAD_PARAM during graph construction.  Non-IO tensors such as
        // stats and sequence lengths still use explicit dtypes below.
        return graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name(string(name))
                                 .set_uid(uid)
                                 .set_dim(dim)
                                 .set_stride(stride));
    }

    shared_ptr<fe::graph::Tensor_attributes> scalar(shared_ptr<fe::graph::Graph>& graph,
                                                    string_view name,
                                                    int64_t uid,
                                                    DataType dtype = DataType::FP32) {
        return tensor(graph, name, uid, {1, 1, 1, 1}, {1, 1, 1, 1}, dtype);
    }

    shared_ptr<fe::graph::Tensor_attributes> seqLen(shared_ptr<fe::graph::Graph>& graph, string_view name, int64_t uid, int64_t batch) {
        return tensor(graph, name, uid, {batch, 1, 1, 1}, {1, 1, 1, 1}, DataType::INT32);
    }

    shared_ptr<fe::graph::Tensor_attributes> raggedOffset(shared_ptr<fe::graph::Graph>& graph,
                                                          string_view name,
                                                          int64_t uid,
                                                          int64_t batch) {
        return tensor(graph, name, uid, {batch + 1, 1, 1, 1}, {1, 1, 1, 1}, DataType::INT32);
    }

    shared_ptr<fe::graph::Tensor_attributes> makeAttentionTensor(shared_ptr<fe::graph::Graph>& graph,
                                                                 string_view name,
                                                                 int64_t uid,
                                                                 const AttentionTensorSpec& spec,
                                                                 shared_ptr<fe::graph::Tensor_attributes> raggedOffsetTensor) {
        auto attr = tensor(graph, name, uid, spec.dimensions, spec.strides, spec.dataType);
        if (spec.ragged)
            attr->set_ragged_offset(raggedOffsetTensor);
        return attr;
    }

    shared_ptr<fe::graph::Tensor_attributes> makeAttentionIoTensor(shared_ptr<fe::graph::Graph>& graph,
                                                                   string_view name,
                                                                   int64_t uid,
                                                                   const AttentionTensorSpec& spec,
                                                                   shared_ptr<fe::graph::Tensor_attributes> raggedOffsetTensor) {
        auto attr = ioTensor(graph, name, uid, spec.dimensions, spec.strides);
        if (raggedOffsetTensor != nullptr)
            attr->set_ragged_offset(raggedOffsetTensor);
        return attr;
    }

    void applyMaskOptions(fe::graph::SDPA_attributes& attrs, const CudnnAttentionDescriptor& descriptor) {
        switch (descriptor.maskKind) {
            case AttentionMaskKind::None:
                break;
            case AttentionMaskKind::CausalTopLeft:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT)
                    .set_diagonal_band_right_bound(descriptor.diagonalRightBound);
                break;
            case AttentionMaskKind::CausalBottomRight:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::BOTTOM_RIGHT).set_diagonal_band_right_bound(0);
                break;
            case AttentionMaskKind::SlidingWindowTopLeft:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT)
                    .set_diagonal_band_left_bound(descriptor.diagonalLeftBound)
                    .set_diagonal_band_right_bound(descriptor.diagonalRightBound);
                break;
            case AttentionMaskKind::SlidingWindowBottomRight:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::BOTTOM_RIGHT)
                    .set_diagonal_band_left_bound(descriptor.diagonalLeftBound)
                    .set_diagonal_band_right_bound(descriptor.diagonalRightBound);
                break;
        }
        if (descriptor.useAlibiMask)
            attrs.set_alibi_mask(true);
    }

    void applyMaskOptions(fe::graph::SDPA_backward_attributes& attrs, const CudnnAttentionDescriptor& descriptor) {
        switch (descriptor.maskKind) {
            case AttentionMaskKind::None:
                break;
            case AttentionMaskKind::CausalTopLeft:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT)
                    .set_diagonal_band_right_bound(descriptor.diagonalRightBound);
                break;
            case AttentionMaskKind::CausalBottomRight:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::BOTTOM_RIGHT).set_diagonal_band_right_bound(0);
                break;
            case AttentionMaskKind::SlidingWindowTopLeft:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT)
                    .set_diagonal_band_left_bound(descriptor.diagonalLeftBound)
                    .set_diagonal_band_right_bound(descriptor.diagonalRightBound);
                break;
            case AttentionMaskKind::SlidingWindowBottomRight:
                attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::BOTTOM_RIGHT)
                    .set_diagonal_band_left_bound(descriptor.diagonalLeftBound)
                    .set_diagonal_band_right_bound(descriptor.diagonalRightBound);
                break;
        }
        if (descriptor.useAlibiMask)
            attrs.set_alibi_mask(true);
    }

    static void checkStatus(fe::error_t status, const string& message) {
        if (!status.is_good()) {
            throw runtime_error(message + ": " + status.get_message());
        }
    }

    static constexpr size_t kAutotuneCandidateLimit = 16;

    // The contest's operand buffers. Operands (q, k, v, o, stats, gradients, bias, a dropout mask) have one copy per
    // rotation slot, so a slot is cold when the contest comes back to it, as a stamped attention's operands are;
    // metadata and scalars (sequence lengths, ragged offsets, page tables, dropout seeds, FP8 scales) have one copy,
    // shared by every slot.
    struct AutotuneBuffers {
        vector<Tensor> tensors;
        unordered_map<int64_t, void*> shared;
        vector<pair<int64_t, uint64_t>> rotatingBytes;
        vector<unordered_map<int64_t, void*>> packs;
    };

    static uint64_t checkedMul(uint64_t lhs, uint64_t rhs, string_view label) {
        if (lhs != 0 && rhs > numeric_limits<uint64_t>::max() / lhs) {
            throw runtime_error("cuDNN attention autotune buffer size overflow for " + string(label) + ".");
        }
        return lhs * rhs;
    }

    static uint64_t storageElementsForSpec(const AttentionTensorSpec& spec, string_view label) {
        if (spec.dimensions.size() != spec.strides.size() || spec.dimensions.empty()) {
            throw runtime_error("cuDNN attention autotune requires a valid tensor spec for " + string(label) + ".");
        }
        if (spec.ragged && spec.raggedPackedTokenCapacity > 0) {
            if (spec.dimensions.size() != 4 || spec.dimensions[1] <= 0 || spec.dimensions[3] <= 0) {
                throw runtime_error("cuDNN attention autotune requires valid packed-ragged H/D dimensions for " +
                                    string(label) + ".");
            }
            uint64_t elements = checkedMul(static_cast<uint64_t>(spec.raggedPackedTokenCapacity),
                                           static_cast<uint64_t>(spec.dimensions[1]),
                                           label);
            return checkedMul(elements, static_cast<uint64_t>(spec.dimensions[3]), label);
        }
        uint64_t maxElement = 0;
        for (size_t i = 0; i < spec.dimensions.size(); ++i) {
            if (spec.dimensions[i] <= 0 || spec.strides[i] < 0) {
                throw runtime_error("cuDNN attention autotune requires positive dimensions/non-negative strides for " +
                                    string(label) + ".");
            }
            const uint64_t dim = static_cast<uint64_t>(spec.dimensions[i]);
            if (dim > 1) {
                const uint64_t term = checkedMul(dim - 1, static_cast<uint64_t>(spec.strides[i]), label);
                if (term > numeric_limits<uint64_t>::max() - maxElement) {
                    throw runtime_error("cuDNN attention autotune buffer span overflow for " + string(label) + ".");
                }
                maxElement += term;
            }
        }
        return maxElement + 1;
    }

    // An operand: allocated per rotation slot by allocateAutotuneRotationSlots.
    static void addRotatingBuffer(AutotuneBuffers& buffers, int64_t uid, uint64_t bytes) {
        buffers.rotatingBytes.emplace_back(uid, max<uint64_t>(bytes, 1));
    }

    static void addRotatingSpecBuffer(AutotuneBuffers& buffers, int64_t uid, const AttentionTensorSpec& spec, string_view label) {
        const uint64_t elements = storageElementsForSpec(spec, label);
        addRotatingBuffer(buffers, uid, TensorDescriptor::getArraySizeInBytes(elements, spec.dataType));
    }

    static Tensor& addScalar(AutotuneBuffers& buffers,
                             const TensorPlacement& placement,
                             int64_t uid,
                             DataType dtype,
                             double value,
                             Stream stream) {
        buffers.tensors.emplace_back(placement, TensorDescriptor(dtype, {1}));
        Tensor& tensor = buffers.tensors.back();
        tensor.fill(value, stream);
        buffers.shared[uid] = tensor.getMemPtr<void>();
        return tensor;
    }

    static void uploadInt32(Tensor& tensor, const vector<int32_t>& values, Stream stream, string_view label) {
        if (tensor.getDataType() != DataType::INT32 || tensor.getTotalNumElements() != values.size()) {
            throw runtime_error("Invalid cuDNN attention autotune INT32 tensor for " + string(label) + ".");
        }
        const cudaError_t status = cudaMemcpyAsync(tensor.getMemPtr<int32_t>(),
                                                   values.data(),
                                                   values.size() * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice,
                                                   stream.getStream());
        if (status != cudaSuccess) {
            throw runtime_error("Failed to upload cuDNN attention autotune metadata for " + string(label) + ": " +
                                cudaGetErrorString(status));
        }
    }

    static vector<int32_t> representativeSequenceLengths(const AttentionTensorSpec& spec, string_view label) {
        if (spec.dimensions.size() != 4) {
            throw runtime_error("cuDNN attention autotune sequence tensor must be rank 4 for " + string(label) + ".");
        }
        const int64_t batchSize = spec.dimensions[0];
        const int64_t sequenceCapacity = spec.dimensions[2];
        if (batchSize <= 0 || sequenceCapacity <= 0 || batchSize > numeric_limits<int32_t>::max() ||
            sequenceCapacity > numeric_limits<int32_t>::max()) {
            throw runtime_error("cuDNN attention autotune sequence geometry must fit INT32.");
        }
        vector<int32_t> lengths(static_cast<size_t>(batchSize));
        if (!spec.ragged) {
            fill(lengths.begin(), lengths.end(), static_cast<int32_t>(sequenceCapacity));
            return lengths;
        }

        const int64_t totalCapacity = semanticMaxTotalTokens(spec, label);
        const int64_t base = totalCapacity / batchSize;
        const int64_t remainder = totalCapacity % batchSize;
        if (base > sequenceCapacity || (remainder != 0 && base == sequenceCapacity)) {
            throw runtime_error("cuDNN attention autotune ragged total capacity exceeds B*S_max for " + string(label) + ".");
        }
        for (int64_t i = 0; i < batchSize; ++i) {
            lengths[static_cast<size_t>(i)] = static_cast<int32_t>(base + (i < remainder ? 1 : 0));
        }
        return lengths;
    }

    static vector<int32_t> elementOffsets(const vector<int32_t>& lengths, int64_t elementsPerToken) {
        if (elementsPerToken <= 0) {
            throw runtime_error("cuDNN attention autotune elements-per-token must be positive.");
        }
        vector<int32_t> offsets(lengths.size() + 1, 0);
        int64_t tokenOffset = 0;
        for (size_t i = 0; i < lengths.size(); ++i) {
            tokenOffset += lengths[i];
            const int64_t elementOffset = tokenOffset * elementsPerToken;
            if (elementOffset > numeric_limits<int32_t>::max()) {
                throw runtime_error("cuDNN attention autotune ragged element offset exceeds INT32.");
            }
            offsets[i + 1] = static_cast<int32_t>(elementOffset);
        }
        return offsets;
    }

    static Tensor& addInt32Vector(AutotuneBuffers& buffers,
                                  const TensorPlacement& placement,
                                  int64_t uid,
                                  const vector<int32_t>& values,
                                  Stream stream,
                                  string_view label) {
        buffers.tensors.emplace_back(placement, TensorDescriptor(DataType::INT32, {values.size()}));
        Tensor& tensor = buffers.tensors.back();
        uploadInt32(tensor, values, stream, label);
        buffers.shared[uid] = tensor.getMemPtr<void>();
        return tensor;
    }

    // Allocates the operands once per rotation slot (cudnnFrontendContestRotationSlots, with the contest's workspace
    // taken from the same memory budget), zeroes them, and fills one tensor pack per slot.
    static void allocateAutotuneRotationSlots(AutotuneBuffers& buffers,
                                              const TensorPlacement& placement,
                                              uint64_t workspaceBytes,
                                              size_t candidateCount,
                                              Stream stream) {
        uint64_t slotBytes = 0;
        for (const auto& [uid, bytes] : buffers.rotatingBytes) {
            (void)uid;
            slotBytes = bytes > numeric_limits<uint64_t>::max() - slotBytes ? numeric_limits<uint64_t>::max() : slotBytes + bytes;
        }
        const int slots = cudnnFrontendContestRotationSlots(slotBytes, placement, workspaceBytes, candidateCount);
        buffers.packs.assign(static_cast<size_t>(slots), buffers.shared);
        buffers.tensors.reserve(buffers.tensors.size() + static_cast<size_t>(slots) * buffers.rotatingBytes.size());
        for (int slot = 0; slot < slots; ++slot) {
            for (const auto& [uid, bytes] : buffers.rotatingBytes) {
                buffers.tensors.emplace_back(placement, TensorDescriptor(DataType::UINT8, {bytes}), 256);
                Tensor& tensor = buffers.tensors.back();
                tensor.memsetAsync(stream, 0);
                buffers.packs[static_cast<size_t>(slot)][uid] = tensor.getMemPtr<void>();
            }
        }
        stream.synchronize();
    }

    static AutotuneBuffers makeAutotuneBuffers(const CudnnAttentionDescriptor& descriptor,
                                               bool backward,
                                               uint64_t workspaceBytes,
                                               size_t candidateCount,
                                               Stream stream) {
        const int gpuNum = stream.getGpuNum();
        const TensorPlacement placement(TensorPlacement::MemDevices::GPU, gpuNum);
        AutotuneBuffers buffers;
        buffers.tensors.reserve(40);

        addRotatingSpecBuffer(buffers, UID_Q, descriptor.q, "q");
        addRotatingSpecBuffer(buffers, UID_K, descriptor.k, "k");
        addRotatingSpecBuffer(buffers, UID_V, descriptor.v, "v");
        addRotatingSpecBuffer(buffers, UID_O, descriptor.o, "o");

        const uint64_t statsElements = checkedMul(
            checkedMul(static_cast<uint64_t>(descriptor.batchSize()), static_cast<uint64_t>(descriptor.queryHeads()), "stats"),
            static_cast<uint64_t>(descriptor.queryLength()),
            "stats");
        if (descriptor.generateStats || backward) {
            addRotatingBuffer(buffers, UID_STATS, checkedMul(statsElements, sizeof(float), "stats"));
        }

        if (descriptor.useBias) {
            AttentionTensorSpec fallback;
            const AttentionTensorSpec& biasSpec = scoreBiasSpecOrDefault(descriptor, descriptor.computeDataType, fallback);
            addRotatingSpecBuffer(buffers, UID_BIAS, biasSpec, "bias");
            if (backward) {
                AttentionTensorSpec dBiasFallback;
                const AttentionTensorSpec& dBiasSpec = scoreDBiasSpecOrDefault(descriptor, dBiasFallback);
                addRotatingSpecBuffer(buffers, UID_DBIA, dBiasSpec, "dBias");
            }
        }

        if (backward) {
            addRotatingSpecBuffer(buffers, UID_DO, descriptor.o, "dO");
            addRotatingSpecBuffer(buffers, UID_DQ, descriptor.q, "dQ");
            addRotatingSpecBuffer(buffers, UID_DK, descriptor.k, "dK");
            addRotatingSpecBuffer(buffers, UID_DV, descriptor.v, "dV");
        }

        const bool mixedSequenceDomains = backward && descriptor.q.ragged != descriptor.k.ragged;
        const bool backendQueryRagged = descriptor.q.ragged || mixedSequenceDomains;
        const bool backendKvRagged = descriptor.k.ragged || mixedSequenceDomains;
        const bool backendOutputRagged = descriptor.o.ragged || mixedSequenceDomains;

        const vector<int32_t> queryLengths = representativeSequenceLengths(descriptor.q, "query");
        const vector<int32_t> kvLengths = representativeSequenceLengths(descriptor.k, "key/value");

        if (descriptor.usePaddingMask) {
            addInt32Vector(buffers, placement, UID_SEQ_Q, queryLengths, stream, "query sequence lengths");
            addInt32Vector(buffers, placement, UID_SEQ_KV, kvLengths, stream, "key/value sequence lengths");
        }

        if (backendQueryRagged || backendOutputRagged) {
            const vector<int32_t> backendQueryLengths = descriptor.q.ragged
                                                           ? queryLengths
                                                           : representativeSequenceLengths(descriptor.q, "dense query");
            if (backendQueryRagged) {
                addInt32Vector(buffers,
                               placement,
                               UID_RAGGED_Q,
                               elementOffsets(backendQueryLengths, descriptor.queryHeads() * descriptor.qkHeadDim()),
                               stream,
                               "query ragged offsets");
            }
            if (backendOutputRagged) {
                addInt32Vector(buffers,
                               placement,
                               UID_RAGGED_O,
                               elementOffsets(backendQueryLengths, descriptor.queryHeads() * descriptor.vHeadDim()),
                               stream,
                               "output ragged offsets");
            }
        }
        if (backendKvRagged) {
            const vector<int32_t> backendKvLengths = descriptor.k.ragged
                                                        ? kvLengths
                                                        : representativeSequenceLengths(descriptor.k, "dense key/value");
            addInt32Vector(buffers,
                           placement,
                           UID_RAGGED_K,
                           elementOffsets(backendKvLengths, descriptor.keyValueHeads() * descriptor.qkHeadDim()),
                           stream,
                           "key ragged offsets");
            addInt32Vector(buffers,
                           placement,
                           UID_RAGGED_V,
                           elementOffsets(backendKvLengths, descriptor.keyValueHeads() * descriptor.vHeadDim()),
                           stream,
                           "value ragged offsets");
        }

        if (descriptor.dropout.probability > 0.0f) {
            if (descriptor.dropout.usePhilox) {
                addScalar(buffers, placement, UID_DROPOUT_SEED, DataType::INT64, 0.0, stream);
                addScalar(buffers, placement, UID_DROPOUT_OFFSET, DataType::INT64, 0.0, stream);
            } else if (!backward) {
                const uint64_t maskElements = checkedMul(
                    checkedMul(checkedMul(static_cast<uint64_t>(descriptor.batchSize()),
                                          static_cast<uint64_t>(descriptor.queryHeads()),
                                          "dropout mask"),
                               static_cast<uint64_t>(descriptor.queryLength()),
                               "dropout mask"),
                    static_cast<uint64_t>(descriptor.keyValueLength()),
                    "dropout mask");
                addRotatingBuffer(buffers, UID_DROPOUT_MASK, maskElements);
                addScalar(buffers, placement, UID_DROPOUT_SCALE, DataType::FP32, 1.0, stream);
            }
        }

        if (!backward && descriptor.usePagedKvCache) {
            const int64_t kPages = pagedKvPageCountForTable(descriptor, "page_table_k");
            const int64_t vPages = pagedKvPageCountForTable(descriptor, "page_table_v");
            addInt32Vector(buffers,
                           placement,
                           UID_PAGE_TABLE_K,
                           vector<int32_t>(static_cast<size_t>(descriptor.batchSize() * kPages), 0),
                           stream,
                           "K page table");
            addInt32Vector(buffers,
                           placement,
                           UID_PAGE_TABLE_V,
                           vector<int32_t>(static_cast<size_t>(descriptor.batchSize() * vPages), 0),
                           stream,
                           "V page table");
        }

        if (descriptor.useFp8) {
            if (!backward) {
                for (const int64_t uid : {UID_DESCALE_Q, UID_DESCALE_K, UID_DESCALE_V, UID_DESCALE_S, UID_SCALE_S, UID_SCALE_O}) {
                    addScalar(buffers, placement, uid, DataType::FP32, 1.0, stream);
                }
                addScalar(buffers, placement, UID_AMAX_S, DataType::FP32, 0.0, stream);
                addScalar(buffers, placement, UID_AMAX_O, DataType::FP32, 0.0, stream);
            } else {
                for (const int64_t uid : {UID_DESCALE_Q,
                                          UID_DESCALE_K,
                                          UID_DESCALE_V,
                                          UID_DESCALE_O,
                                          UID_DESCALE_DO,
                                          UID_DESCALE_S,
                                          UID_DESCALE_DP,
                                          UID_SCALE_S,
                                          UID_SCALE_DQ,
                                          UID_SCALE_DK,
                                          UID_SCALE_DV,
                                          UID_SCALE_DP}) {
                    addScalar(buffers, placement, uid, DataType::FP32, 1.0, stream);
                }
                for (const int64_t uid : {UID_AMAX_DQ, UID_AMAX_DK, UID_AMAX_DV, UID_AMAX_DP}) {
                    addScalar(buffers, placement, uid, DataType::FP32, 0.0, stream);
                }
            }
        }

        allocateAutotuneRotationSlots(buffers, placement, workspaceBytes, candidateCount, stream);
        return buffers;
    }

    struct AttentionContestCandidate : CudnnFrontendContestCandidate {
        CudnnFrontendPlanSelection selection;
    };

    static bool attentionDiagnosticsEnabled() {
        const char* value = std::getenv("THOR_ATTENTION_DIAGNOSTICS");
        return value != nullptr && value[0] != '\0' && string_view(value) != "0";
    }

    // THOR_ATTENTION_DIAGNOSTICS: 1 prints each selection; 2 / verbose adds every candidate's score.
    static bool attentionDiagnosticsVerbose() {
        const char* value = std::getenv("THOR_ATTENTION_DIAGNOSTICS");
        return value != nullptr && (string_view(value) == "2" || string_view(value) == "verbose");
    }

    static string candidateIdentityString(const AttentionContestCandidate& candidate) {
        ostringstream out;
        out << "plan=" << candidate.plan_index << " engine=" << candidate.selection.engine_id << " knobs={";
        for (size_t i = 0; i < candidate.selection.knobs.size(); ++i) {
            out << (i == 0 ? "" : ",") << candidate.selection.knobs[i].first << ':' << candidate.selection.knobs[i].second;
        }
        out << "} workspace=" << candidate.selection.expected_workspace_bytes;
        return out.str();
    }

    // A graph with the plans of heuristic modes A and B (A's ranking, then B's), and the first kAutotuneCandidateLimit
    // of them that build and have distinct selections, in that order. A plan both modes return is one candidate, and a
    // repeat is skipped before it is built (cudnnFrontendPlanConfigIdentityAtIndex). No FALLBACK engines.
    struct ContestGraph {
        shared_ptr<fe::graph::Graph> graph;
        vector<AttentionContestCandidate> candidates;
        uint64_t maxWorkspaceBytes = 0;
        size_t repeatedConfigs = 0;
    };

    static ContestGraph buildContestGraph(const CudnnFrontendGraphFactory& graphFactory, Stream stream, const string& operation) {
        ContestGraph contest;
        contest.graph = graphFactory();
        if (!contest.graph || contest.graph.use_count() != 1) {
            throw runtime_error("cuDNN Frontend attention selection requires a pristine operation-local graph.");
        }
        fe::graph::Graph& graph = *contest.graph;
        checkStatus(graph.validate(), "Failed to validate cuDNN Frontend " + operation + " graph");
        checkStatus(graph.build_operation_graph(stream.getCudnnHandle()),
                    "Failed to build cuDNN Frontend " + operation + " operation graph");
        checkStatus(graph.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::B}),
                    "Failed to enumerate cuDNN Frontend " + operation + " Mode A / B heuristic execution plans");

        const int64_t planCount = graph.get_execution_plan_count();
        string lastBuildFailure;
        vector<CudnnFrontendPlanConfigIdentity> seenConfigs;
        for (int64_t planIndex = 0; planIndex < planCount && contest.candidates.size() < kAutotuneCandidateLimit; ++planIndex) {
            if (const optional<CudnnFrontendPlanConfigIdentity> config = cudnnFrontendPlanConfigIdentityAtIndex(graph, planIndex);
                config.has_value()) {
                if (find(seenConfigs.begin(), seenConfigs.end(), config.value()) != seenConfigs.end()) {
                    ++contest.repeatedConfigs;
                    continue;
                }
                seenConfigs.push_back(config.value());
            }
            auto status = graph.build_plan_at_index(stream.getCudnnHandle(), planIndex);
            if (!status.is_good()) {
                lastBuildFailure = status.get_message();
                continue;
            }
            AttentionContestCandidate candidate;
            candidate.plan_index = planIndex;
            try {
                candidate.selection = cudnnFrontendPlanSelectionAtIndex(graph, planIndex, operation);
            } catch (const exception& e) {
                // A plan without a replayable identity cannot be the published choice.
                lastBuildFailure = e.what();
                continue;
            }
            bool duplicate = false;
            for (const AttentionContestCandidate& existing : contest.candidates) {
                duplicate = duplicate || existing.selection == candidate.selection;
            }
            if (duplicate) {
                continue;
            }
            contest.maxWorkspaceBytes = max(contest.maxWorkspaceBytes, candidate.selection.expected_workspace_bytes);
            contest.candidates.push_back(std::move(candidate));
        }

        if (contest.candidates.empty()) {
            string message = "cuDNN Frontend " + operation +
                             " produced no buildable Mode A / B heuristic execution plan; Thor attention does not permit fallback engines.";
            if (!lastBuildFailure.empty()) {
                message += " Last build failure: " + lastBuildFailure;
            }
            throw runtime_error(message);
        }
        return contest;
    }

    // Thor's contest (CudnnFrontendPlanContest.h) over the candidates of buildContestGraph.
    static CudnnFrontendPlanSelection selectByContest(const CudnnAttentionDescriptor& descriptor,
                                                      const CudnnFrontendGraphFactory& graphFactory,
                                                      Stream stream,
                                                      string_view passName) {
        ScopedGpu scopedGpu(stream.getGpuNum());
        const string operation = "SDPA " + string(passName);
        ContestGraph contest = buildContestGraph(graphFactory, stream, operation);

        AutotuneBuffers buffers =
            makeAutotuneBuffers(descriptor, passName == "backward", contest.maxWorkspaceBytes, contest.candidates.size(), stream);
        Tensor workspace(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()),
                         TensorDescriptor(DataType::UINT8, {max<uint64_t>(contest.maxWorkspaceBytes, 1)}),
                         256);
        void* workspacePtr = contest.maxWorkspaceBytes == 0 ? nullptr : workspace.getMemPtr<void>();
        cudnnHandle_t handle = stream.getCudnnHandle();

        vector<CudnnFrontendContestCandidate*> contestants;
        contestants.reserve(contest.candidates.size());
        for (AttentionContestCandidate& candidate : contest.candidates) {
            contestants.push_back(&candidate);
        }
        runCudnnFrontendPlanContest(
            *contest.graph,
            stream,
            contestants,
            [&](fe::graph::Graph& graph, int iteration) {
                unordered_map<int64_t, void*>& pack = buffers.packs[static_cast<size_t>(iteration) % buffers.packs.size()];
                auto status = graph.execute(handle, pack, workspacePtr);
                if (!status.is_good()) {
                    throw runtime_error("Failed to execute cuDNN Frontend " + operation + " plan in the contest: " + status.get_message());
                }
            },
            operation.c_str());

        const optional<size_t> chosen = fastestCudnnFrontendContestCandidate(contestants);
        if (attentionDiagnosticsVerbose()) {
            fprintf(stderr, "[thor attention] %s plans=%lld repeats=%zu candidates=%zu slots=%zu\n", operation.c_str(),
                    static_cast<long long>(contest.graph->get_execution_plan_count()), contest.repeatedConfigs,
                    contest.candidates.size(), buffers.packs.size());
            for (const AttentionContestCandidate& candidate : contest.candidates) {
                fprintf(stderr, "[thor attention]   %s score_ms=%.9g launches=%u%s%s\n", candidateIdentityString(candidate).c_str(),
                        static_cast<double>(candidate.score_ms), candidate.launches_per_sample, candidate.failed ? " failed: " : "",
                        candidate.rejection_reason.c_str());
            }
            fflush(stderr);
        }
        if (!chosen.has_value()) {
            ostringstream message;
            message << "cuDNN Frontend " << operation << " contest could not time any candidate.";
            for (const AttentionContestCandidate& candidate : contest.candidates) {
                message << " [" << candidateIdentityString(candidate) << " => " << candidate.rejection_reason << ']';
            }
            throw runtime_error(message.str());
        }
        const AttentionContestCandidate& winner = contest.candidates[chosen.value()];
        if (attentionDiagnosticsEnabled()) {
            fprintf(stderr, "[thor attention] %s %s selected %s score_ms=%.9g\n", operation.c_str(), descriptor.debugName.c_str(),
                    candidateIdentityString(winner).c_str(), static_cast<double>(winner.score_ms));
            fflush(stderr);
        }
        return winner.selection;
    }

    CudnnFrontendPlanSelection select(const CudnnAttentionDescriptor& descriptor,
                                      string_view passName,
                                      Stream stream,
                                      CudnnFrontendGraphFactory graphFactory) {
        ScopedGpu scopedGpu(stream.getGpuNum());
        const string key = descriptor.cacheKey(passName, stream.getGpuNum());
        return selections.getOrSelect(key, [&]() {
            return selectByContest(descriptor, graphFactory, stream, passName);
        });
    }

    CudnnFrontendExecutablePlan prepare(const CudnnAttentionDescriptor& descriptor,
                                        string_view passName,
                                        Stream stream,
                                        CudnnFrontendGraphFactory graphFactory) {
        CudnnFrontendPlanSelection selection = select(descriptor, passName, stream, graphFactory);
        return replayCudnnFrontendExecutablePlan(
            graphFactory, selection, stream.getCudnnHandle(), "SDPA " + string(passName));
    }

    struct AttentionGraphDefinition {
        shared_ptr<fe::graph::Graph> graph;
    };

    shared_ptr<fe::graph::Graph> makeForwardGraph(const CudnnAttentionDescriptor& descriptor) {
        descriptor.validateForward();

        AttentionGraphDefinition built;
        built.graph = make_shared<fe::graph::Graph>();
        built.graph->set_io_data_type(toFrontendDataType(descriptor.q.dataType))
            .set_intermediate_data_type(toFrontendDataType(descriptor.intermediateDataType))
            .set_compute_data_type(toFrontendDataType(descriptor.computeDataType));

        auto qRagged = descriptor.q.ragged ? raggedOffset(built.graph, "ragged_offset_q", UID_RAGGED_Q, descriptor.batchSize()) : nullptr;
        auto kRagged = descriptor.k.ragged ? raggedOffset(built.graph, "ragged_offset_k", UID_RAGGED_K, descriptor.batchSize()) : nullptr;
        auto vRagged = descriptor.v.ragged ? raggedOffset(built.graph, "ragged_offset_v", UID_RAGGED_V, descriptor.batchSize()) : nullptr;
        auto oRagged = descriptor.o.ragged ? raggedOffset(built.graph, "ragged_offset_o", UID_RAGGED_O, descriptor.batchSize()) : nullptr;

        auto q = makeAttentionTensor(built.graph, "q", UID_Q, descriptor.q, qRagged);
        auto k = makeAttentionTensor(built.graph, "k", UID_K, descriptor.k, kRagged);
        auto v = makeAttentionTensor(built.graph, "v", UID_V, descriptor.v, vRagged);

        if (!descriptor.useFp8) {
            auto attrs = fe::graph::SDPA_attributes().set_name(descriptor.debugName).set_generate_stats(descriptor.generateStats);
            attrs.set_attn_scale(descriptor.attentionScale.value_or(1.0f / sqrtf(static_cast<float>(descriptor.qkHeadDim()))));
            applyMaskOptions(attrs, descriptor);

            if (descriptor.usePaddingMask) {
                attrs.set_padding_mask(true)
                    .set_seq_len_q(seqLen(built.graph, "seq_len_q", UID_SEQ_Q, descriptor.batchSize()))
                    .set_seq_len_kv(seqLen(built.graph, "seq_len_kv", UID_SEQ_KV, descriptor.batchSize()));
            }
            if (descriptor.useBias) {
                AttentionTensorSpec fallback;
                const AttentionTensorSpec& biasSpec = scoreBiasSpecOrDefault(descriptor, descriptor.computeDataType, fallback);
                attrs.set_bias(tensor(built.graph, "bias", UID_BIAS, biasSpec.dimensions, biasSpec.strides, descriptor.computeDataType));
            }
            if (descriptor.usePagedKvCache) {
                const int64_t k_pages = pagedKvPageCountForTable(descriptor, "page_table_k");
                const int64_t v_pages = pagedKvPageCountForTable(descriptor, "page_table_v");
                attrs
                    .set_paged_attention_k_table(
                        tensor(built.graph,
                               "page_table_k",
                               UID_PAGE_TABLE_K,
                               {descriptor.batchSize(), 1, k_pages, 1},
                               {k_pages, k_pages, 1, 1},
                               DataType::INT32))
                    .set_paged_attention_v_table(
                        tensor(built.graph,
                               "page_table_v",
                               UID_PAGE_TABLE_V,
                               {descriptor.batchSize(), 1, v_pages, 1},
                               {v_pages, v_pages, 1, 1},
                               DataType::INT32))
                    .set_paged_attention_max_seq_len_kv(static_cast<int>(descriptor.pagedKv.maxSequenceLengthKv));
            }
            if (descriptor.dropout.probability > 0.0f) {
                if (descriptor.dropout.usePhilox) {
                    attrs.set_dropout(descriptor.dropout.probability,
                                      scalar(built.graph, "dropout_seed", UID_DROPOUT_SEED, DataType::INT64),
                                      scalar(built.graph, "dropout_offset", UID_DROPOUT_OFFSET, DataType::INT64));
                } else {
                    attrs.set_dropout(
                        tensor(built.graph,
                               "dropout_mask",
                               UID_DROPOUT_MASK,
                               {descriptor.batchSize(), descriptor.queryHeads(), descriptor.queryLength(), descriptor.keyValueLength()},
                               {descriptor.queryHeads() * descriptor.queryLength() * descriptor.keyValueLength(),
                                descriptor.queryLength() * descriptor.keyValueLength(),
                                descriptor.keyValueLength(),
                                1},
                               DataType::BOOLEAN),
                        scalar(built.graph, "dropout_scale", UID_DROPOUT_SCALE));
                }
            }

            auto [o, stats] = built.graph->sdpa(q, k, v, attrs);
            o->set_output(true)
                .set_uid(UID_O)
                .set_dim(descriptor.o.dimensions)
                .set_stride(descriptor.o.strides)
                .set_data_type(toFrontendDataType(descriptor.o.dataType));
            if (descriptor.o.ragged)
                o->set_ragged_offset(oRagged);
            if (descriptor.generateStats) {
                stats->set_output(true)
                    .set_uid(UID_STATS)
                    .set_dim({descriptor.batchSize(), descriptor.queryHeads(), descriptor.queryLength(), 1})
                    .set_stride({descriptor.queryHeads() * descriptor.queryLength(), descriptor.queryLength(), 1, 1})
                    .set_data_type(fe::DataType_t::FLOAT);
            }
        } else {
            auto attrs = fe::graph::SDPA_fp8_attributes().set_name(descriptor.debugName).set_generate_stats(descriptor.generateStats);
            attrs.set_attn_scale(descriptor.attentionScale.value_or(1.0f / sqrtf(static_cast<float>(descriptor.qkHeadDim()))));
            if (descriptor.maskKind == AttentionMaskKind::CausalTopLeft || descriptor.maskKind == AttentionMaskKind::CausalBottomRight) {
                // The FP8 frontend API currently exposes only set_causal_mask(bool), with no diagonal-alignment knob.
                // Keep bottom-right as a probe label only; it verifies that cuDNN still accepts the causal FP8 API for
                // uneven decode-like shapes, not that a bottom-right diagonal alignment was encoded.
                attrs.set_causal_mask(true);
            } else if (descriptor.maskKind != AttentionMaskKind::None) {
                throwInvalidAttention("FP8 cuDNN SDPA currently supports no mask or causal mask in this wrapper");
            }
            if (descriptor.usePaddingMask) {
                attrs.set_padding_mask(true)
                    .set_seq_len_q(seqLen(built.graph, "seq_len_q", UID_SEQ_Q, descriptor.batchSize()))
                    .set_seq_len_kv(seqLen(built.graph, "seq_len_kv", UID_SEQ_KV, descriptor.batchSize()));
            }
            if (descriptor.useBias) {
                AttentionTensorSpec fallback;
                const DataType biasDataType = attentionForwardBiasDataType(descriptor);
                const AttentionTensorSpec& biasSpec = scoreBiasSpecOrDefault(descriptor, biasDataType, fallback);
                attrs.set_bias(tensor(built.graph, "bias", UID_BIAS, biasSpec.dimensions, biasSpec.strides, biasDataType));
            }
            if (descriptor.dropout.probability > 0.0f) {
                if (descriptor.dropout.usePhilox) {
                    attrs.set_dropout(descriptor.dropout.probability,
                                      scalar(built.graph, "dropout_seed", UID_DROPOUT_SEED, DataType::INT64),
                                      scalar(built.graph, "dropout_offset", UID_DROPOUT_OFFSET, DataType::INT64));
                } else {
                    attrs.set_dropout(
                        tensor(built.graph,
                               "dropout_mask",
                               UID_DROPOUT_MASK,
                               {descriptor.batchSize(), descriptor.queryHeads(), descriptor.queryLength(), descriptor.keyValueLength()},
                               {descriptor.queryHeads() * descriptor.queryLength() * descriptor.keyValueLength(),
                                descriptor.queryLength() * descriptor.keyValueLength(),
                                descriptor.keyValueLength(),
                                1},
                               descriptor.q.dataType),
                        scalar(built.graph, "dropout_scale", UID_DROPOUT_SCALE));
                }
            }

            auto [o, stats, amaxS, amaxO] = built.graph->sdpa_fp8(q,
                                                                  k,
                                                                  v,
                                                                  scalar(built.graph, "descale_q", UID_DESCALE_Q),
                                                                  scalar(built.graph, "descale_k", UID_DESCALE_K),
                                                                  scalar(built.graph, "descale_v", UID_DESCALE_V),
                                                                  scalar(built.graph, "descale_s", UID_DESCALE_S),
                                                                  scalar(built.graph, "scale_s", UID_SCALE_S),
                                                                  scalar(built.graph, "scale_o", UID_SCALE_O),
                                                                  attrs);
            o->set_output(true)
                .set_uid(UID_O)
                .set_dim(descriptor.o.dimensions)
                .set_stride(descriptor.o.strides)
                .set_data_type(toFrontendDataType(descriptor.o.dataType));
            if (descriptor.generateStats)
                stats->set_output(true)
                    .set_uid(UID_STATS)
                    .set_dim({descriptor.batchSize(), descriptor.queryHeads(), descriptor.queryLength(), 1})
                    .set_stride({descriptor.queryHeads() * descriptor.queryLength(), descriptor.queryLength(), 1, 1})
                    .set_data_type(fe::DataType_t::FLOAT);
            amaxS->set_output(true)
                .set_uid(UID_AMAX_S)
                .set_dim({1, 1, 1, 1})
                .set_stride({1, 1, 1, 1})
                .set_data_type(fe::DataType_t::FLOAT);
            amaxO->set_output(true)
                .set_uid(UID_AMAX_O)
                .set_dim({1, 1, 1, 1})
                .set_stride({1, 1, 1, 1})
                .set_data_type(fe::DataType_t::FLOAT);
        }

        return built.graph;
    }

    shared_ptr<fe::graph::Graph> makeBackwardGraph(const CudnnAttentionDescriptor& descriptor) {
        descriptor.validateBackward();

        AttentionGraphDefinition built;
        built.graph = make_shared<fe::graph::Graph>();
        built.graph->set_io_data_type(toFrontendDataType(descriptor.q.dataType))
            .set_intermediate_data_type(toFrontendDataType(descriptor.intermediateDataType))
            .set_compute_data_type(toFrontendDataType(descriptor.computeDataType));

        // cuDNN 9.24's partially-ragged backward produced suite-order-sensitive
        // incorrect gradients for dense-Q/ragged-KV.  Normalize either mixed
        // sequence-domain combination to the established all-ragged THD backend:
        // the logically dense BSHD side receives a synthetic uniform partition,
        // while public/runtime tensors remain dense and no payload is copied.
        const bool mixedSequenceDomains = descriptor.q.ragged != descriptor.k.ragged;
        const bool backendQueryRagged = descriptor.q.ragged || mixedSequenceDomains;
        const bool backendKvRagged = descriptor.k.ragged || mixedSequenceDomains;
        const bool backendOutputRagged = descriptor.o.ragged || mixedSequenceDomains;
        auto qRagged = backendQueryRagged ? raggedOffset(built.graph, "ragged_offset_q", UID_RAGGED_Q, descriptor.batchSize()) : nullptr;
        auto kRagged = backendKvRagged ? raggedOffset(built.graph, "ragged_offset_k", UID_RAGGED_K, descriptor.batchSize()) : nullptr;
        auto vRagged = backendKvRagged ? raggedOffset(built.graph, "ragged_offset_v", UID_RAGGED_V, descriptor.batchSize()) : nullptr;
        auto oRagged = backendOutputRagged ? raggedOffset(built.graph, "ragged_offset_o", UID_RAGGED_O, descriptor.batchSize()) : nullptr;

        auto q = makeAttentionIoTensor(built.graph, "q", UID_Q, descriptor.q, qRagged);
        auto k = makeAttentionIoTensor(built.graph, "k", UID_K, descriptor.k, kRagged);
        auto v = makeAttentionIoTensor(built.graph, "v", UID_V, descriptor.v, vRagged);
        auto o = makeAttentionIoTensor(built.graph, "o", UID_O, descriptor.o, oRagged);
        auto dO = makeAttentionIoTensor(built.graph, "dO", UID_DO, descriptor.o, oRagged);
        auto stats = tensor(built.graph,
                            "stats",
                            UID_STATS,
                            {descriptor.batchSize(), descriptor.queryHeads(), descriptor.queryLength(), 1},
                            {descriptor.queryHeads() * descriptor.queryLength(), descriptor.queryLength(), 1, 1},
                            DataType::FP32);

        if (descriptor.useFp8) {
            auto attrs = fe::graph::SDPA_fp8_backward_attributes().set_name(descriptor.debugName + "_fp8_backward");
            attrs.set_attn_scale(descriptor.attentionScale.value_or(1.0f / sqrtf(static_cast<float>(descriptor.qkHeadDim()))));
            if (descriptor.maskKind == AttentionMaskKind::CausalTopLeft || descriptor.maskKind == AttentionMaskKind::CausalBottomRight) {
                attrs.set_causal_mask(true);
            } else if (descriptor.maskKind != AttentionMaskKind::None) {
                throwInvalidAttention("FP8 cuDNN SDPA backward currently supports no mask or causal mask in this wrapper");
            }

            auto [dQ, dK, dV, amaxDQ, amaxDK, amaxDV, amaxDP] =
                built.graph->sdpa_fp8_backward(q,
                                               k,
                                               v,
                                               o,
                                               dO,
                                               stats,
                                               scalar(built.graph, "descale_q", UID_DESCALE_Q),
                                               scalar(built.graph, "descale_k", UID_DESCALE_K),
                                               scalar(built.graph, "descale_v", UID_DESCALE_V),
                                               scalar(built.graph, "descale_o", UID_DESCALE_O),
                                               scalar(built.graph, "descale_do", UID_DESCALE_DO),
                                               scalar(built.graph, "descale_s", UID_DESCALE_S),
                                               scalar(built.graph, "descale_dp", UID_DESCALE_DP),
                                               scalar(built.graph, "scale_s", UID_SCALE_S),
                                               scalar(built.graph, "scale_dq", UID_SCALE_DQ),
                                               scalar(built.graph, "scale_dk", UID_SCALE_DK),
                                               scalar(built.graph, "scale_dv", UID_SCALE_DV),
                                               scalar(built.graph, "scale_dp", UID_SCALE_DP),
                                               attrs);
            dQ->set_output(true)
                .set_uid(UID_DQ)
                .set_dim(descriptor.q.dimensions)
                .set_stride(descriptor.q.strides)
                .set_data_type(toFrontendDataType(descriptor.q.dataType));
            dK->set_output(true)
                .set_uid(UID_DK)
                .set_dim(descriptor.k.dimensions)
                .set_stride(descriptor.k.strides)
                .set_data_type(toFrontendDataType(descriptor.k.dataType));
            dV->set_output(true)
                .set_uid(UID_DV)
                .set_dim(descriptor.v.dimensions)
                .set_stride(descriptor.v.strides)
                .set_data_type(toFrontendDataType(descriptor.v.dataType));
            amaxDQ->set_output(true)
                .set_uid(UID_AMAX_DQ)
                .set_dim({1, 1, 1, 1})
                .set_stride({1, 1, 1, 1})
                .set_data_type(fe::DataType_t::FLOAT);
            amaxDK->set_output(true)
                .set_uid(UID_AMAX_DK)
                .set_dim({1, 1, 1, 1})
                .set_stride({1, 1, 1, 1})
                .set_data_type(fe::DataType_t::FLOAT);
            amaxDV->set_output(true)
                .set_uid(UID_AMAX_DV)
                .set_dim({1, 1, 1, 1})
                .set_stride({1, 1, 1, 1})
                .set_data_type(fe::DataType_t::FLOAT);
            amaxDP->set_output(true)
                .set_uid(UID_AMAX_DP)
                .set_dim({1, 1, 1, 1})
                .set_stride({1, 1, 1, 1})
                .set_data_type(fe::DataType_t::FLOAT);

            return built.graph;
        }

        auto attrs = fe::graph::SDPA_backward_attributes()
                         .set_name(descriptor.debugName + "_backward")
                         .set_attn_scale(descriptor.attentionScale.value_or(1.0f / sqrtf(static_cast<float>(descriptor.qkHeadDim()))))
                         .set_compute_data_type(toFrontendDataType(descriptor.computeDataType));
        if (descriptor.deterministicBackward) {
            attrs.set_deterministic_algorithm(true);
        }
        applyMaskOptions(attrs, descriptor);
        if (descriptor.usePaddingMask) {
            attrs.set_padding_mask(true)
                .set_seq_len_q(seqLen(built.graph, "seq_len_q", UID_SEQ_Q, descriptor.batchSize()))
                .set_seq_len_kv(seqLen(built.graph, "seq_len_kv", UID_SEQ_KV, descriptor.batchSize()));
        }
        // cuDNN backward uses these whole-batch capacities to size THD/ragged
        // workspace. Keep them distinct from semantic S_max: packed ragged
        // tensors publish physical T separately, while synthesized dense THD uses
        // B*S_max.
        if (backendQueryRagged) {
            attrs.set_max_total_seq_len_q(descriptor.maxTotalQueryTokens());
        }
        if (backendKvRagged) {
            attrs.set_max_total_seq_len_kv(descriptor.maxTotalKeyValueTokens());
        }
        if (descriptor.useBias) {
            AttentionTensorSpec fallback;
            const AttentionTensorSpec& biasSpec = scoreBiasSpecOrDefault(descriptor, descriptor.computeDataType, fallback);
            attrs.set_bias(tensor(built.graph, "bias", UID_BIAS, biasSpec.dimensions, biasSpec.strides, descriptor.computeDataType));
            AttentionTensorSpec dBiasFallback;
            const AttentionTensorSpec& dBiasSpec = scoreDBiasSpecOrDefault(descriptor, dBiasFallback);
            attrs.set_dbias(tensor(built.graph, "dBias", UID_DBIA, dBiasSpec.dimensions, dBiasSpec.strides, dBiasSpec.dataType));
        }
        if (descriptor.dropout.probability > 0.0f) {
            if (!descriptor.dropout.usePhilox) {
                throwInvalidAttention("attention backward currently supports only Philox dropout seed/offset");
            }
            attrs.set_dropout(descriptor.dropout.probability,
                              scalar(built.graph, "dropout_seed", UID_DROPOUT_SEED, DataType::INT64),
                              scalar(built.graph, "dropout_offset", UID_DROPOUT_OFFSET, DataType::INT64));
        }

        auto [dQ, dK, dV] = built.graph->sdpa_backward(q, k, v, o, dO, stats, attrs);
        dQ->set_output(true).set_uid(UID_DQ).set_dim(descriptor.q.dimensions).set_stride(descriptor.q.strides);
        if (backendQueryRagged)
            dQ->set_ragged_offset(qRagged);
        dK->set_output(true).set_uid(UID_DK).set_dim(descriptor.k.dimensions).set_stride(descriptor.k.strides);
        if (backendKvRagged)
            dK->set_ragged_offset(kRagged);
        dV->set_output(true).set_uid(UID_DV).set_dim(descriptor.v.dimensions).set_stride(descriptor.v.strides);
        if (backendKvRagged)
            dV->set_ragged_offset(vRagged);

        return built.graph;
    }

    static constexpr size_t kSelectionCacheCapacity = 4096;
    CudnnFrontendPlanSelectionCache<string> selections{kSelectionCacheCapacity};
};

AttentionPlanRepository& repository() {
    static AttentionPlanRepository instance;
    return instance;
}

void insertTensor(unordered_map<int64_t, void*>& pack, int64_t uid, const Tensor& tensor) {
    pack[uid] = const_cast<void*>(static_cast<const void*>(tensor.getMemPtr<void>()));
}

void executeGraph(const CudnnFrontendExecutablePlan& executable,
                  unordered_map<int64_t, void*>& pack,
                  optional<Tensor>& workspace,
                  Stream stream,
                  string_view operationName) {
    const uint64_t requiredBytes = checkedCudnnWorkspaceSizeInBytes(executable.workspaceBytes(), operationName);
    void* workspacePointer = cudnnExecutionWorkspacePointer(workspace, requiredBytes, stream.getGpuNum(), operationName);
    executable.execute(stream.getCudnnHandle(), pack, workspacePointer);
}


}  // namespace

AttentionTensorSpec AttentionTensorSpec::bhsd(
    int64_t batch, int64_t heads, int64_t sequenceLength, int64_t headDim, DataType dataType) {
    return AttentionTensorSpec{
        {batch, heads, sequenceLength, headDim}, {heads * sequenceLength * headDim, sequenceLength * headDim, headDim, 1}, dataType, false};
}

AttentionTensorSpec AttentionTensorSpec::bshd(
    int64_t batch, int64_t heads, int64_t sequenceLength, int64_t headDim, DataType dataType) {
    // Semantic dimension order remains [B,H,S,D]; this stride maps those indices to BSHD physical storage.
    return AttentionTensorSpec{
        {batch, heads, sequenceLength, headDim}, {sequenceLength * heads * headDim, headDim, heads * headDim, 1}, dataType, false};
}

AttentionTensorSpec AttentionTensorSpec::fromLayout(AttentionTensorLayout layout,
                                                    int64_t batch,
                                                    int64_t heads,
                                                    int64_t sequenceLength,
                                                    int64_t headDim,
                                                    DataType dataType) {
    switch (layout) {
        case AttentionTensorLayout::BHSD:
            return bhsd(batch, heads, sequenceLength, headDim, dataType);
        case AttentionTensorLayout::BSHD:
            return bshd(batch, heads, sequenceLength, headDim, dataType);
    }
    throw std::invalid_argument("Unknown AttentionTensorLayout.");
}

string AttentionTensorSpec::toString() const {
    ostringstream out;
    out << "dim=" << joinInts(dimensions) << " stride=" << joinInts(strides) << " dtype=" << TensorDescriptor::getElementTypeName(dataType)
        << " ragged=" << ragged << " packedT=" << raggedPackedTokenCapacity;
    return out.str();
}

int64_t CudnnAttentionDescriptor::batchSize() const { return q.dimensions.at(0); }
int64_t CudnnAttentionDescriptor::queryHeads() const { return q.dimensions.at(1); }
int64_t CudnnAttentionDescriptor::keyValueHeads() const { return k.dimensions.at(1); }
int64_t CudnnAttentionDescriptor::queryLength() const { return q.dimensions.at(2); }
int64_t CudnnAttentionDescriptor::keyValueLength() const { return usePagedKvCache ? pagedKv.maxSequenceLengthKv : k.dimensions.at(2); }
int64_t CudnnAttentionDescriptor::maxTotalQueryTokens() const { return semanticMaxTotalTokens(q, "q"); }
int64_t CudnnAttentionDescriptor::maxTotalKeyValueTokens() const {
    return usePagedKvCache ? batchSize() * keyValueLength() : semanticMaxTotalTokens(k, "k");
}
int64_t CudnnAttentionDescriptor::qkHeadDim() const { return q.dimensions.at(3); }
int64_t CudnnAttentionDescriptor::vHeadDim() const { return v.dimensions.at(3); }

void CudnnAttentionDescriptor::validateForward() const {
    auto checkSpec = [](const AttentionTensorSpec& spec, string_view name) {
        if (spec.dimensions.size() != 4 || spec.strides.size() != 4)
            throwInvalidAttention(string(name) + " must have 4 dims and 4 strides in semantic [B,H,S,D] order");
        for (int64_t dim : spec.dimensions) {
            if (dim <= 0)
                throwInvalidAttention(string(name) + " dimensions must be positive: " + joinInts(spec.dimensions));
        }
        for (int64_t stride : spec.strides) {
            if (stride < 0)
                throwInvalidAttention(string(name) + " strides must be non-negative: " + joinInts(spec.strides));
        }
        if (spec.strides[3] != 1)
            throwInvalidAttention(string(name) + " head dimension must be stride-1 for cuDNN SDPA fast kernels");
        if (spec.raggedPackedTokenCapacity < 0)
            throwInvalidAttention(string(name) + " packed ragged token capacity must be non-negative");
        if (!spec.ragged && spec.raggedPackedTokenCapacity != 0)
            throwInvalidAttention(string(name) + " dense attention tensor cannot carry a packed ragged token capacity");
        if (spec.ragged && spec.raggedPackedTokenCapacity > 0 &&
            spec.raggedPackedTokenCapacity < spec.dimensions[2])
            throwInvalidAttention(string(name) + " packed ragged token capacity must be >= semantic S_max");
    };

    checkSpec(q, "q");
    checkSpec(k, "k");
    checkSpec(v, "v");
    checkSpec(o, "o");

    if (q.dimensions[0] != o.dimensions[0])
        throwInvalidAttention("q/o batch dimensions must match");
    if (!usePagedKvCache && (q.dimensions[0] != k.dimensions[0] || q.dimensions[0] != v.dimensions[0]))
        throwInvalidAttention("non-paged attention requires q/k/v batch dimensions to match");
    if (k.dimensions[1] != v.dimensions[1])
        throwInvalidAttention("k/v head counts must match");
    if (q.dimensions[1] % k.dimensions[1] != 0)
        throwInvalidAttention("query heads must be an integer multiple of key/value heads for MHA/MQA/GQA");
    if (q.dimensions[2] != o.dimensions[2])
        throwInvalidAttention("q and o sequence lengths must match");
    if (!usePagedKvCache && k.dimensions[2] != v.dimensions[2])
        throwInvalidAttention("k/v sequence lengths must match");
    if (q.dimensions[3] != k.dimensions[3])
        throwInvalidAttention("q/k head dimensions must match");
    if (v.dimensions[3] != o.dimensions[3])
        throwInvalidAttention("v/o head dimensions must match");
    if (q.dimensions[1] != o.dimensions[1])
        throwInvalidAttention("q/o head counts must match");

    const bool fp8Mode = useFp8 || isFp8(q.dataType) || isFp8(k.dataType) || isFp8(v.dataType) || isFp8(o.dataType);
    if (fp8Mode) {
        if (!useFp8)
            throwInvalidAttention("FP8 tensor dtypes require descriptor.useFp8=true so the FP8 cuDNN SDPA API is used");
        if (!isFp8(q.dataType) || !isFp8(k.dataType) || !isFp8(v.dataType) || !isFp8(o.dataType))
            throwInvalidAttention("FP8 attention requires q/k/v/o to all be FP8 tensors in this wrapper");
        if (q.dataType != k.dataType || q.dataType != v.dataType || q.dataType != o.dataType)
            throwInvalidAttention("FP8 attention requires q/k/v/o to use the same FP8 format in this wrapper");
        if (q.dimensions[3] % 16 != 0 || v.dimensions[3] % 16 != 0)
            throwInvalidAttention("FP8 attention head dimensions must be multiples of 16");
        if ((q.dimensions[3] > 128 || v.dimensions[3] > 128) && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("FP8 cuDNN SDPA forward is enabled only for qk/v head dimensions <= 128 on the validated support surface");
        if ((maskKind == AttentionMaskKind::SlidingWindowTopLeft || maskKind == AttentionMaskKind::SlidingWindowBottomRight) &&
            !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("FP8 cuDNN SDPA forward is enabled only for no-mask or causal-mask cases on the validated support surface");
        if (maskKind == AttentionMaskKind::CausalBottomRight && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention(
                "FP8 cuDNN SDPA exposes only a boolean causal mask in this wrapper; bottom-right/decode diagonal semantics are not enabled");
        if (useAlibiMask && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("FP8 cuDNN SDPA ALiBi is not enabled on the validated support surface");
        if (useBias && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("cuDNN FP8 SDPA does not support additive score bias on the validated support surface");
        if (dropout.probability != 0.0f && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("cuDNN FP8 SDPA dropout is not supported on the validated support surface");
        if (usePagedKvCache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("FP8 cuDNN SDPA paged KV cache is not enabled on the validated support surface");
        if (q.dimensions[2] == 1 && keyValueLength() > 1 && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("FP8 cuDNN SDPA decode-style Sq=1 forward is not enabled on the validated support surface");
    } else {
        if (!isFp16OrBf16(q.dataType) || q.dataType != k.dataType || q.dataType != v.dataType || q.dataType != o.dataType)
            throwInvalidAttention("non-FP8 attention requires q/k/v/o to be the same FP16 or BF16 dtype");
        if (q.dimensions[3] % 8 != 0 || v.dimensions[3] % 8 != 0)
            throwInvalidAttention("FP16/BF16 attention head dimensions must be multiples of 8");
    }

    if (computeDataType != DataType::FP32)
        throwInvalidAttention("computeDataType should be FP32 for numerically stable cuDNN SDPA");
    if (intermediateDataType != DataType::FP32)
        throwInvalidAttention("intermediateDataType should be FP32 for numerically stable cuDNN SDPA");
    const bool anyRagged = q.ragged || k.ragged || v.ragged || o.ragged;
    if (anyRagged && !usePaddingMask)
        throwInvalidAttention("ragged attention requires usePaddingMask=true so cuDNN consumes the sequence lengths derived from canonical row partitions");
    if (anyRagged) {
        if (q.ragged != o.ragged)
            throwInvalidAttention("ragged attention requires Q and O to either both be ragged or both be dense");
        if (k.ragged != v.ragged)
            throwInvalidAttention("ragged attention requires K and V to either both be ragged or both be dense");
        if (q.ragged && (!hasBshdPackedStrides(q) || !hasBshdPackedStrides(o)))
            throwInvalidAttention(
                "ragged Q/O attention requires BSHD physical layouts because ragged offsets index packed token-contiguous THD storage");
        if (k.ragged && (!hasBshdPackedStrides(k) || !hasBshdPackedStrides(v)))
            throwInvalidAttention(
                "ragged K/V attention requires BSHD physical layouts because ragged offsets index packed token-contiguous THD storage");
        if (usePagedKvCache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("ragged attention and paged KV cache are separate variable-length modes and cannot be combined");
        if (useFp8 && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("ragged FP8 attention is not enabled until FP8 forward is validated for packed variable-length layouts");
    }
    if (useBias) {
        AttentionTensorSpec fallback;
        const DataType biasDataType = attentionForwardBiasDataType(*this);
        const AttentionTensorSpec& biasSpec = scoreBiasSpecOrDefault(*this, biasDataType, fallback);
        validateScoreBiasSpec(biasSpec, *this, "bias", biasDataType, true);
    }

    if (useAlibiMask) {
        const bool usesCausalDiagonal = maskKind == AttentionMaskKind::CausalTopLeft ||
                                        maskKind == AttentionMaskKind::CausalBottomRight ||
                                        maskKind == AttentionMaskKind::SlidingWindowTopLeft ||
                                        maskKind == AttentionMaskKind::SlidingWindowBottomRight;
        if ((!usesCausalDiagonal || diagonalRightBound != 0) && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention(
                "ALiBi requires causal diagonal masking with diagonalRightBound == 0 because cuDNN rejects ALiBi with positive right bounds");
    }
    if ((maskKind == AttentionMaskKind::CausalBottomRight || maskKind == AttentionMaskKind::SlidingWindowBottomRight) &&
        (useBias || useAlibiMask || dropout.probability > 0.0f) && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
        throwInvalidAttention(
            "bottom-right/decode attention currently requires additive bias, ALiBi, and dropout to be disabled in the cuDNN primary SDPA path");
    if (usePagedKvCache) {
        if (pagedKv.maxSequenceLengthKv <= 0)
            throwInvalidAttention("paged KV attention requires pagedKv.maxSequenceLengthKv > 0");
        if (!usePaddingMask)
            throwInvalidAttention("paged KV attention requires usePaddingMask=true with q/kv sequence length tensors");
        if (useBias && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("paged KV attention with additive bias is disabled until the paged-bias layout is defined");
        if (dropout.probability > 0.0f && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
            throwInvalidAttention("paged KV attention is inference-only and cannot currently be combined with dropout");
        if (k.dimensions[2] <= 0 || v.dimensions[2] <= 0)
            throwInvalidAttention("paged KV K/V container block sizes must be positive");
    }
    if (dropout.probability < 0.0f || dropout.probability >= 1.0f)
        throwInvalidAttention("dropout probability must be in [0, 1)");
}

void CudnnAttentionDescriptor::validateBackward() const {
    validateForward();
    if (usePagedKvCache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled())
        throwInvalidAttention("paged KV attention backward is not enabled; the paged KV path is inference-only until training semantics are defined");
    const bool anyRagged = q.ragged || k.ragged || v.ragged || o.ragged;
    if (!q.ragged && k.ragged && (!hasBshdPackedStrides(q) || !hasBshdPackedStrides(o))) {
        throwInvalidAttention(
            "dense-Q/ragged-KV backward requires packed BSHD Q/O so Thor can normalize the dense query domain to uniform THD offsets");
    }
    if (q.ragged && !k.ragged && (!hasBshdPackedStrides(k) || !hasBshdPackedStrides(v))) {
        throwInvalidAttention(
            "ragged-Q/dense-KV backward requires packed BSHD K/V so Thor can normalize the dense key/value domain to uniform THD offsets");
    }
    if (useFp8 && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
        throwInvalidAttention(
            "cuDNN FP8 SDPA backward is not supported on the validated support surface; FP8 attention is forward-only in Thor");
    }
    if (useFp8) {
        if (useBias)
            throwInvalidAttention("FP8 attention backward does not expose additive bias/dBias in the current cuDNN Frontend API");
        if (dropout.probability > 0.0f)
            throwInvalidAttention("FP8 attention backward does not support dropout in the current cuDNN Frontend API");
        if (usePaddingMask || anyRagged)
            throwInvalidAttention("FP8 attention backward does not expose padding-mask or ragged sequence-length tensors in the current wrapper");
        if (usePagedKvCache)
            throwInvalidAttention("FP8 attention backward does not support paged KV cache in the current wrapper");
        if (maskKind != AttentionMaskKind::None && maskKind != AttentionMaskKind::CausalTopLeft && maskKind != AttentionMaskKind::CausalBottomRight)
            throwInvalidAttention("FP8 attention backward currently supports only no mask or causal mask in the current wrapper");
    }
    if (anyRagged && useBias && !experimentalCudnnRaggedBiasBackwardProbeEnabled())
        throwInvalidAttention(
            "cuDNN primary SDPA backward does not support ragged offsets with additive bias; ragged additive bias is forward-only "
            "until a supported dBias/backward path is implemented. Set THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD=1 "
            "to bypass this guard for cuDNN support-surface probing only.");
    if (useBias) {
        AttentionTensorSpec fallback;
        const DataType biasDataType = attentionForwardBiasDataType(*this);
        const AttentionTensorSpec& biasSpec = scoreBiasSpecOrDefault(*this, biasDataType, fallback);
        // cuDNN backward is reliable for dense bias and batch/head-broadcast bias. Sequence-broadcast
        // bias is lowered by production autodiff through an explicit dense materialization; keep the native
        // cuDNN sequence-broadcast path behind the support-surface probe because some shapes are rejected on
        // SM120 and some accepted Skv-vector shapes produce incorrect gradients.
        validateScoreBiasSpec(biasSpec, *this, "bias", biasDataType, true);
        if (scoreBiasUsesSequenceBroadcast(biasSpec, *this) && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
            throwInvalidAttention(
                "cuDNN SDPA backward with additive bias broadcast across Sq or Skv is not enabled directly; Thor production "
                "autodiff must materialize a dense [B,Hq,Sq,Skv] score bias before attention backward and then reduce dBias "
                "back to the public bias shape");
        }

        AttentionTensorSpec dBiasFallback;
        const AttentionTensorSpec& dBiasSpec = scoreDBiasSpecOrDefault(*this, dBiasFallback);
        validateScoreBiasSpec(dBiasSpec, *this, "dBias", dBiasSpec.dataType, false);
        if (!isSupportedAttentionDBiasDataType(dBiasSpec.dataType, *this)) {
            throwInvalidAttention("additive-bias backward dBias dtype must be either the q tensor dtype or the attention compute dtype");
        }
    }
    if (!generateStats)
        throwInvalidAttention("backward requires descriptor.generateStats=true in the corresponding forward pass");
}

string CudnnAttentionDescriptor::cacheKey(string_view passName, int gpuNum) const {
    ostringstream out;
    out << "gpu=" << gpuNum << ";pass=" << passName << ';';
    appendSpec(out, "q", q);
    appendSpec(out, "k", k);
    appendSpec(out, "v", v);
    appendSpec(out, "o", o);
    out << "compute=" << TensorDescriptor::getElementTypeName(computeDataType) << ';';
    out << "intermediate=" << TensorDescriptor::getElementTypeName(intermediateDataType) << ';';
    out << "scale=" << (attentionScale.has_value() ? to_string(attentionScale.value()) : string("default")) << ';';
    out << "mask=" << static_cast<int>(maskKind) << ";left=" << diagonalLeftBound << ";right=" << diagonalRightBound << ';';
    out << "stats=" << generateStats << ";detBwd=" << deterministicBackward << ";pad=" << usePaddingMask << ";alibi=" << useAlibiMask
        << ";bias=" << useBias << ";paged=" << usePagedKvCache << ";fp8=" << useFp8 << ';';
    if (useBias) {
        AttentionTensorSpec fallback;
        const DataType biasDataType = attentionForwardBiasDataType(*this);
        const AttentionTensorSpec& biasSpec = scoreBiasSpecOrDefault(*this, biasDataType, fallback);
        appendSpec(out, "bias", biasSpec);
        AttentionTensorSpec dBiasFallback;
        const AttentionTensorSpec& dBiasSpec = scoreDBiasSpecOrDefault(*this, dBiasFallback);
        appendSpec(out, "dBias", dBiasSpec);
    }
    out << "dropP=" << dropout.probability << ";dropPhilox=" << dropout.usePhilox << ';';
    out << "pagedMax=" << pagedKv.maxSequenceLengthKv << ';';
    return out.str();
}

CudnnScaledDotProductAttention& CudnnScaledDotProductAttention::instance() {
    static CudnnScaledDotProductAttention executor;
    return executor;
}

CudnnAttentionExecutablePlan CudnnScaledDotProductAttention::prepareForward(const CudnnAttentionDescriptor& descriptor,
                                                                              const CudnnAttentionForwardArgs& args,
                                                                              Stream stream) {
    CudnnAttentionDescriptor runtimeDescriptor =
        descriptorWithRuntimeBiasSpec(descriptor, args.bias, attentionForwardBiasDataType(descriptor));
    runtimeDescriptor.validateForward();
    const int gpuNum = stream.getGpuNum();
    CudnnFrontendExecutablePlan executable = repository().prepareForward(runtimeDescriptor, stream);
    return CudnnAttentionExecutablePlan(runtimeDescriptor,
                                        CudnnAttentionExecutablePlan::Pass::Forward,
                                        gpuNum,
                                        std::move(executable));
}

CudnnAttentionExecutablePlan CudnnScaledDotProductAttention::prepareBackward(const CudnnAttentionDescriptor& descriptor,
                                                                               const CudnnAttentionBackwardArgs& args,
                                                                               Stream stream) {
    CudnnAttentionDescriptor runtimeDescriptor =
        descriptorWithRuntimeBiasSpec(descriptor, args.bias, attentionForwardBiasDataType(descriptor));
    runtimeDescriptor = descriptorWithRuntimeDBiasSpec(runtimeDescriptor, args.dBias);
    runtimeDescriptor.validateBackward();
    const int gpuNum = stream.getGpuNum();
    CudnnFrontendExecutablePlan executable = repository().prepareBackward(runtimeDescriptor, stream);
    return CudnnAttentionExecutablePlan(runtimeDescriptor,
                                        CudnnAttentionExecutablePlan::Pass::Backward,
                                        gpuNum,
                                        std::move(executable));
}

void CudnnScaledDotProductAttention::forward(const CudnnAttentionExecutablePlan& plan,
                                             const CudnnAttentionForwardArgs& args,
                                             optional<Tensor>& workspace,
                                             Stream stream) {
    if (!plan.isForward()) {
        throw invalid_argument("cuDNN attention forward requires a forward executable plan.");
    }
    const CudnnAttentionDescriptor& runtimeDescriptor = plan.descriptor();
    runtimeDescriptor.validateForward();
    const int gpuNum = stream.getGpuNum();
    if (gpuNum != plan.gpuNum()) {
        throw invalid_argument("cuDNN attention forward executable plan cannot move between GPUs.");
    }
    requireGpuTensor(args.q, "q", gpuNum);
    requireGpuTensor(args.k, "k", gpuNum);
    requireGpuTensor(args.v, "v", gpuNum);
    requireGpuTensor(args.o, "o", gpuNum);
    requireTensorMatchesSpec(args.q, runtimeDescriptor.q, "q");
    requireTensorMatchesSpec(args.k, runtimeDescriptor.k, "k");
    requireTensorMatchesSpec(args.v, runtimeDescriptor.v, "v");
    requireTensorMatchesSpec(args.o, runtimeDescriptor.o, "o");

#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
    // Scope includes per-call pointer binding, ragged metadata conversion and
    // cuDNN submission, but excludes placement and public API scheduling.
    ScopedCudnnSdpaAllocationAudit allocationAudit(1);
#endif
    unordered_map<int64_t, void*> pack;
    insertTensor(pack, UID_Q, args.q);
    insertTensor(pack, UID_K, args.k);
    insertTensor(pack, UID_V, args.v);
    insertTensor(pack, UID_O, args.o);

    if (runtimeDescriptor.generateStats) {
        requireOptionalGpuTensor(args.stats, "stats", gpuNum);
        insertTensor(pack, UID_STATS, args.stats.value());
    }
    if (runtimeDescriptor.useBias) {
        requireOptionalGpuTensor(args.bias, "bias", gpuNum);
        requireAttentionBiasMatchesDescriptor(args.bias.value(), runtimeDescriptor, "bias");
        insertTensor(pack, UID_BIAS, args.bias.value());
    }
    const bool ragged = runtimeDescriptor.q.ragged || runtimeDescriptor.k.ragged || runtimeDescriptor.v.ragged || runtimeDescriptor.o.ragged;
    if (ragged) {
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
        setCudnnAllocationAuditStage(1, 2);  // metadata preparation
#endif
        prepareCanonicalRaggedMetadata(
            runtimeDescriptor, args.q, args.k, args.qRowPartitionOffsets, args.kvRowPartitionOffsets, args.raggedScratch, stream);
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
        setCudnnAllocationAuditStage(1, 1);  // binding and validation
#endif
    }
    if (runtimeDescriptor.usePaddingMask) {
        if (ragged) {
            const Tensor& qLengths = args.raggedScratch->seqLenQ;
            const Tensor& kvLengths = args.raggedScratch->seqLenKv;
            requireSeqLenMatchesDescriptor(qLengths, runtimeDescriptor, "seqLenQ");
            requireSeqLenMatchesDescriptor(kvLengths, runtimeDescriptor, "seqLenKv");
            insertTensor(pack, UID_SEQ_Q, qLengths);
            insertTensor(pack, UID_SEQ_KV, kvLengths);
        } else {
            requireOptionalGpuTensor(args.seqLenQ, "seqLenQ", gpuNum);
            requireOptionalGpuTensor(args.seqLenKv, "seqLenKv", gpuNum);
            requireSeqLenMatchesDescriptor(args.seqLenQ.value(), runtimeDescriptor, "seqLenQ");
            requireSeqLenMatchesDescriptor(args.seqLenKv.value(), runtimeDescriptor, "seqLenKv");
            insertTensor(pack, UID_SEQ_Q, args.seqLenQ.value());
            insertTensor(pack, UID_SEQ_KV, args.seqLenKv.value());
        }
    }
    if (ragged) {
        if (runtimeDescriptor.q.ragged) {
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->qElementOffsets, runtimeDescriptor, "qElementOffsets");
            insertTensor(pack, UID_RAGGED_Q, args.raggedScratch->qElementOffsets);
        }
        if (runtimeDescriptor.k.ragged) {
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->kElementOffsets, runtimeDescriptor, "kElementOffsets");
            insertTensor(pack, UID_RAGGED_K, args.raggedScratch->kElementOffsets);
        }
        if (runtimeDescriptor.v.ragged) {
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->vElementOffsets, runtimeDescriptor, "vElementOffsets");
            insertTensor(pack, UID_RAGGED_V, args.raggedScratch->vElementOffsets);
        }
        if (runtimeDescriptor.o.ragged) {
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->oElementOffsets, runtimeDescriptor, "oElementOffsets");
            insertTensor(pack, UID_RAGGED_O, args.raggedScratch->oElementOffsets);
        }
    }
    if (runtimeDescriptor.dropout.probability > 0.0f) {
        if (runtimeDescriptor.dropout.usePhilox) {
            requireOptionalGpuTensor(args.dropoutSeed, "dropoutSeed", gpuNum);
            requireOptionalGpuTensor(args.dropoutOffset, "dropoutOffset", gpuNum);
            requireDropoutScalarMatchesDescriptor(args.dropoutSeed.value(), "dropoutSeed");
            requireDropoutScalarMatchesDescriptor(args.dropoutOffset.value(), "dropoutOffset");
            insertTensor(pack, UID_DROPOUT_SEED, args.dropoutSeed.value());
            insertTensor(pack, UID_DROPOUT_OFFSET, args.dropoutOffset.value());
        } else {
            requireOptionalGpuTensor(args.dropoutMask, "dropoutMask", gpuNum);
            requireOptionalGpuTensor(args.dropoutScale, "dropoutScale", gpuNum);
            insertTensor(pack, UID_DROPOUT_MASK, args.dropoutMask.value());
            insertTensor(pack, UID_DROPOUT_SCALE, args.dropoutScale.value());
        }
    }
    if (runtimeDescriptor.usePagedKvCache) {
        requireOptionalGpuTensor(args.pageTableK, "pageTableK", gpuNum);
        requireOptionalGpuTensor(args.pageTableV, "pageTableV", gpuNum);
        requirePagedKvTableMatchesDescriptor(args.pageTableK.value(), runtimeDescriptor, "pageTableK");
        requirePagedKvTableMatchesDescriptor(args.pageTableV.value(), runtimeDescriptor, "pageTableV");
        insertTensor(pack, UID_PAGE_TABLE_K, args.pageTableK.value());
        insertTensor(pack, UID_PAGE_TABLE_V, args.pageTableV.value());
    }
    if (runtimeDescriptor.useFp8) {
        requireOptionalGpuTensor(args.descaleQ, "descaleQ", gpuNum);
        requireOptionalGpuTensor(args.descaleK, "descaleK", gpuNum);
        requireOptionalGpuTensor(args.descaleV, "descaleV", gpuNum);
        requireOptionalGpuTensor(args.descaleS, "descaleS", gpuNum);
        requireOptionalGpuTensor(args.scaleS, "scaleS", gpuNum);
        requireOptionalGpuTensor(args.scaleO, "scaleO", gpuNum);
        requireOptionalGpuTensor(args.amaxS, "amaxS", gpuNum);
        requireOptionalGpuTensor(args.amaxO, "amaxO", gpuNum);
        requireFp8ScaleScalarMatchesDescriptor(args.descaleQ.value(), "descaleQ");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleK.value(), "descaleK");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleV.value(), "descaleV");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleS.value(), "descaleS");
        requireFp8ScaleScalarMatchesDescriptor(args.scaleS.value(), "scaleS");
        requireFp8ScaleScalarMatchesDescriptor(args.scaleO.value(), "scaleO");
        requireFp8ScaleScalarMatchesDescriptor(args.amaxS.value(), "amaxS");
        requireFp8ScaleScalarMatchesDescriptor(args.amaxO.value(), "amaxO");
        insertTensor(pack, UID_DESCALE_Q, args.descaleQ.value());
        insertTensor(pack, UID_DESCALE_K, args.descaleK.value());
        insertTensor(pack, UID_DESCALE_V, args.descaleV.value());
        insertTensor(pack, UID_DESCALE_S, args.descaleS.value());
        insertTensor(pack, UID_SCALE_S, args.scaleS.value());
        insertTensor(pack, UID_SCALE_O, args.scaleO.value());
        insertTensor(pack, UID_AMAX_S, args.amaxS.value());
        insertTensor(pack, UID_AMAX_O, args.amaxO.value());
    }

#ifdef THOR_DEBUG
    attentionTestExecutionCounters().forwardCalls += 1;
#endif
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
    setCudnnAllocationAuditStage(1, 3);  // workspace and executable submission
#endif
    executeGraph(plan.executable_, pack, workspace, stream, "SDPA forward");
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
    setCudnnAllocationAuditStage(1, 1);  // include pack teardown in binding
#endif
}

void CudnnScaledDotProductAttention::backward(const CudnnAttentionExecutablePlan& plan,
                                              const CudnnAttentionBackwardArgs& args,
                                              optional<Tensor>& workspace,
                                              Stream stream) {
    if (!plan.isBackward()) {
        throw invalid_argument("cuDNN attention backward requires a backward executable plan.");
    }
    const CudnnAttentionDescriptor& runtimeDescriptor = plan.descriptor();
    runtimeDescriptor.validateBackward();
    const int gpuNum = stream.getGpuNum();
    if (gpuNum != plan.gpuNum()) {
        throw invalid_argument("cuDNN attention backward executable plan cannot move between GPUs.");
    }
    requireGpuTensor(args.q, "q", gpuNum);
    requireGpuTensor(args.k, "k", gpuNum);
    requireGpuTensor(args.v, "v", gpuNum);
    requireGpuTensor(args.o, "o", gpuNum);
    requireGpuTensor(args.dO, "dO", gpuNum);
    requireGpuTensor(args.stats, "stats", gpuNum);
    requireGpuTensor(args.dQ, "dQ", gpuNum);
    requireGpuTensor(args.dK, "dK", gpuNum);
    requireGpuTensor(args.dV, "dV", gpuNum);

#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
    // Attribute backward binding and execution to the backward scope (phase 2).
    ScopedCudnnSdpaAllocationAudit allocationAudit(2);
#endif
    unordered_map<int64_t, void*> pack;
    insertTensor(pack, UID_Q, args.q);
    insertTensor(pack, UID_K, args.k);
    insertTensor(pack, UID_V, args.v);
    insertTensor(pack, UID_O, args.o);
    insertTensor(pack, UID_DO, args.dO);
    insertTensor(pack, UID_STATS, args.stats);
    insertTensor(pack, UID_DQ, args.dQ);
    insertTensor(pack, UID_DK, args.dK);
    insertTensor(pack, UID_DV, args.dV);

    if (runtimeDescriptor.useBias) {
        requireOptionalGpuTensor(args.bias, "bias", gpuNum);
        requireAttentionBiasMatchesDescriptor(args.bias.value(), runtimeDescriptor, "bias");
        requireOptionalGpuTensor(args.dBias, "dBias", gpuNum);
        requireAttentionDBiasMatchesDescriptor(args.dBias.value(), runtimeDescriptor, "dBias");
        insertTensor(pack, UID_BIAS, args.bias.value());
        insertTensor(pack, UID_DBIA, args.dBias.value());
    }
    const bool ragged = runtimeDescriptor.q.ragged || runtimeDescriptor.k.ragged || runtimeDescriptor.v.ragged || runtimeDescriptor.o.ragged;
    if (ragged) {
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
        setCudnnAllocationAuditStage(2, 2);  // metadata preparation
#endif
        prepareCanonicalRaggedMetadata(
            runtimeDescriptor, args.q, args.k, args.qRowPartitionOffsets, args.kvRowPartitionOffsets, args.raggedScratch, stream);
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
        setCudnnAllocationAuditStage(2, 1);  // binding and validation
#endif
    }
    if (runtimeDescriptor.usePaddingMask) {
        if (ragged) {
            const Tensor& qLengths = args.raggedScratch->seqLenQ;
            const Tensor& kvLengths = args.raggedScratch->seqLenKv;
            requireSeqLenMatchesDescriptor(qLengths, runtimeDescriptor, "seqLenQ");
            requireSeqLenMatchesDescriptor(kvLengths, runtimeDescriptor, "seqLenKv");
            insertTensor(pack, UID_SEQ_Q, qLengths);
            insertTensor(pack, UID_SEQ_KV, kvLengths);
        } else {
            requireOptionalGpuTensor(args.seqLenQ, "seqLenQ", gpuNum);
            requireOptionalGpuTensor(args.seqLenKv, "seqLenKv", gpuNum);
            requireSeqLenMatchesDescriptor(args.seqLenQ.value(), runtimeDescriptor, "seqLenQ");
            requireSeqLenMatchesDescriptor(args.seqLenKv.value(), runtimeDescriptor, "seqLenKv");
            insertTensor(pack, UID_SEQ_Q, args.seqLenQ.value());
            insertTensor(pack, UID_SEQ_KV, args.seqLenKv.value());
        }
    }
    if (ragged) {
        const bool mixedSequenceDomains = runtimeDescriptor.q.ragged != runtimeDescriptor.k.ragged;
        const bool backendQueryRagged = runtimeDescriptor.q.ragged || mixedSequenceDomains;
        const bool backendKvRagged = runtimeDescriptor.k.ragged || mixedSequenceDomains;
        const bool backendOutputRagged = runtimeDescriptor.o.ragged || mixedSequenceDomains;
        if (backendQueryRagged) {
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->qElementOffsets, runtimeDescriptor, "qElementOffsets");
            insertTensor(pack, UID_RAGGED_Q, args.raggedScratch->qElementOffsets);
        }
        if (backendKvRagged) {
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->kElementOffsets, runtimeDescriptor, "kElementOffsets");
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->vElementOffsets, runtimeDescriptor, "vElementOffsets");
            insertTensor(pack, UID_RAGGED_K, args.raggedScratch->kElementOffsets);
            insertTensor(pack, UID_RAGGED_V, args.raggedScratch->vElementOffsets);
        }
        if (backendOutputRagged) {
            requireRaggedOffsetMatchesDescriptor(args.raggedScratch->oElementOffsets, runtimeDescriptor, "oElementOffsets");
            insertTensor(pack, UID_RAGGED_O, args.raggedScratch->oElementOffsets);
        }
    }
    if (runtimeDescriptor.dropout.probability > 0.0f && runtimeDescriptor.dropout.usePhilox) {
        requireOptionalGpuTensor(args.dropoutSeed, "dropoutSeed", gpuNum);
        requireOptionalGpuTensor(args.dropoutOffset, "dropoutOffset", gpuNum);
        requireDropoutScalarMatchesDescriptor(args.dropoutSeed.value(), "dropoutSeed");
        requireDropoutScalarMatchesDescriptor(args.dropoutOffset.value(), "dropoutOffset");
        insertTensor(pack, UID_DROPOUT_SEED, args.dropoutSeed.value());
        insertTensor(pack, UID_DROPOUT_OFFSET, args.dropoutOffset.value());
    }
    if (runtimeDescriptor.useFp8) {
        requireOptionalGpuTensor(args.descaleQ, "descaleQ", gpuNum);
        requireOptionalGpuTensor(args.descaleK, "descaleK", gpuNum);
        requireOptionalGpuTensor(args.descaleV, "descaleV", gpuNum);
        requireOptionalGpuTensor(args.descaleO, "descaleO", gpuNum);
        requireOptionalGpuTensor(args.descaleDO, "descaleDO", gpuNum);
        requireOptionalGpuTensor(args.descaleS, "descaleS", gpuNum);
        requireOptionalGpuTensor(args.descaleDP, "descaleDP", gpuNum);
        requireOptionalGpuTensor(args.scaleS, "scaleS", gpuNum);
        requireOptionalGpuTensor(args.scaleDQ, "scaleDQ", gpuNum);
        requireOptionalGpuTensor(args.scaleDK, "scaleDK", gpuNum);
        requireOptionalGpuTensor(args.scaleDV, "scaleDV", gpuNum);
        requireOptionalGpuTensor(args.scaleDP, "scaleDP", gpuNum);
        requireOptionalGpuTensor(args.amaxDQ, "amaxDQ", gpuNum);
        requireOptionalGpuTensor(args.amaxDK, "amaxDK", gpuNum);
        requireOptionalGpuTensor(args.amaxDV, "amaxDV", gpuNum);
        requireOptionalGpuTensor(args.amaxDP, "amaxDP", gpuNum);
        requireFp8ScaleScalarMatchesDescriptor(args.descaleQ.value(), "descaleQ");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleK.value(), "descaleK");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleV.value(), "descaleV");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleO.value(), "descaleO");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleDO.value(), "descaleDO");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleS.value(), "descaleS");
        requireFp8ScaleScalarMatchesDescriptor(args.descaleDP.value(), "descaleDP");
        requireFp8ScaleScalarMatchesDescriptor(args.scaleS.value(), "scaleS");
        requireFp8ScaleScalarMatchesDescriptor(args.scaleDQ.value(), "scaleDQ");
        requireFp8ScaleScalarMatchesDescriptor(args.scaleDK.value(), "scaleDK");
        requireFp8ScaleScalarMatchesDescriptor(args.scaleDV.value(), "scaleDV");
        requireFp8ScaleScalarMatchesDescriptor(args.scaleDP.value(), "scaleDP");
        requireFp8ScaleScalarMatchesDescriptor(args.amaxDQ.value(), "amaxDQ");
        requireFp8ScaleScalarMatchesDescriptor(args.amaxDK.value(), "amaxDK");
        requireFp8ScaleScalarMatchesDescriptor(args.amaxDV.value(), "amaxDV");
        requireFp8ScaleScalarMatchesDescriptor(args.amaxDP.value(), "amaxDP");
        insertTensor(pack, UID_DESCALE_Q, args.descaleQ.value());
        insertTensor(pack, UID_DESCALE_K, args.descaleK.value());
        insertTensor(pack, UID_DESCALE_V, args.descaleV.value());
        insertTensor(pack, UID_DESCALE_O, args.descaleO.value());
        insertTensor(pack, UID_DESCALE_DO, args.descaleDO.value());
        insertTensor(pack, UID_DESCALE_S, args.descaleS.value());
        insertTensor(pack, UID_DESCALE_DP, args.descaleDP.value());
        insertTensor(pack, UID_SCALE_S, args.scaleS.value());
        insertTensor(pack, UID_SCALE_DQ, args.scaleDQ.value());
        insertTensor(pack, UID_SCALE_DK, args.scaleDK.value());
        insertTensor(pack, UID_SCALE_DV, args.scaleDV.value());
        insertTensor(pack, UID_SCALE_DP, args.scaleDP.value());
        insertTensor(pack, UID_AMAX_DQ, args.amaxDQ.value());
        insertTensor(pack, UID_AMAX_DK, args.amaxDK.value());
        insertTensor(pack, UID_AMAX_DV, args.amaxDV.value());
        insertTensor(pack, UID_AMAX_DP, args.amaxDP.value());
    }

#ifdef THOR_DEBUG
    attentionTestExecutionCounters().backwardCalls += 1;
#endif
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
    setCudnnAllocationAuditStage(2, 3);  // workspace and executable submission
#endif
    executeGraph(plan.executable_, pack, workspace, stream, "SDPA backward");
#if defined(THOR_SDPA_CUDNN_ALLOC_OWNER_AUDIT)
    setCudnnAllocationAuditStage(2, 1);  // include pack teardown in binding
#endif
}

#ifdef THOR_DEBUG
void CudnnScaledDotProductAttention::resetTestExecutionCounters() {
    AttentionTestExecutionCounters& counters = attentionTestExecutionCounters();
    counters.forwardCalls = 0;
    counters.backwardCalls = 0;
}

CudnnScaledDotProductAttention::TestExecutionCounters CudnnScaledDotProductAttention::testExecutionCounters() {
    AttentionTestExecutionCounters& counters = attentionTestExecutionCounters();
    return TestExecutionCounters{
        counters.forwardCalls,
        counters.backwardCalls,
    };
}
#endif

uint64_t CudnnScaledDotProductAttention::forwardWorkspaceSizeInBytes(const CudnnAttentionDescriptor& descriptor, int gpuNum) {
    const CudnnFrontendPlanSelection selection = repository().selectForward(descriptor, gpuNum);
    return selection.expected_workspace_bytes;
}

uint64_t CudnnScaledDotProductAttention::backwardWorkspaceSizeInBytes(const CudnnAttentionDescriptor& descriptor, int gpuNum) {
    const CudnnFrontendPlanSelection selection = repository().selectBackward(descriptor, gpuNum);
    return selection.expected_workspace_bytes;
}

uint64_t CudnnScaledDotProductAttention::forwardWorkspaceSizeInBytes(const CudnnAttentionDescriptor& descriptor,
                                                                     const CudnnAttentionForwardArgs& args,
                                                                     int gpuNum) {
    const CudnnAttentionDescriptor runtimeDescriptor =
        descriptorWithRuntimeBiasSpec(descriptor, args.bias, attentionForwardBiasDataType(descriptor));
    return forwardWorkspaceSizeInBytes(runtimeDescriptor, gpuNum);
}

uint64_t CudnnScaledDotProductAttention::backwardWorkspaceSizeInBytes(const CudnnAttentionDescriptor& descriptor,
                                                                      const CudnnAttentionBackwardArgs& args,
                                                                      int gpuNum) {
    CudnnAttentionDescriptor runtimeDescriptor =
        descriptorWithRuntimeBiasSpec(descriptor, args.bias, attentionForwardBiasDataType(descriptor));
    runtimeDescriptor = descriptorWithRuntimeDBiasSpec(runtimeDescriptor, args.dBias);
    return backwardWorkspaceSizeInBytes(runtimeDescriptor, gpuNum);
}

void CudnnScaledDotProductAttention::warmForward(const CudnnAttentionDescriptor& descriptor, int gpuNum) {
    (void)repository().selectForward(descriptor, gpuNum);
}

void CudnnScaledDotProductAttention::warmBackward(const CudnnAttentionDescriptor& descriptor, int gpuNum) {
    (void)repository().selectBackward(descriptor, gpuNum);
}

vector<CudnnFrontendPlanSelection> CudnnScaledDotProductAttention::contestCandidatesForBenchmark(
    const CudnnAttentionExecutablePlan& plan, Stream stream) {
    return repository().contestCandidates(plan.descriptor(), plan.isBackward(), std::move(stream));
}

CudnnAttentionExecutablePlan CudnnScaledDotProductAttention::replayForBenchmark(const CudnnAttentionExecutablePlan& plan,
                                                                                 const CudnnFrontendPlanSelection& selection,
                                                                                 Stream stream) {
    const int gpuNum = stream.getGpuNum();
    CudnnFrontendExecutablePlan executable = repository().replay(plan.descriptor(), plan.isBackward(), selection, std::move(stream));
    return CudnnAttentionExecutablePlan(plan.descriptor(), plan.pass_, gpuNum, std::move(executable));
}

void CudnnScaledDotProductAttention::clearSelectionCache() { repository().clear(); }

size_t CudnnScaledDotProductAttention::cachedSelectionCount() const { return repository().size(); }

uint64_t CudnnScaledDotProductAttention::selectionCacheHitCount() const { return repository().hitCount(); }

uint64_t CudnnScaledDotProductAttention::selectionCacheMissCount() const { return repository().missCount(); }

bool CudnnScaledDotProductAttention::frontendAvailable() { return true; }
