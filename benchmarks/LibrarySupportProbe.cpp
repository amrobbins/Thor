// thor_library_support_probe: where the CUDA libraries Thor builds on stop, and whether a newer library has moved the line.
//
// Thor guards or works around a number of combinations because cuBLASLt or cuDNN rejects them, or ran them and got them
// wrong. Each such combination is a case here. A case is run against the library directly (Thor's own guards are
// bypassed, or the library is called without Thor's wrapper), its result is checked against a CPU reference where one
// exists, and the outcome is written as one row:
//
//   status  ok            the library accepted the case and its result matches the reference
//           wrong         the library accepted the case and its result does not match (err is the normalized error)
//           ran           the library accepted the case and ran it; no reference (dropout's mask is the library's own)
//           rejected      the library refused it (reason is the library's own message, condensed)
//           thor_guard    a Thor check the probe cannot bypass stopped it before the library saw it
//           error         anything else (a CUDA error); see reason
//   thor    allowed       Thor uses this today: anything but ok / ran / heuristic_ok is a regression in the library
//           guarded       Thor refuses this today: ok means the guard can be lifted
//           workaround    Thor does this another way (a transpose, a materialization): ok means the workaround can go
//
// After a library update, compare against the previous run's CSV:
//   thor_library_support_probe --csv=new.csv --baseline=../benchmarks/library_support/sm120.csv
// prints only the cases whose status changed, and then the gaps that are open to close and any regressions.
// Keep one baseline per GPU architecture (the libraries differ by architecture): benchmarks/library_support/sm<NN>.csv.
//
// Sections (--sections=cublaslt,attention; default those two):
//   cublaslt   raw cuBLASLt (not Thor's wrapper): the data-type table Thor admits (CublasKernelRequirement.h) against
//              what cuBLASLt runs; FP8 in every layout; FP8 odd M / odd N / odd K / padded leading dimensions (Thor
//              refuses an odd K and an odd Thor N, which is cuBLASLt's M); epilogues (bias, ReLU, GELU, GELU aux, dReLU,
//              dGELU, bias gradient), run and checked, per data type (for FP8 in NN too, the layout Thor runs them in);
//              FP8 under the scale shapes that are not tensorwide (128-element 1-d blocks of K with FP32 scales, an
//              outer vector, 128 x 128 blocks, MXFP8's 32 with UE8M0 scales), and the 1-d blocks' scale layouts.
//   attention  cuDNN SDPA through Thor's CudnnScaledDotProductAttention with the support-surface guards bypassed: each
//              guard in CudnnAttentionDescriptor::validateForward / validateBackward, FP16 / BF16 and FP8, forward and
//              backward, checked against a CPU reference (masks, ALiBi, additive bias and dBias, padding, paged KV, GQA).
//   cublaslt_time  not in the default: GEMMs timed, 256 elements of each checked (TF32, BF16, FP8 tensorwide, FP8 under
//              32-element UE8M0 scales as Thor quantizes), every algorithm the heuristic returns, at 1024^3, 4096^3
//              and a layer's forward and weight-gradient shapes.
// Not covered yet: cuDNN convolution engines that give wrong answers, cuDNN norm limits, ragged attention
// (row partitions) with bias backward or paged KV. See LibrarySupportProbe.md.
//
// Usage: thor_library_support_probe [--sections=cublaslt,attention] [--case=SUBSTRING] [--csv=PATH] [--baseline=PATH]
//            [--gpu=N] [--verbose]
//   --verbose prints the library's full message for every rejected case.

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Rounding.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasKernelRequirement.h"
#include "test/Utilities/TensorOperations/GpuAttention/AttentionSpecTestTensor.h"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include "Utilities/Common/CudnnFrontendInclude.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace ThorImplementation;

namespace {

// ------------------------------------------------------------------------------------------------------------------
// Results
// ------------------------------------------------------------------------------------------------------------------

struct ProbeRow {
    std::string section;
    std::string name;
    std::string thor;  // allowed / guarded / workaround
    std::string status = "error";
    double error = -1.0;  // normalized max error, when checked
    std::string reason;
    std::string fullReason;
};

struct Options {
    std::vector<std::string> sections = {"cublaslt", "attention"};
    std::string caseFilter;
    std::string csvPath;
    std::string baselinePath;
    int gpuNum = 0;
    bool verbose = false;
};

bool isAcceptedStatus(const std::string& status) { return status == "ok" || status == "ran"; }

// cuDNN and cuDNN Frontend report a rejection as a chain of "Warning: STATUS; Reason: text" lines, most of them the call
// path (`finalize_internal()`, `check_for_support()`). Keep the reasons that say something, once each.
std::string condenseReason(const std::string& message) {
    std::vector<std::string> kept;
    std::istringstream lines(message);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t at = line.find("Reason: ");
        if (at == std::string::npos)
            continue;
        std::string reason = line.substr(at + 8);
        const size_t where = reason.find(" at: ");
        if (where != std::string::npos)
            reason = reason.substr(0, where);
        while (!reason.empty() && (reason.back() == ' ' || reason.back() == '\r'))
            reason.pop_back();
        // A call on the path, `name(args)`, says where, not why.
        const size_t open = reason.find('(');
        const bool callPath = open != std::string::npos && open > 0 && reason.back() == ')' &&
                              reason.substr(0, open).find(' ') == std::string::npos;
        if (reason.empty() || reason.front() == '(' || callPath)
            continue;
        if (std::find(kept.begin(), kept.end(), reason) == kept.end())
            kept.push_back(reason);
    }
    std::string out;
    if (kept.empty()) {
        out = message.substr(0, message.find('\n'));
    } else {
        for (const std::string& reason : kept) {
            if (!out.empty())
                out += " | ";
            out += reason;
        }
    }
    const std::string prefix = "Invalid cuDNN attention descriptor: ";
    if (out.rfind(prefix, 0) == 0)
        out = "Thor: " + out.substr(prefix.size());
    if (out.size() > 300)
        out = out.substr(0, 297) + "...";
    return out;
}

std::string csvField(const std::string& value) {
    if (value.find_first_of(",\"\n") == std::string::npos)
        return value;
    std::string quoted = "\"";
    for (char c : value) {
        if (c == '"')
            quoted += '"';
        quoted += (c == '\n' ? ' ' : c);
    }
    return quoted + "\"";
}

std::vector<std::string> parseCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
                field += '"';
                ++i;
            } else if (c == '"') {
                quoted = false;
            } else {
                field += c;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == ',') {
            fields.push_back(field);
            field.clear();
        } else {
            field += c;
        }
    }
    fields.push_back(field);
    return fields;
}

class Report {
   public:
    explicit Report(const Options& options) : options(options) {}

    bool selected(const std::string& name) const {
        return options.caseFilter.empty() || name.find(options.caseFilter) != std::string::npos;
    }

    void add(ProbeRow row) {
        std::printf("%-12s %-9s %-10s %-58s", row.status.c_str(), row.section.c_str(), row.thor.c_str(), row.name.c_str());
        if (row.error >= 0.0)
            std::printf(" err=%.3g", row.error);
        if (!row.reason.empty())
            std::printf("  %s", row.reason.c_str());
        std::printf("\n");
        if (options.verbose && !row.fullReason.empty() && row.fullReason != row.reason)
            std::printf("    %s\n", row.fullReason.c_str());
        std::fflush(stdout);
        rows.push_back(std::move(row));
    }

    void writeCsv(const std::string& path, const std::string& versions) const {
        std::ofstream out(path);
        if (!out)
            throw std::runtime_error("cannot write " + path);
        out << "# " << versions << "\n";
        out << "section,case,thor,status,error,reason\n";
        for (const ProbeRow& row : rows) {
            std::ostringstream error;
            if (row.error >= 0.0)
                error << row.error;
            out << csvField(row.section) << ',' << csvField(row.name) << ',' << csvField(row.thor) << ',' << csvField(row.status)
                << ',' << error.str() << ',' << csvField(row.reason) << "\n";
        }
    }

    void compareWithBaseline(const std::string& path) const {
        std::ifstream in(path);
        if (!in) {
            std::printf("\nNo baseline at %s (write one with --csv).\n", path.c_str());
            return;
        }
        std::map<std::string, std::vector<std::string>> baseline;
        std::string line;
        std::string baselineVersions;
        while (std::getline(in, line)) {
            if (line.rfind("# ", 0) == 0) {
                baselineVersions = line.substr(2);
                continue;
            }
            if (line.rfind("section,", 0) == 0 || line.empty())
                continue;
            const std::vector<std::string> fields = parseCsvLine(line);
            if (fields.size() >= 4)
                baseline[fields[0] + "/" + fields[1]] = fields;
        }
        std::printf("\nChanges against %s\n  baseline: %s\n", path.c_str(), baselineVersions.c_str());
        size_t changes = 0;
        for (const ProbeRow& row : rows) {
            const auto it = baseline.find(row.section + "/" + row.name);
            if (it == baseline.end()) {
                std::printf("  new case     %-9s %-58s %s\n", row.section.c_str(), row.name.c_str(), row.status.c_str());
                ++changes;
                continue;
            }
            const std::string& before = it->second[3];
            if (before != row.status) {
                std::printf("  %-12s %-9s %-58s %s -> %s  %s\n",
                            row.thor.c_str(),
                            row.section.c_str(),
                            row.name.c_str(),
                            before.c_str(),
                            row.status.c_str(),
                            row.reason.c_str());
                ++changes;
            }
        }
        if (changes == 0)
            std::printf("  none\n");
    }

    void summarize() const {
        std::map<std::string, size_t> counts;
        for (const ProbeRow& row : rows)
            ++counts[row.status];
        std::printf("\n%zu cases:", rows.size());
        for (const auto& [status, count] : counts)
            std::printf(" %s %zu", status.c_str(), count);
        std::printf("\n");

        std::printf("\nGaps the library now covers (Thor guards or works around them):\n");
        size_t open = 0;
        for (const ProbeRow& row : rows) {
            if (row.thor != "allowed" && isAcceptedStatus(row.status)) {
                std::printf("  %-10s %-9s %s (%s)\n", row.thor.c_str(), row.section.c_str(), row.name.c_str(), row.status.c_str());
                ++open;
            }
        }
        if (open == 0)
            std::printf("  none\n");

        std::printf("\nRegressions (Thor uses these, the library failed them):\n");
        size_t regressions = 0;
        for (const ProbeRow& row : rows) {
            if (row.thor == "allowed" && !isAcceptedStatus(row.status)) {
                std::printf("  %-9s %s: %s %s\n", row.section.c_str(), row.name.c_str(), row.status.c_str(), row.reason.c_str());
                ++regressions;
            }
        }
        if (regressions == 0)
            std::printf("  none\n");
    }

   private:
    const Options& options;
    std::vector<ProbeRow> rows;
};

// ------------------------------------------------------------------------------------------------------------------
// Device data: values are generated and checked on the host as FP32 and converted on the GPU by Thor's own conversions,
// so the reference sees exactly the values the library read.
// ------------------------------------------------------------------------------------------------------------------

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

class DeviceData {
   public:
    DeviceData(int gpuNum, Stream stream) : gpu(TensorPlacement::MemDevices::GPU, gpuNum), stream(stream) {}

    Tensor upload(const std::vector<float>& host, DataType dataType, std::vector<uint64_t> dims) const {
        Tensor f32(gpu, TensorDescriptor(DataType::FP32, dims));
        if (f32.getDescriptor().getTotalNumElements() != host.size())
            throw std::logic_error("upload: host size does not match the dimensions");
        checkCuda(cudaMemcpyAsync(f32.getMemPtr(), host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream.getStream()),
                  "upload");
        if (dataType == DataType::FP32)
            return f32;
        Tensor converted(gpu, TensorDescriptor(dataType, dims));
        converted.copyFromAsync(f32, stream);
        return converted;
    }

    Tensor upload(const std::vector<float>& host, DataType dataType) const { return upload(host, dataType, {host.size()}); }

    Tensor zeros(DataType dataType, std::vector<uint64_t> dims) const {
        return Tensor::zeros(gpu, TensorDescriptor(dataType, dims), stream);
    }

    Tensor scalar(DataType dataType, double value) const {
        return Tensor::values(gpu, TensorDescriptor(dataType, {1, 1, 1, 1}), stream, value);
    }

    std::vector<float> download(const Tensor& tensor) const {
        Tensor f32 = tensor;
        if (tensor.getDataType() != DataType::FP32) {
            f32 = Tensor(gpu, TensorDescriptor(DataType::FP32, tensor.getDescriptor().getDimensions()));
            f32.copyFromAsync(tensor, stream);
        }
        std::vector<float> host(f32.getDescriptor().getTotalNumElements());
        checkCuda(cudaMemcpyAsync(host.data(), f32.getMemPtr(), host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.getStream()),
                  "download");
        stream.synchronize();
        return host;
    }

    // The values a dtype actually holds: host values through the device conversion and back.
    std::vector<float> quantize(const std::vector<float>& host, DataType dataType) const {
        if (dataType == DataType::FP32)
            return host;
        return download(upload(host, dataType));
    }

    TensorPlacement placement() const { return gpu; }
    Stream getStream() const { return stream; }

   private:
    TensorPlacement gpu;
    Stream stream;
};

std::vector<float> randomValues(size_t count, float low, float high, uint32_t seed, bool integers = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(low, high);
    std::vector<float> values(count);
    for (float& value : values)
        value = integers ? std::round(uniform(rng)) : uniform(rng);
    return values;
}

// max |got - want| / max(1, max |want|); a non-finite value counts as wrong.
double normalizedError(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size())
        return 1e30;
    double scale = 1.0;
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i)
        scale = std::max(scale, static_cast<double>(std::fabs(want[i])));
    for (size_t i = 0; i < want.size(); ++i) {
        const double difference = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        if (!std::isfinite(static_cast<double>(got[i])))
            return 1e30;
        worst = std::max(worst, difference);
    }
    return worst / scale;
}

std::string dtypeName(DataType dataType) {
    switch (dataType) {
        case DataType::FP32:
            return "f32";
        case DataType::FP16:
            return "f16";
        case DataType::BF16:
            return "bf16";
        case DataType::FP8_E4M3:
            return "e4m3";
        case DataType::FP8_E5M2:
            return "e5m2";
        case DataType::INT8:
            return "i8";
        default:
            return "dtype" + std::to_string(static_cast<int>(dataType));
    }
}

bool isFp8(DataType dataType) { return dataType == DataType::FP8_E4M3 || dataType == DataType::FP8_E5M2; }

// ------------------------------------------------------------------------------------------------------------------
// cuBLASLt
// ------------------------------------------------------------------------------------------------------------------

const char* cublasStatusName(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:
            return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:
            return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:
            return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:
            return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:
            return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:
            return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED:
            return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:
            return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:
            return "CUBLAS_STATUS_NOT_SUPPORTED";
        default:
            return "CUBLAS_STATUS_OTHER";
    }
}

class LtFailure : public std::runtime_error {
   public:
    LtFailure(const std::string& what, cublasStatus_t status) : std::runtime_error(what + ": " + cublasStatusName(status)) {}
};

void checkLt(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw LtFailure(what, status);
}

cudaDataType_t toCuda(DataType dataType) {
    switch (dataType) {
        case DataType::FP32:
            return CUDA_R_32F;
        case DataType::FP16:
            return CUDA_R_16F;
        case DataType::BF16:
            return CUDA_R_16BF;
        case DataType::FP8_E4M3:
            return CUDA_R_8F_E4M3;
        case DataType::FP8_E5M2:
            return CUDA_R_8F_E5M2;
        case DataType::INT8:
            return CUDA_R_8I;
        default:
            throw std::logic_error("no cuBLASLt type for " + dtypeName(dataType));
    }
}

const char* computeName(cublasComputeType_t compute) {
    switch (compute) {
        case CUBLAS_COMPUTE_32F:
            return "32F";
        case CUBLAS_COMPUTE_32F_FAST_TF32:
            return "TF32";
        case CUBLAS_COMPUTE_32F_FAST_16F:
            return "FAST_16F";
        case CUBLAS_COMPUTE_32F_FAST_16BF:
            return "FAST_16BF";
        case CUBLAS_COMPUTE_32I:
            return "32I";
        default:
            return "compute?";
    }
}

struct GemmCase {
    DataType a = DataType::FP32;
    DataType b = DataType::FP32;
    DataType c = DataType::FP32;
    DataType d = DataType::FP32;
    cublasComputeType_t compute = CUBLAS_COMPUTE_32F;
    // Column-major, as cuBLASLt sees it. Thor hands cuBLASLt a row-major D = op(A) op(B) as D^T = op(B)^T op(A)^T:
    // cuBLASLt's M is Thor's N, its N is Thor's M, its A is Thor's B.
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    int m = 64;
    int n = 48;
    int k = 64;
    int padA = 0;  // extra rows in A's leading dimension
    int padB = 0;  // extra rows in B's leading dimension
    int padD = 0;  // extra rows in C's and D's leading dimension
    std::optional<cublasLtEpilogue_t> epilogue;
    // FP8 inputs under a scale shape other than the tensorwide one (cublasLtMatmulMatrixScale_t, for A and for B): a
    // scale an outer vector (a row of A, a column of B), a 128-element block of K, a 128 x 128 block, or MXFP8's 32
    // elements of K with UE8M0 scales. Thor's direction of 20 Dec 2026 is 128-element 1-d blocks with FP32 scales
    // (VEC128_32F): these cases say what the device's cuBLASLt takes of it, and how the scales are laid out.
    std::optional<cublasLtMatmulMatrixScale_t> scaleMode;   // A's, and B's where scaleModeB is not given
    std::optional<cublasLtMatmulMatrixScale_t> scaleModeB;
    enum class Scales {
        UNIT,         // every scale 1: accepted or not, whatever the layout
        POWERS_OF_2,  // a scale a block, each a power of 2
        ANY_FP32,     // a scale a block, not powers of 2
        FROM_DATA,    // UE8M0 only: values whose magnitude changes by the block, quantized by Thor's rule
                      // (thor::rounding::ue8m0ScaleOf of each block's amax), as a Thor kernel will store them
    };
    Scales scales = Scales::UNIT;
    // Where the scales are not all 1, their layout. Scale (outer i, block b of K) at i + outers * b, which is what
    // cuBLAS's documentation words as "M-major" ("elements along the M dimension are contiguous in memory"); at
    // i * blocks + b; or in the tiles cuBLAS documents for the 32-element UE8M0 scales, which the run of zip 2323
    // showed to be the layout (thor::rounding::ue8m0ScaleOffset). The reference takes the scales by (i, b), so of a
    // case's rows the one that reads ok is the layout.
    enum class ScaleLayout { OUTER_CONTIGUOUS, BLOCK_CONTIGUOUS, TILED };
    ScaleLayout scaleLayout = ScaleLayout::OUTER_CONTIGUOUS;
    // What lies outside the matrix in a tiled array of scales: 0xFF (UE8M0's NaN) in place of the documented zeros, in
    // the blocks of K past the matrix's (K_PADDING: outer indices of the matrix, blocks to the tiles' padded count),
    // in the outer indices past the matrix's (OUTER_PADDING: to the next multiple of 128, every block), or both. The
    // run of zip 2324 had both: wrong where K is not whole tiles of 128, ok where it is.
    enum class Garbage { NONE, K_PADDING, OUTER_PADDING, BOTH };
    Garbage scalesGarbage = Garbage::NONE;
    // Timed: every algorithm the heuristic returns is run, the best of ten runs each, and the row says the fastest and
    // the heuristic's first. For shapes whose CPU reference would take minutes: 256 elements of D are checked.
    bool timeOnly = false;
    // How Thor's GEMM wrapper asks for algorithms (the run of zip 2330: its heuristic query under VEC32_UE8M0 failed
    // with INVALID_VALUE): the scale pointers set only after the heuristic, as Thor's selection gave them; and Thor's
    // search preferences (host pointer mode set, MAX_WAVES_COUNT 0) beside the probe's.
    bool scalePointersAfterHeuristic = false;
    bool thorSearchPreferences = false;
    // An unscaled FP8 case run with no scale pointers at all (cuBLASLt's defaults), as Thor's unscaled FP8 GEMMs run
    // since patch 2377. The other unscaled FP8 cases pass A's and B's (and an FP8 D's) scale pointers, each at 1.
    bool noScalePointers = false;
    std::string label;
};

std::string gemmCaseName(const GemmCase& c) {
    std::ostringstream name;
    name << dtypeName(c.a) << 'x' << dtypeName(c.b) << "->" << dtypeName(c.c) << '/' << dtypeName(c.d) << ' ' << computeName(c.compute)
         << ' ' << (c.opA == CUBLAS_OP_T ? 'T' : 'N') << (c.opB == CUBLAS_OP_T ? 'T' : 'N');
    if (c.m != 64 || c.n != 48 || c.k != 64)
        name << " m" << c.m << " n" << c.n << " k" << c.k;
    if (c.padA != 0)
        name << " lda+" << c.padA;
    if (c.padB != 0)
        name << " ldb+" << c.padB;
    if (c.padD != 0)
        name << " ldd+" << c.padD;
    if (!c.label.empty())
        name << ' ' << c.label;
    return name.str();
}

// Whether Thor admits the case today, from Thor's own table and FP8 rules. FP8 without scales runs in any layout and with
// padded leading dimensions; Thor refuses an odd K and an odd cuBLASLt M (Thor's N), for which cuBLASLt has no
// algorithm. Thor runs FP8 epilogues into a BF16 or FP16 D with C the same type, not into an FP8 or FP32 D. FP8 into an
// FP32 D without scales runs at cuBLASLt's default scales (the no-scale-pointers cases). The cases under a scale mode
// read "guarded": this verdict does not model the block-scaled path's own shape rule (cublasLtFp8GemmShapeProblem),
// through which Thor runs the 32-element UE8M0 ones.
std::string thorGemmVerdict(const GemmCase& c) {
    const bool tableAdmits =
        isSupportedCublasLtOperationType(c.compute, CUDA_R_32F, toCuda(c.a), toCuda(c.b), toCuda(c.c), toCuda(c.d));
    if (!tableAdmits)
        return "guarded";
    if (c.scaleMode.has_value())
        return "guarded";
    const bool fp8 = isFp8(c.a) || isFp8(c.b) || isFp8(c.d);
    if (c.epilogue.has_value() && fp8 && !((c.d == DataType::BF16 || c.d == DataType::FP16) && c.c == c.d))
        return "guarded";
    if (fp8 && (c.m % 2 != 0 || c.k % 2 != 0))
        return "guarded";
    return "allowed";
}

bool isReluBackward(cublasLtEpilogue_t e) { return e == CUBLASLT_EPILOGUE_DRELU || e == CUBLASLT_EPILOGUE_DRELU_BGRAD; }
bool hasBgrad(cublasLtEpilogue_t e) { return e == CUBLASLT_EPILOGUE_DRELU_BGRAD || e == CUBLASLT_EPILOGUE_DGELU_BGRAD; }
bool hasForwardBias(cublasLtEpilogue_t e) {
    return e == CUBLASLT_EPILOGUE_BIAS || e == CUBLASLT_EPILOGUE_RELU_BIAS || e == CUBLASLT_EPILOGUE_GELU_BIAS ||
           e == CUBLASLT_EPILOGUE_GELU_AUX_BIAS;
}
// cuBLASLt refuses an epilogue given an operand it does not use (a bias pointer to DRELU / DGELU without BGRAD, an aux
// pointer to RELU_BIAS / GELU_BIAS), so each epilogue gets only its own.
bool usesBiasVector(cublasLtEpilogue_t e) { return hasForwardBias(e) || hasBgrad(e); }
bool usesAux(cublasLtEpilogue_t e) {
    return e == CUBLASLT_EPILOGUE_GELU_AUX_BIAS || e == CUBLASLT_EPILOGUE_DRELU || e == CUBLASLT_EPILOGUE_DRELU_BGRAD ||
           e == CUBLASLT_EPILOGUE_DGELU || e == CUBLASLT_EPILOGUE_DGELU_BGRAD;
}

// cuBLASLt's GELU is the tanh approximation.
double geluTanh(double x) {
    const double k = std::sqrt(2.0 / 3.14159265358979323846);
    return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}
double geluTanhGradient(double x) {
    const double k = std::sqrt(2.0 / 3.14159265358979323846);
    const double t = std::tanh(k * (x + 0.044715 * x * x * x));
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x * x);
}

class CublasLtProbe {
   public:
    CublasLtProbe(const DeviceData& data, Report& report, std::string section = "cublaslt")
        : data(data), report(report), section(std::move(section)) {
        checkLt(cublasLtCreate(&handle), "cublasLtCreate");
        workspace = data.zeros(DataType::UINT8, {kWorkspaceBytes});
        one = data.upload({1.0f}, DataType::FP32);
    }
    ~CublasLtProbe() { cublasLtDestroy(handle); }

    void run(const GemmCase& c) {
        ProbeRow row;
        row.section = section;
        row.name = gemmCaseName(c);
        row.thor = thorGemmVerdict(c);
        if (!report.selected(row.name))
            return;
        try {
            runCase(c, row);
        } catch (const std::exception& e) {
            row.status = dynamic_cast<const LtFailure*>(&e) != nullptr ? "rejected" : "error";
            row.reason = condenseReason(e.what());
            row.fullReason = e.what();
            (void)cudaGetLastError();
        }
        report.add(std::move(row));
    }

   private:
    static constexpr uint64_t kWorkspaceBytes = 64ull << 20;

    struct Descriptors {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
        cublasLtMatmulPreference_t preference = nullptr;
        ~Descriptors() {
            if (preference)
                cublasLtMatmulPreferenceDestroy(preference);
            if (d)
                cublasLtMatrixLayoutDestroy(d);
            if (c)
                cublasLtMatrixLayoutDestroy(c);
            if (b)
                cublasLtMatrixLayoutDestroy(b);
            if (a)
                cublasLtMatrixLayoutDestroy(a);
            if (desc)
                cublasLtMatmulDescDestroy(desc);
        }
    };

    template <typename T>
    void setAttribute(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attribute, const T& value, const char* what) {
        checkLt(cublasLtMatmulDescSetAttribute(desc, attribute, &value, sizeof(value)), what);
    }

    void runCase(const GemmCase& c, ProbeRow& row) {
        const int rowsA = c.opA == CUBLAS_OP_N ? c.m : c.k;
        const int colsA = c.opA == CUBLAS_OP_N ? c.k : c.m;
        const int rowsB = c.opB == CUBLAS_OP_N ? c.k : c.n;
        const int colsB = c.opB == CUBLAS_OP_N ? c.n : c.k;
        const int ldA = rowsA + c.padA;
        const int ldB = rowsB + c.padB;
        const int ldD = c.m + c.padD;

        // Small values: INT8 inputs in {-1, 0, 1} keep an INT8 result inside its range; FP8 results stay inside E4M3's.
        const bool integerInputs = c.a == DataType::INT8;
        std::vector<float> rawA = randomValues(static_cast<size_t>(ldA) * colsA, -1.0f, 1.0f, 17, integerInputs);
        std::vector<float> rawB = randomValues(static_cast<size_t>(ldB) * colsB, -1.0f, 1.0f, 29, integerInputs);
        // Scales::FROM_DATA: each block of 32 along K takes a magnitude of its own (2^-4 to 2^4) and is then quantized
        // as a Thor kernel will: its amax, the scale thor::rounding::ue8m0ScaleOf gives it, and its values times the
        // scale's reciprocal, which is what the FP8 matrix stores. unscaled* keep the values before that.
        const bool fromData = c.scales == GemmCase::Scales::FROM_DATA;
        const int dataBlocks = (c.k + thor::rounding::kUe8m0BlockElements - 1) / thor::rounding::kUe8m0BlockElements;
        std::vector<unsigned char> dataScalesA, dataScalesB;  // the scale of (outer, block) at outer * dataBlocks + block
        std::vector<float> unscaledA, unscaledB;
        if (fromData) {
            if (c.scaleMode != CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 || c.scaleModeB.has_value() || c.padA != 0 || c.padB != 0)
                throw std::logic_error("scales from the data are the 32-element UE8M0 ones, of matrices that are not padded");
            const auto quantizeByBlock = [&](std::vector<float>& values, DataType type, int outers, bool kIsRows, int ld, int salt,
                                             std::vector<unsigned char>& scales) {
                const float largest = type == DataType::FP8_E5M2 ? thor::rounding::kE5m2Largest : thor::rounding::kE4m3Largest;
                const auto at = [&](int outer, int l) { return kIsRows ? l + static_cast<size_t>(outer) * ld : outer + static_cast<size_t>(l) * ld; };
                std::vector<float> unscaled = values;
                scales.assign(static_cast<size_t>(outers) * dataBlocks, 0);
                for (int outer = 0; outer < outers; ++outer) {
                    for (int block = 0; block < dataBlocks; ++block) {
                        const int first = block * thor::rounding::kUe8m0BlockElements;
                        const int end = std::min(c.k, first + thor::rounding::kUe8m0BlockElements);
                        const float magnitude = std::ldexp(1.0f, (outer * 5 + block * 7 + salt) % 9 - 4);
                        float amax = 0.0f;
                        for (int l = first; l < end; ++l) {
                            unscaled[at(outer, l)] *= magnitude;
                            amax = thor::rounding::amaxWith(amax, unscaled[at(outer, l)]);
                        }
                        const unsigned char scale = thor::rounding::ue8m0ScaleOf(amax, largest);
                        scales[static_cast<size_t>(outer) * dataBlocks + block] = scale;
                        for (int l = first; l < end; ++l)
                            values[at(outer, l)] = unscaled[at(outer, l)] * thor::rounding::ue8m0Reciprocal(scale);
                    }
                }
                return unscaled;
            };
            // A's element (i, l) and B's (l, j), column-major as stored.
            unscaledA = quantizeByBlock(rawA, c.a, c.m, /*kIsRows=*/c.opA != CUBLAS_OP_N, ldA, 0, dataScalesA);
            unscaledB = quantizeByBlock(rawB, c.b, c.n, /*kIsRows=*/c.opB == CUBLAS_OP_N, ldB, 3, dataScalesB);
        }
        const std::vector<float> hostA = data.quantize(rawA, c.a);
        const std::vector<float> hostB = data.quantize(rawB, c.b);
        Tensor A = data.upload(hostA, c.a);
        Tensor B = data.upload(hostB, c.b);
        Tensor C = data.zeros(c.c, {static_cast<uint64_t>(ldD) * c.n});
        Tensor D = data.zeros(c.d, {static_cast<uint64_t>(ldD) * c.n});

        // Epilogue operands. The bias and the GELU aux use the 16-bit C type when D is FP8, else D's type. The ReLU
        // aux is a bit mask whose leading dimension (in bits) must be a multiple of 128; every column's mask then
        // starts on a byte, and the probe passes the gradient through whole columns (even j) and blocks the rest.
        const DataType vectorType = isFp8(c.d) ? c.c : c.d;
        const cublasLtEpilogue_t epilogue = c.epilogue.value_or(CUBLASLT_EPILOGUE_DEFAULT);
        Tensor bias;
        Tensor aux;
        std::vector<float> hostBias;
        std::vector<float> hostAux;
        int64_t auxLd = ldD;
        if (c.epilogue.has_value()) {
            if (hasForwardBias(epilogue))
                hostBias = data.quantize(randomValues(c.m, -0.5f, 0.5f, 31), vectorType);
            else
                hostBias.assign(c.m, 0.0f);
            bias = data.upload(hostBias, vectorType);
            if (isReluBackward(epilogue)) {
                auxLd = ((c.m + 127) / 128) * 128;
                const uint64_t columnBytes = static_cast<uint64_t>(auxLd) / 8;
                std::vector<float> mask(columnBytes * c.n, 0.0f);
                for (int j = 0; j < c.n; j += 2)
                    std::fill(mask.begin() + columnBytes * j, mask.begin() + columnBytes * (j + 1), 255.0f);
                aux = data.upload(mask, DataType::UINT8);
            } else if (epilogue == CUBLASLT_EPILOGUE_DGELU || epilogue == CUBLASLT_EPILOGUE_DGELU_BGRAD) {
                hostAux = data.quantize(randomValues(static_cast<size_t>(ldD) * c.n, -2.0f, 2.0f, 37), vectorType);
                aux = data.upload(hostAux, vectorType);
            } else {
                aux = data.zeros(vectorType, {static_cast<uint64_t>(ldD) * c.n});
            }
        }

        Descriptors lt;
        checkLt(cublasLtMatmulDescCreate(&lt.desc, c.compute, CUDA_R_32F), "cublasLtMatmulDescCreate");
        setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_TRANSA, c.opA, "TRANSA");
        setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_TRANSB, c.opB, "TRANSB");
        const void* scale = one.getMemPtr();
        // A's scale of (outer i, element l of K) and B's of (l, outer j), as the reference takes them: 1 tensorwide.
        std::function<float(int, int)> scaleOfA = [](int, int) { return 1.0f; };
        std::function<float(int, int)> scaleOfB = [](int, int) { return 1.0f; };
        Tensor scalesA, scalesB;
        if (c.scaleMode.has_value()) {
            const cublasLtMatmulMatrixScale_t modeA = c.scaleMode.value();
            const cublasLtMatmulMatrixScale_t modeB = c.scaleModeB.value_or(modeA);
            // A scale an (outer, block of K): blocks of 128 elements (FP32 scales) or of 32 (UE8M0 scales, 2^(byte -
            // 127)), or one block of the whole K for an outer vector. A 128 x 128 block runs with unit scales only,
            // more of them than any layout of it reads.
            const auto blockElements = [&](cublasLtMatmulMatrixScale_t mode) {
                if (mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F)
                    return 128;
                return mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 ? 32 : c.k;
            };
            const auto perOuter = [](cublasLtMatmulMatrixScale_t mode) {
                return mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F || mode == CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F ||
                       mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            };
            const GemmCase::Scales kind = c.scales;
            // The scale of (outer, block): by a pattern, or the one the block's data took.
            const auto valueOf = [&, kind](int outer, int block, int salt) {
                const int pick = (outer * 7 + block * 3 + salt) % 4;
                if (kind == GemmCase::Scales::POWERS_OF_2)
                    return std::ldexp(1.0f, pick - 1);  // 0.5, 1, 2, 4
                if (kind == GemmCase::Scales::ANY_FP32)
                    return 0.6f + 0.37f * static_cast<float>(pick);
                if (kind == GemmCase::Scales::FROM_DATA)
                    return thor::rounding::ue8m0Value((salt == 0 ? dataScalesA : dataScalesB)[static_cast<size_t>(outer) * dataBlocks + block]);
                return 1.0f;
            };
            const auto scalesFor = [&](cublasLtMatmulMatrixScale_t mode, int outers, int salt) {
                const bool ue8m0 = mode == CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                if (ue8m0 && c.scales == GemmCase::Scales::ANY_FP32)
                    throw std::logic_error("a UE8M0 scale is a power of 2");
                if (!perOuter(mode)) {
                    if (c.scales != GemmCase::Scales::UNIT)
                        throw std::logic_error("the probe gives this scale shape unit scales only");
                    const size_t count = static_cast<size_t>(std::max(c.m, c.n) + 128) * static_cast<size_t>(c.k + 128);
                    return data.upload(std::vector<float>(count, 1.0f), DataType::FP32);
                }
                const int blocks = (c.k + blockElements(mode) - 1) / blockElements(mode);
                // UE8M0 scales in their tiles take the tiles' bytes (thor::rounding::ue8m0ScaleBytes) and no more; in a
                // plain layout, and for unit scales, more room than any layout reads. What lies outside the matrix is
                // zero, as documented for the tiles, or 0xFF where the case says; but for unit scales, which are 1
                // throughout (as the run of zip 2322 had them).
                const size_t roomy = static_cast<size_t>(std::max(c.m, c.n) + 128) * static_cast<size_t>(c.k + 128);
                size_t count = static_cast<size_t>(outers) * blocks;
                if (ue8m0)
                    count = c.scaleLayout == GemmCase::ScaleLayout::TILED && c.scales != GemmCase::Scales::UNIT
                                ? static_cast<size_t>(thor::rounding::ue8m0ScaleBytes(outers, c.k))
                                : std::max(static_cast<size_t>(thor::rounding::ue8m0ScaleBytes(outers, c.k)), roomy);
                const float unit = ue8m0 ? 127.0f : 1.0f;
                std::vector<float> host(count, c.scales == GemmCase::Scales::UNIT ? unit : 0.0f);
                if (c.scaleLayout == GemmCase::ScaleLayout::TILED && c.scalesGarbage != GemmCase::Garbage::NONE) {
                    const unsigned long long padded = thor::rounding::ue8m0PaddedBlocks(c.k);
                    const int paddedOuters = (outers + 127) / 128 * 128;
                    const bool kGarbage = c.scalesGarbage == GemmCase::Garbage::K_PADDING || c.scalesGarbage == GemmCase::Garbage::BOTH;
                    const bool outerGarbage =
                        c.scalesGarbage == GemmCase::Garbage::OUTER_PADDING || c.scalesGarbage == GemmCase::Garbage::BOTH;
                    for (int outer = 0; outer < paddedOuters; ++outer)
                        for (unsigned long long block = 0; block < padded; ++block)
                            if ((outer < outers && block >= static_cast<unsigned long long>(blocks) && kGarbage) ||
                                (outer >= outers && outerGarbage))
                                host.at(thor::rounding::ue8m0ScaleOffset(outer, block, padded)) = 255.0f;
                }
                for (int outer = 0; outer < outers; ++outer) {
                    for (int block = 0; block < blocks; ++block) {
                        size_t at = outer + static_cast<size_t>(outers) * block;
                        if (c.scaleLayout == GemmCase::ScaleLayout::BLOCK_CONTIGUOUS)
                            at = static_cast<size_t>(outer) * blocks + block;
                        if (c.scaleLayout == GemmCase::ScaleLayout::TILED) {
                            if (!ue8m0)
                                throw std::logic_error("the tiles are the UE8M0 scales' layout");
                            at = thor::rounding::ue8m0ScaleOffset(outer, block, thor::rounding::ue8m0PaddedBlocks(c.k));
                        }
                        const float value = valueOf(outer, block, salt);
                        host.at(at) = ue8m0 ? 127.0f + static_cast<float>(std::ilogb(value)) : value;
                    }
                }
                return data.upload(host, ue8m0 ? DataType::UINT8 : DataType::FP32);
            };
            scalesA = scalesFor(modeA, c.m, 0);
            scalesB = scalesFor(modeB, c.n, 1);
            if (perOuter(modeA)) {
                const int elements = blockElements(modeA);
                scaleOfA = [=](int i, int l) { return valueOf(i, l / elements, 0); };
            }
            if (perOuter(modeB)) {
                const int elements = blockElements(modeB);
                scaleOfB = [=](int l, int j) { return valueOf(j, l / elements, 1); };
            }
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, modeA, "A_SCALE_MODE");
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, modeB, "B_SCALE_MODE");
            if (!c.scalePointersAfterHeuristic) {
                const void* pointerA = scalesA.getMemPtr();
                const void* pointerB = scalesB.getMemPtr();
                setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, pointerA, "A_SCALE");
                setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, pointerB, "B_SCALE");
            }
        } else if ((isFp8(c.a) || isFp8(c.b)) && !c.noScalePointers) {
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale, "A_SCALE");
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale, "B_SCALE");
        }
        if (isFp8(c.d) && !c.noScalePointers)
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, scale, "D_SCALE");
        if (c.epilogue.has_value()) {
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue, "EPILOGUE");
            const bool fp8 = isFp8(c.d) || isFp8(c.a);
            const cudaDataType_t vectorCudaType = toCuda(vectorType);
            if (usesBiasVector(epilogue)) {
                const void* biasPointer = bias.getMemPtr();
                setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, biasPointer, "BIAS_POINTER");
                if (fp8)
                    setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, vectorCudaType, "BIAS_DATA_TYPE");
            }
            if (usesAux(epilogue)) {
                const void* auxPointer = aux.getMemPtr();
                setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, auxPointer, "AUX_POINTER");
                setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, auxLd, "AUX_LD");
                if (fp8 && !isReluBackward(epilogue))
                    setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, vectorCudaType, "AUX_DATA_TYPE");
            }
        }

        checkLt(cublasLtMatrixLayoutCreate(&lt.a, toCuda(c.a), rowsA, colsA, ldA), "layout A");
        checkLt(cublasLtMatrixLayoutCreate(&lt.b, toCuda(c.b), rowsB, colsB, ldB), "layout B");
        checkLt(cublasLtMatrixLayoutCreate(&lt.c, toCuda(c.c), c.m, c.n, ldD), "layout C");
        checkLt(cublasLtMatrixLayoutCreate(&lt.d, toCuda(c.d), c.m, c.n, ldD), "layout D");
        checkLt(cublasLtMatmulPreferenceCreate(&lt.preference), "preference");
        const uint64_t workspaceBytes = kWorkspaceBytes;
        checkLt(cublasLtMatmulPreferenceSetAttribute(
                    lt.preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceBytes, sizeof(workspaceBytes)),
                "workspace preference");
        if (c.thorSearchPreferences) {
            const cublasLtPointerMode_t hostPointerMode = CUBLASLT_POINTER_MODE_HOST;
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, hostPointerMode, "POINTER_MODE");
            const float maxWaves = 0.0f;
            checkLt(cublasLtMatmulPreferenceSetAttribute(lt.preference, CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT, &maxWaves, sizeof(maxWaves)),
                    "max waves preference");
        }

        cublasLtMatmulHeuristicResult_t results[8] = {};
        int returned = 0;
        checkLt(cublasLtMatmulAlgoGetHeuristic(handle, lt.desc, lt.a, lt.b, lt.c, lt.d, lt.preference, 8, results, &returned),
                "cublasLtMatmulAlgoGetHeuristic");
        if (returned == 0)
            throw LtFailure("cublasLtMatmulAlgoGetHeuristic returned no algorithm", CUBLAS_STATUS_NOT_SUPPORTED);
        if (c.scalePointersAfterHeuristic) {
            const void* pointerA = scalesA.getMemPtr();
            const void* pointerB = scalesB.getMemPtr();
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, pointerA, "A_SCALE");
            setAttribute(lt.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, pointerB, "B_SCALE");
        }

        const float alpha = 1.0f;
        const float beta = 0.0f;
        checkLt(cublasLtMatmul(handle,
                               lt.desc,
                               &alpha,
                               A.getMemPtr(),
                               lt.a,
                               B.getMemPtr(),
                               lt.b,
                               &beta,
                               C.getMemPtr(),
                               lt.c,
                               D.getMemPtr(),
                               lt.d,
                               &results[0].algo,
                               workspace.getMemPtr(),
                               results[0].workspaceSize,
                               data.getStream().getStream()),
                "cublasLtMatmul");
        checkCuda(cudaStreamSynchronize(data.getStream().getStream()), "cublasLtMatmul execution");

        if (c.timeOnly) {
            // The first run above is the warm-up. Each algorithm: the best of ten runs, each to its completion.
            double best = 0.0, first = 0.0;
            int bestIndex = -1;
            for (int a = 0; a < returned; ++a) {
                double fastest = 0.0;
                bool ran = true;
                for (int repeat = 0; repeat < 11 && ran; ++repeat) {
                    const auto start = std::chrono::steady_clock::now();
                    ran = cublasLtMatmul(handle, lt.desc, &alpha, A.getMemPtr(), lt.a, B.getMemPtr(), lt.b, &beta, C.getMemPtr(), lt.c,
                                         D.getMemPtr(), lt.d, &results[a].algo, workspace.getMemPtr(), results[a].workspaceSize,
                                         data.getStream().getStream()) == CUBLAS_STATUS_SUCCESS;
                    checkCuda(cudaStreamSynchronize(data.getStream().getStream()), "cublasLtMatmul execution");
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                    if (repeat > 0 && (fastest == 0.0 || ms < fastest))
                        fastest = ms;
                }
                if (!ran)
                    continue;
                if (a == 0)
                    first = fastest;
                if (bestIndex < 0 || fastest < best) {
                    best = fastest;
                    bestIndex = a;
                }
            }
            if (bestIndex < 0)
                throw LtFailure("no returned algorithm ran a second time", CUBLAS_STATUS_NOT_SUPPORTED);
            // The last run's D (every algorithm writes the same product) at 256 of its elements, against the CPU's.
            const std::vector<float> got = data.download(D);
            std::vector<float> gotAt, wantAt;
            for (int sample = 0; sample < 256; ++sample) {
                const int i = static_cast<int>((static_cast<uint64_t>(sample) * 2654435761ull) % static_cast<uint64_t>(c.m));
                const int j = static_cast<int>((static_cast<uint64_t>(sample) * 40503ull + 7) % static_cast<uint64_t>(c.n));
                double sum = 0.0;
                for (int l = 0; l < c.k; ++l) {
                    const size_t atA = c.opA == CUBLAS_OP_N ? i + static_cast<size_t>(l) * ldA : l + static_cast<size_t>(i) * ldA;
                    const size_t atB = c.opB == CUBLAS_OP_N ? l + static_cast<size_t>(j) * ldB : j + static_cast<size_t>(l) * ldB;
                    sum += static_cast<double>(hostA[atA]) * static_cast<double>(scaleOfA(i, l)) * static_cast<double>(hostB[atB]) *
                           static_cast<double>(scaleOfB(l, j));
                }
                gotAt.push_back(got[i + static_cast<size_t>(j) * ldD]);
                wantAt.push_back(static_cast<float>(sum));
            }
            row.error = normalizedError(gotAt, data.quantize(wantAt, c.d));
            char text[200];
            std::snprintf(text, sizeof(text), "best %.3f ms (algorithm %d of %d); the heuristic's first %.3f ms; 256 of D %.3g", best,
                          bestIndex + 1, returned, first, row.error);
            row.status = row.error <= 2e-2 ? "ok" : "wrong";
            row.reason = text;
            return;
        }

        // Reference: the product, then the epilogue.
        std::vector<float> want(static_cast<size_t>(ldD) * c.n, 0.0f);
        // Scales::FROM_DATA: how far the product of the quantized values is from the product of the values.
        double quantizationWorst = 0.0, unquantizedLargest = 1.0;
        std::vector<double> bgrad(c.m, 0.0);
        std::vector<float> wantAux;
        if (epilogue == CUBLASLT_EPILOGUE_GELU_AUX_BIAS)
            wantAux.assign(want.size(), 0.0f);
        for (int j = 0; j < c.n; ++j) {
            for (int i = 0; i < c.m; ++i) {
                double sum = 0.0;
                double unquantized = 0.0;
                for (int l = 0; l < c.k; ++l) {
                    const size_t atA = c.opA == CUBLAS_OP_N ? i + static_cast<size_t>(l) * ldA : l + static_cast<size_t>(i) * ldA;
                    const size_t atB = c.opB == CUBLAS_OP_N ? l + static_cast<size_t>(j) * ldB : j + static_cast<size_t>(l) * ldB;
                    sum += static_cast<double>(hostA[atA]) * static_cast<double>(scaleOfA(i, l)) * static_cast<double>(hostB[atB]) *
                           static_cast<double>(scaleOfB(l, j));
                    if (fromData)
                        unquantized += static_cast<double>(unscaledA[atA]) * static_cast<double>(unscaledB[atB]);
                }
                if (fromData) {
                    quantizationWorst = std::max(quantizationWorst, std::fabs(sum - unquantized));
                    unquantizedLargest = std::max(unquantizedLargest, std::fabs(unquantized));
                }
                const size_t at = i + static_cast<size_t>(j) * ldD;
                double value = sum;
                if (hasForwardBias(epilogue))
                    value += hostBias[i];
                if (!wantAux.empty())
                    wantAux[at] = static_cast<float>(value);
                if (epilogue == CUBLASLT_EPILOGUE_RELU_BIAS)
                    value = std::max(0.0, value);
                if (epilogue == CUBLASLT_EPILOGUE_GELU_BIAS || epilogue == CUBLASLT_EPILOGUE_GELU_AUX_BIAS)
                    value = geluTanh(value);
                if (isReluBackward(epilogue) && j % 2 != 0)
                    value = 0.0;
                if (epilogue == CUBLASLT_EPILOGUE_DGELU || epilogue == CUBLASLT_EPILOGUE_DGELU_BGRAD)
                    value *= geluTanhGradient(hostAux[at]);
                bgrad[i] += value;
                want[at] = static_cast<float>(value);
            }
        }

        double tolerance = 1e-3;
        if (c.compute == CUBLAS_COMPUTE_32F_FAST_TF32 || c.compute == CUBLAS_COMPUTE_32F_FAST_16F ||
            c.compute == CUBLAS_COMPUTE_32F_FAST_16BF)
            tolerance = 2e-2;
        if (c.d == DataType::FP16 || c.d == DataType::BF16)
            tolerance = 2e-2;
        if (isFp8(c.d))
            tolerance = 0.15;

        std::ostringstream parts;
        // Compare only the m valid rows of each column (a padded leading dimension leaves rows nobody writes).
        auto validRows = [&](const std::vector<float>& values) {
            std::vector<float> out;
            out.reserve(static_cast<size_t>(c.m) * c.n);
            for (int j = 0; j < c.n; ++j)
                for (int i = 0; i < c.m; ++i)
                    out.push_back(values[i + static_cast<size_t>(j) * ldD]);
            return out;
        };
        double worst = normalizedError(validRows(data.download(D)), validRows(data.quantize(want, c.d)));
        parts << "D " << worst;
        if (fromData)
            parts << "; quantization " << quantizationWorst / unquantizedLargest;
        if (!wantAux.empty()) {
            const double auxError = normalizedError(validRows(data.download(aux)), validRows(data.quantize(wantAux, vectorType)));
            parts << "; aux " << auxError;
            worst = std::max(worst, auxError);
        }
        if (hasBgrad(epilogue)) {
            std::vector<float> wantBgrad(bgrad.begin(), bgrad.end());
            const double bgradError = normalizedError(data.download(bias), data.quantize(wantBgrad, vectorType));
            parts << "; bgrad " << bgradError;
            worst = std::max(worst, bgradError);
        }
        row.error = worst;
        row.status = worst <= tolerance ? "ok" : "wrong";
        if (row.status == "wrong" || c.epilogue.has_value() || c.scaleMode.has_value())
            row.reason = parts.str() + "; " + std::to_string(returned) + " algorithm(s)";
    }

    const DeviceData& data;
    Report& report;
    const std::string section;
    cublasLtHandle_t handle = nullptr;
    Tensor workspace;
    Tensor one;
};

void runCublasLtSection(const DeviceData& data, Report& report) {
    CublasLtProbe probe(data, report);
    const DataType f32 = DataType::FP32, f16 = DataType::FP16, bf16 = DataType::BF16, e4m3 = DataType::FP8_E4M3,
                   e5m2 = DataType::FP8_E5M2, i8 = DataType::INT8;

    auto gemm = [](DataType a, DataType b, DataType c, DataType d, cublasComputeType_t compute) {
        GemmCase g;
        g.a = a;
        g.b = b;
        g.c = c;
        g.d = d;
        g.compute = compute;
        return g;
    };

    // The data-type table, at Thor's own layout (TN).
    probe.run(gemm(f32, f32, f32, f32, CUBLAS_COMPUTE_32F));
    probe.run(gemm(f32, f32, f32, f32, CUBLAS_COMPUTE_32F_FAST_TF32));
    probe.run(gemm(f32, f32, f32, f32, CUBLAS_COMPUTE_32F_FAST_16F));
    probe.run(gemm(f32, f32, f32, f32, CUBLAS_COMPUTE_32F_FAST_16BF));
    for (DataType half : {f16, bf16}) {
        probe.run(gemm(half, half, half, half, CUBLAS_COMPUTE_32F));
        probe.run(gemm(half, half, f32, f32, CUBLAS_COMPUTE_32F));
    }
    probe.run(gemm(f16, bf16, f32, f32, CUBLAS_COMPUTE_32F));
    probe.run(gemm(bf16, f16, f32, f32, CUBLAS_COMPUTE_32F));
    probe.run(gemm(i8, i8, f32, f32, CUBLAS_COMPUTE_32F));
    probe.run(gemm(i8, i8, f32, f32, CUBLAS_COMPUTE_32I));
    probe.run(gemm(i8, i8, i8, i8, CUBLAS_COMPUTE_32I));

    const std::vector<std::pair<DataType, DataType>> fp8Inputs = {{e4m3, e4m3}, {e4m3, e5m2}, {e5m2, e4m3}, {e5m2, e5m2}};
    const std::vector<std::pair<DataType, DataType>> fp8Outputs = {
        {f32, f32}, {bf16, bf16}, {f16, f16}, {bf16, e4m3}, {f16, e4m3}, {bf16, e5m2}, {f16, e5m2}, {f32, bf16}};
    for (const auto& [a, b] : fp8Inputs)
        for (const auto& [c, d] : fp8Outputs)
            probe.run(gemm(a, b, c, d, CUBLAS_COMPUTE_32F));

    // Unscaled FP8 with no scale pointers, as Thor runs it: into FP32, BF16 and E4M3. (The cases above pass A's and B's
    // scale pointers at 1. Zip 2379: cuBLASLt runs FP8 into FP32 without them, against the rule Thor's wrapper had.)
    for (const auto& [a, b, c, d, opA] : std::vector<std::tuple<DataType, DataType, DataType, DataType, cublasOperation_t>>{
             {e4m3, e4m3, f32, f32, CUBLAS_OP_T},
             {e4m3, e5m2, f32, f32, CUBLAS_OP_T},
             {e5m2, e4m3, f32, f32, CUBLAS_OP_T},
             {e4m3, e4m3, f32, f32, CUBLAS_OP_N},
             {e4m3, e4m3, bf16, bf16, CUBLAS_OP_T},
             {e4m3, e4m3, bf16, e4m3, CUBLAS_OP_T}}) {
        GemmCase g = gemm(a, b, c, d, CUBLAS_COMPUTE_32F);
        g.opA = opA;
        g.noScalePointers = true;
        g.label = "no-scale-pointers";
        probe.run(g);
    }

    // FP8 layouts other than TN: Thor transposes A or B into a workspace temporary to reach TN. Every output Thor
    // admits, and mixed inputs.
    const std::vector<std::pair<cublasOperation_t, cublasOperation_t>> otherLayouts = {
        {CUBLAS_OP_N, CUBLAS_OP_N}, {CUBLAS_OP_N, CUBLAS_OP_T}, {CUBLAS_OP_T, CUBLAS_OP_T}};
    const std::vector<std::tuple<DataType, DataType, DataType, DataType>> layoutTypes = {{e4m3, e4m3, f32, f32},
                                                                                         {e4m3, e4m3, bf16, bf16},
                                                                                         {e4m3, e4m3, f16, f16},
                                                                                         {e4m3, e4m3, bf16, e4m3},
                                                                                         {e4m3, e4m3, f16, e4m3},
                                                                                         {e4m3, e5m2, bf16, bf16},
                                                                                         {e5m2, e4m3, bf16, e5m2}};
    for (const auto& [a, b, c, d] : layoutTypes) {
        for (const auto& [opA, opB] : otherLayouts) {
            GemmCase g = gemm(a, b, c, d, CUBLAS_COMPUTE_32F);
            g.opA = opA;
            g.opB = opB;
            probe.run(g);
        }
    }

    // FP8 shapes: odd N (Thor's M), odd K, padded leading dimensions, and odd M (Thor's N, which Thor refuses) both
    // packed and with its rows padded back to 16 bytes; in TN and in NN.
    for (const auto& [opA, opB] : std::vector<std::pair<cublasOperation_t, cublasOperation_t>>{{CUBLAS_OP_T, CUBLAS_OP_N},
                                                                                              {CUBLAS_OP_N, CUBLAS_OP_N}}) {
        GemmCase base = gemm(e4m3, e4m3, bf16, bf16, CUBLAS_COMPUTE_32F);
        base.opA = opA;
        base.opB = opB;
        GemmCase g = base;
        g.n = 47;
        probe.run(g);
        g = base;
        g.k = 63;
        probe.run(g);
        g = base;
        g.padA = 16;
        probe.run(g);
        g = base;
        g.padB = 16;
        probe.run(g);
        g = base;
        g.padD = 16;
        probe.run(g);
        g = base;
        g.m = 47;
        probe.run(g);
        g.padD = 1;
        g.padA = opA == CUBLAS_OP_N ? 1 : 0;  // A is stored M x K only when it is not transposed
        probe.run(g);
    }

    // Epilogues, run and checked. Thor uses BIAS, RELU, GELU (and GELU_AUX), DRELU, DGELU (with BGRAD) for FP32 /
    // FP16 / BF16, and for FP8 inputs into BF16 / FP16. Thor's epilogue GEMMs are row-major and not transposed, which
    // cuBLASLt sees as NN; FP8 runs in NN as well as TN, to cover that.
    const std::vector<std::pair<cublasLtEpilogue_t, std::string>> epilogues = {
        {CUBLASLT_EPILOGUE_BIAS, "bias"},
        {CUBLASLT_EPILOGUE_RELU_BIAS, "relu_bias"},
        {CUBLASLT_EPILOGUE_GELU_BIAS, "gelu_bias"},
        {CUBLASLT_EPILOGUE_GELU_AUX_BIAS, "gelu_aux_bias"},
        {CUBLASLT_EPILOGUE_DRELU, "drelu"},
        {CUBLASLT_EPILOGUE_DGELU, "dgelu"},
        {CUBLASLT_EPILOGUE_DRELU_BGRAD, "drelu_bgrad"},
        {CUBLASLT_EPILOGUE_DGELU_BGRAD, "dgelu_bgrad"},
    };
    const std::vector<GemmCase> epilogueTypes = {gemm(f32, f32, f32, f32, CUBLAS_COMPUTE_32F),
                                                 gemm(bf16, bf16, bf16, bf16, CUBLAS_COMPUTE_32F),
                                                 gemm(f16, f16, f16, f16, CUBLAS_COMPUTE_32F),
                                                 gemm(e4m3, e4m3, bf16, bf16, CUBLAS_COMPUTE_32F),
                                                 gemm(e4m3, e4m3, f16, f16, CUBLAS_COMPUTE_32F),
                                                 gemm(e4m3, e4m3, bf16, e4m3, CUBLAS_COMPUTE_32F)};
    for (const GemmCase& base : epilogueTypes) {
        std::vector<cublasOperation_t> firstOps = {CUBLAS_OP_T};
        if (isFp8(base.a))
            firstOps.push_back(CUBLAS_OP_N);
        for (const cublasOperation_t opA : firstOps) {
            for (const auto& [epilogue, label] : epilogues) {
                GemmCase g = base;
                g.opA = opA;
                g.epilogue = epilogue;
                g.label = "epilogue=" + label;
                probe.run(g);
            }
        }
    }

    // FP8 under the scale shapes that are not tensorwide (Thor's direction of 20 Dec 2026: 128-element 1-d blocks of
    // K with FP32 scales, which cuBLAS documents for compute capability 9.0 only, into FP16 / BF16 / FP32 and not into
    // FP8). For each of Thor's layout (TN) and NN: whether the device's cuBLASLt takes the shape at all (unit scales),
    // into which outputs, with a K that is not whole blocks; then scales that are powers of 2 and scales that are not,
    // each in the two layouts the scales' array may have. The other shapes with unit scales, for the record of what
    // this architecture has: an outer vector, 128 x 128 blocks for one operand (documented as unsupported for both),
    // and MXFP8's 32 elements with UE8M0 scales, which is where a power-of-2 scale a 128 block goes on Blackwell.
    for (const auto& [opA, opB] : std::vector<std::pair<cublasOperation_t, cublasOperation_t>>{{CUBLAS_OP_T, CUBLAS_OP_N},
                                                                                              {CUBLAS_OP_N, CUBLAS_OP_N}}) {
        const auto scaled = [&, opA = opA, opB = opB](DataType d, int k, cublasLtMatmulMatrixScale_t mode, const char* name) {
            GemmCase g = gemm(e4m3, e4m3, d == e4m3 ? bf16 : d, d, CUBLAS_COMPUTE_32F);
            g.opA = opA;
            g.opB = opB;
            g.k = k;
            g.scaleMode = mode;
            g.label = std::string("scales=") + name;
            return g;
        };
        const cublasLtMatmulMatrixScale_t vec128 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
        const cublasLtMatmulMatrixScale_t blk128 = CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
        for (DataType d : {bf16, f32, f16, e4m3})
            probe.run(scaled(d, 256, vec128, "vec128 unit"));
        for (const int k : {128, 320, 64})
            probe.run(scaled(bf16, k, vec128, "vec128 unit"));
        for (const bool blockContiguous : {false, true}) {
            for (const GemmCase::Scales scales : {GemmCase::Scales::POWERS_OF_2, GemmCase::Scales::ANY_FP32}) {
                for (const int k : {256, 320}) {
                    GemmCase g = scaled(bf16, k, vec128, "vec128");
                    g.scales = scales;
                    g.scaleLayout = blockContiguous ? GemmCase::ScaleLayout::BLOCK_CONTIGUOUS : GemmCase::ScaleLayout::OUTER_CONTIGUOUS;
                    g.label += scales == GemmCase::Scales::POWERS_OF_2 ? " pow2" : " fp32";
                    g.label += blockContiguous ? " at[outer][block]" : " at[block][outer]";
                    probe.run(g);
                }
            }
        }
        probe.run(scaled(bf16, 256, CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F, "outer_vec unit"));
        {
            GemmCase g = scaled(bf16, 256, CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F, "outer_vec fp32");
            g.scales = GemmCase::Scales::ANY_FP32;
            probe.run(g);
        }
        {
            GemmCase g = scaled(bf16, 256, vec128, "vec128(A),blk128x128(B) unit");
            g.scaleModeB = blk128;
            g.n = 128;
            probe.run(g);
            g = scaled(bf16, 256, blk128, "blk128x128(A),vec128(B) unit");
            g.scaleModeB = vec128;
            g.m = 128;
            probe.run(g);
        }
        // MXFP8's shape, the one the RTX 5090 (compute capability 12.0) took in the run of zip 2322, where it refused
        // the 128-element blocks: 32 elements of K with a UE8M0 scale. Unit scales over the shapes (K of whole tiles
        // of 128, of whole blocks, and of neither; M and N past one tile of 128; M and N that are multiples of 4
        // only), the outputs and the input formats; then scales that are not all 1, in the documented tiles and in the
        // two plain layouts.
        const cublasLtMatmulMatrixScale_t vec32 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        probe.run(scaled(bf16, 256, vec32, "vec32_ue8m0 unit"));
        for (const int k : {32, 96, 320, 80, 48})
            probe.run(scaled(bf16, k, vec32, "vec32_ue8m0 unit"));
        for (const auto& [m, n] : std::vector<std::pair<int, int>>{{160, 144}, {68, 52}}) {
            GemmCase g = scaled(bf16, 256, vec32, "vec32_ue8m0 unit");
            g.m = m;
            g.n = n;
            probe.run(g);
        }
        for (DataType d : {f32, f16, e4m3})
            probe.run(scaled(d, 256, vec32, "vec32_ue8m0 unit"));
        // What Thor's selection asks the heuristic (zip 2330: INVALID_VALUE): without the scale pointers, with Thor's
        // search preferences, and both; each into BF16 and FP32.
        for (DataType d : {bf16, f32}) {
            for (const auto& [after, thorPreferences, name] : std::vector<std::tuple<bool, bool, const char*>>{
                     {true, false, "vec32_ue8m0 heuristic without-scale-pointers"},
                     {false, true, "vec32_ue8m0 heuristic thor-preferences"},
                     {true, true, "vec32_ue8m0 heuristic without-scale-pointers thor-preferences"}}) {
                GemmCase g = scaled(d, 256, vec32, name);
                g.scalePointersAfterHeuristic = after;
                g.thorSearchPreferences = thorPreferences;
                probe.run(g);
            }
        }
        for (const auto& [a, b] : std::vector<std::pair<DataType, DataType>>{{e5m2, e5m2}, {e4m3, e5m2}}) {
            GemmCase g = scaled(bf16, 256, vec32, "vec32_ue8m0 unit");
            g.a = a;
            g.b = b;
            probe.run(g);
        }
        for (const auto& [layout, name] : std::vector<std::pair<GemmCase::ScaleLayout, const char*>>{
                 {GemmCase::ScaleLayout::TILED, " tiled"},
                 {GemmCase::ScaleLayout::BLOCK_CONTIGUOUS, " at[outer][block]"},
                 {GemmCase::ScaleLayout::OUTER_CONTIGUOUS, " at[block][outer]"}}) {
            for (const auto& [m, n, k] : std::vector<std::tuple<int, int, int>>{{64, 48, 64}, {160, 144, 256}, {160, 144, 320}}) {
                GemmCase g = scaled(bf16, k, vec32, "vec32_ue8m0 pow2");
                g.m = m;
                g.n = n;
                g.scales = GemmCase::Scales::POWERS_OF_2;
                g.scaleLayout = layout;
                g.label += name;
                probe.run(g);
            }
        }
        // What the run of zip 2323 left open. Which of M and N it was that 68 x 52 was refused for, and at which
        // multiple each is taken (64 x 48, 160 x 144 ran): M of 68, 72, 80, 96 with N of 48; N of 52, 56, 40, 80 with M
        // of 64. E5M2 x E4M3 (E4M3 x E5M2 ran, E5M2 x E5M2 did not). Scales in the tiles with 0xFF, not zero, outside
        // the matrix, which is how a kernel that writes only its own blocks' scales leaves them.
        for (const auto& [m, n] : std::vector<std::pair<int, int>>{{68, 48}, {72, 48}, {80, 48}, {96, 48}, {64, 52}, {64, 56}, {64, 40}, {64, 80}}) {
            GemmCase g = scaled(bf16, 256, vec32, "vec32_ue8m0 unit");
            g.m = m;
            g.n = n;
            probe.run(g);
        }
        {
            GemmCase g = scaled(bf16, 256, vec32, "vec32_ue8m0 unit");
            g.a = e5m2;
            probe.run(g);
        }
        for (const auto& [m, n, k] : std::vector<std::tuple<int, int, int>>{{64, 48, 64}, {160, 144, 320}, {160, 144, 80}}) {
            GemmCase g = scaled(bf16, k, vec32, "vec32_ue8m0 pow2 tiled garbage-outside");
            g.m = m;
            g.n = n;
            g.scales = GemmCase::Scales::POWERS_OF_2;
            g.scaleLayout = GemmCase::ScaleLayout::TILED;
            g.scalesGarbage = GemmCase::Garbage::BOTH;
            probe.run(g);
        }
        // Thor's own rule: data whose magnitude changes by the block, quantized as a Thor kernel will store it
        // (thor::rounding::ue8m0ScaleOf, ue8m0Reciprocal, ue8m0ScaleOffset), read by the GEMM. `D` is against the
        // product of what was stored; `quantization` is how far that is from the product of the values.
        for (const auto& [m, n, k] : std::vector<std::tuple<int, int, int>>{{64, 48, 64}, {160, 144, 256}, {160, 144, 320}, {160, 144, 80}}) {
            for (DataType d : {bf16, f32}) {
                GemmCase g = scaled(d, k, vec32, "vec32_ue8m0 thor-quantized");
                g.m = m;
                g.n = n;
                g.scales = GemmCase::Scales::FROM_DATA;
                g.scaleLayout = GemmCase::ScaleLayout::TILED;
                g.scalesGarbage = GemmCase::Garbage::BOTH;
                probe.run(g);
            }
        }
        // Which of the scales outside the matrix the GEMM reads (zip 2324: 0xFF in both kinds went wrong where K is
        // not whole tiles): 0xFF in one kind only, the other kind zero, where K is not whole tiles (320, 80) and where
        // it is (256).
        for (const auto& [garbage, name] : std::vector<std::pair<GemmCase::Garbage, const char*>>{
                 {GemmCase::Garbage::K_PADDING, " garbage=k-padding"}, {GemmCase::Garbage::OUTER_PADDING, " garbage=outer-padding"}}) {
            for (const int k : {320, 80, 256}) {
                GemmCase g = scaled(bf16, k, vec32, "vec32_ue8m0 thor-quantized");
                g.m = 160;
                g.n = 144;
                g.scales = GemmCase::Scales::FROM_DATA;
                g.scaleLayout = GemmCase::ScaleLayout::TILED;
                g.scalesGarbage = garbage;
                g.label += name;
                probe.run(g);
            }
        }
        // The dimension rule (zip 2324: in TN an M of 68 was refused and 72 taken, in NN 72 refused and 80 taken; an N
        // of 52 taken in both). These rows were written for the reading "every leading dimension a multiple of 16
        // bytes", and say what it predicts. The run of zip 2325 refused the four with a padded leading dimension
        // that it predicted ok, so the rule is on the row count itself, not the leading dimension: the rows of each
        // matrix as it is stored, times its element size, a multiple of 16 bytes (D: M; A: M or, transposed, K; B: K
        // or, transposed, N). Every row of that run fits it.
        {
            GemmCase g = scaled(f32, 256, vec32, "vec32_ue8m0 unit predict=tn-ok,nn-refused");
            g.m = 68;  // FP32 D: 272 bytes a column
            probe.run(g);
            g = scaled(bf16, 256, vec32, "vec32_ue8m0 unit predict=tn-ok,nn-refused");
            g.m = 68;
            g.padD = 4;  // D's leading dimension 72
            probe.run(g);
            g = scaled(bf16, 256, vec32, "vec32_ue8m0 unit predict=ok");
            g.m = 72;
            g.padD = 8;  // D's leading dimension 80, A's 72 in NN
            if (opA == CUBLAS_OP_N)
                g.padA = 8;  // A's leading dimension 80
            probe.run(g);
            g = scaled(bf16, 40, vec32, "vec32_ue8m0 unit predict=refused");  // A's (and in TN B's) leading dimension 40
            probe.run(g);
            g = scaled(bf16, 40, vec32, "vec32_ue8m0 unit predict=ok");
            if (opA != CUBLAS_OP_N)
                g.padA = 8;
            g.padB = 8;  // leading dimensions 48
            probe.run(g);
            for (const int n : {50, 49, 1, 2}) {
                g = scaled(bf16, 256, vec32, "vec32_ue8m0 unit predict=ok");
                g.n = n;
                probe.run(g);
            }
        }
    }

    // The other two layouts, NT and TT, which the column-wise copies of a training step use if they are stored as their
    // tensor is (not transposed): K strided in B (NT: and in A). Unit scales; Thor-quantized data; a dimension rule
    // row for N (B's leading dimension in NT and TT: predicted refused at 52, taken at 48 and 64).
    for (const auto& [opA, opB] : std::vector<std::pair<cublasOperation_t, cublasOperation_t>>{{CUBLAS_OP_N, CUBLAS_OP_T},
                                                                                              {CUBLAS_OP_T, CUBLAS_OP_T}}) {
        const cublasLtMatmulMatrixScale_t vec32 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        const auto scaled = [&, opA = opA, opB = opB](DataType d, int k, const char* name) {
            GemmCase g = gemm(e4m3, e4m3, d, d, CUBLAS_COMPUTE_32F);
            g.opA = opA;
            g.opB = opB;
            g.k = k;
            g.scaleMode = vec32;
            g.label = std::string("scales=") + name;
            return g;
        };
        probe.run(scaled(bf16, 256, "vec32_ue8m0 unit"));
        probe.run(scaled(f32, 256, "vec32_ue8m0 unit"));
        for (const auto& [m, n, k] : std::vector<std::tuple<int, int, int>>{{64, 48, 64}, {160, 144, 256}, {160, 144, 320}}) {
            GemmCase g = scaled(bf16, k, "vec32_ue8m0 thor-quantized");
            g.m = m;
            g.n = n;
            g.scales = GemmCase::Scales::FROM_DATA;
            g.scaleLayout = GemmCase::ScaleLayout::TILED;
            probe.run(g);
        }
        for (const int n : {52, 64}) {
            GemmCase g = scaled(bf16, 256, "vec32_ue8m0 unit");
            g.n = n;
            g.label += n == 52 ? " predict=refused" : " predict=ok";
            probe.run(g);
        }
        // K, the rows of a training step's tensors in the weight gradient's GEMM, where the tensors are stored as they
        // are (NT): K is then the row count of no matrix the GEMM is handed, so by the rule of zip 2325's rows (a
        // matrix's row count times its element size is a multiple of 16 bytes) it is free, a partial batch's count
        // included. In TT K is A's row count.
        for (const int k : {40, 250}) {
            GemmCase g = scaled(bf16, k, "vec32_ue8m0 thor-quantized k-rule");
            g.scales = GemmCase::Scales::FROM_DATA;
            g.scaleLayout = GemmCase::ScaleLayout::TILED;
            g.label += opA == CUBLAS_OP_N ? " predict=ok" : " predict=refused";
            probe.run(g);
        }
    }
}

// What an FP8 GEMM under 32-element UE8M0 scales costs beside the GEMMs Thor runs today, at Thor's layout (TN): timed,
// and 256 elements of each result checked (--sections=cublaslt_time; not in the default sections, so a baseline holds
// no times).
void runCublasLtTimeSection(const DeviceData& data, Report& report) {
    CublasLtProbe probe(data, report, "cublaslt_time");
    const DataType f32 = DataType::FP32, bf16 = DataType::BF16, e4m3 = DataType::FP8_E4M3;
    // cuBLASLt's M x N x K. The cubes; then a layer of 1024 features in and 4096 out over 8192 rows as Thor hands it
    // over (cuBLASLt's M is Thor's features out, its N Thor's rows): its forward, K the features in, and its weight
    // gradient, K the rows.
    for (const auto& [m, n, k] : std::vector<std::tuple<int, int, int>>{{1024, 1024, 1024}, {4096, 4096, 4096}, {4096, 8192, 1024}, {4096, 1024, 8192}}) {
        const auto timed = [m = m, n = n, k = k](DataType in, DataType out, cublasComputeType_t compute, const char* label) {
            GemmCase g;
            g.a = in;
            g.b = in;
            g.c = out;
            g.d = out;
            g.compute = compute;
            g.m = m;
            g.n = n;
            g.k = k;
            g.timeOnly = true;
            g.label = label;
            return g;
        };
        probe.run(timed(f32, f32, CUBLAS_COMPUTE_32F_FAST_TF32, "timed"));
        // Each into BF16 and into FP32 (zip 2331's question: what an FP32 D costs; it writes twice the bytes).
        for (const DataType out : {bf16, f32}) {
            probe.run(timed(bf16, out, CUBLAS_COMPUTE_32F, "timed"));
            probe.run(timed(e4m3, out, CUBLAS_COMPUTE_32F, "timed scales=tensorwide"));
            GemmCase g = timed(e4m3, out, CUBLAS_COMPUTE_32F, "timed scales=vec32_ue8m0 thor-quantized");
            g.scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            g.scales = GemmCase::Scales::FROM_DATA;
            g.scaleLayout = GemmCase::ScaleLayout::TILED;
            g.scalesGarbage = GemmCase::Garbage::BOTH;
            probe.run(g);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// cuDNN attention
// ------------------------------------------------------------------------------------------------------------------

struct AttentionCase {
    std::string name;
    std::string thor = "guarded";
    DataType dataType = DataType::FP16;
    AttentionTensorLayout layout = AttentionTensorLayout::BSHD;
    int64_t batch = 2;
    int64_t queryHeads = 4;
    int64_t kvHeads = 4;
    int64_t queryLength = 16;
    int64_t kvLength = 16;
    int64_t qkDim = 64;
    int64_t vDim = 64;
    AttentionMaskKind mask = AttentionMaskKind::None;
    int64_t leftBound = 0;
    int64_t rightBound = 0;
    bool alibi = false;
    std::vector<int64_t> biasDims;  // empty: no bias
    bool padding = false;
    std::vector<int32_t> qLengths;   // padding: per batch item
    std::vector<int32_t> kvLengths;  // padding: per batch item
    bool dropout = false;
    bool backward = false;  // with a bias, backward also asks for the dense [B,Hq,Sq,Skv] dBias (Thor's wrapper requires it)
    int64_t pagedBlock = 0;  // > 0: paged K/V with this block size
};

// CPU attention in semantic [B,H,S,D] order, FP32 from the values the library read.
struct AttentionReference {
    std::vector<float> o;      // [B,Hq,Sq,Dv]
    std::vector<float> probs;  // [B,Hq,Sq,Skv]
    std::vector<float> dQ, dK, dV;
    std::vector<float> dBias;       // reduced to the bias's own (possibly broadcast) shape
    std::vector<float> dBiasDense;  // [B,Hq,Sq,Skv]: what cuDNN writes
};

std::vector<float> alibiSlopes(int64_t heads) {
    const int64_t closest = int64_t{1} << static_cast<int64_t>(std::floor(std::log2(static_cast<double>(heads))));
    std::vector<float> slopes;
    const double base = std::pow(2.0, -8.0 / static_cast<double>(closest));
    for (int64_t i = 1; i <= closest; ++i)
        slopes.push_back(static_cast<float>(std::pow(base, static_cast<double>(i))));
    const double extraBase = std::pow(2.0, -4.0 / static_cast<double>(closest));
    for (int64_t i = 0; i < heads - closest; ++i)
        slopes.push_back(static_cast<float>(std::pow(extraBase, static_cast<double>(1 + 2 * i))));
    return slopes;
}

bool maskAllows(const AttentionCase& c, int64_t i, int64_t j, int64_t qValid, int64_t kvValid) {
    switch (c.mask) {
        case AttentionMaskKind::None:
            return true;
        case AttentionMaskKind::CausalTopLeft:
            return j <= i + c.rightBound;
        case AttentionMaskKind::SlidingWindowTopLeft:
            return j > i - c.leftBound && j <= i + c.rightBound;
        case AttentionMaskKind::CausalBottomRight:
            return j <= i + (kvValid - qValid);
        case AttentionMaskKind::SlidingWindowBottomRight: {
            const int64_t center = i + (kvValid - qValid);
            return j > center - c.leftBound && j <= center + c.rightBound;
        }
    }
    return true;
}

int64_t semanticIndex(const std::vector<int64_t>& dims, int64_t b, int64_t h, int64_t s, int64_t d) {
    // Broadcast any dimension of extent 1.
    const int64_t bb = dims[0] == 1 ? 0 : b;
    const int64_t hh = dims[1] == 1 ? 0 : h;
    const int64_t ss = dims[2] == 1 ? 0 : s;
    const int64_t dd = dims[3] == 1 ? 0 : d;
    return ((bb * dims[1] + hh) * dims[2] + ss) * dims[3] + dd;
}

AttentionReference attentionReference(const AttentionCase& c,
                                      const std::vector<float>& q,
                                      const std::vector<float>& k,
                                      const std::vector<float>& v,
                                      const std::vector<float>& bias,
                                      const std::vector<float>& dO,
                                      float scale) {
    const int64_t B = c.batch, Hq = c.queryHeads, Hk = c.kvHeads, Sq = c.queryLength, Sk = c.kvLength, Dk = c.qkDim, Dv = c.vDim;
    const int64_t group = Hq / Hk;
    const std::vector<float> slopes = c.alibi ? alibiSlopes(Hq) : std::vector<float>{};
    AttentionReference r;
    r.o.assign(B * Hq * Sq * Dv, 0.0f);
    r.probs.assign(B * Hq * Sq * Sk, 0.0f);
    auto qAt = [&](int64_t b, int64_t h, int64_t s, int64_t d) { return q[((b * Hq + h) * Sq + s) * Dk + d]; };
    auto kAt = [&](int64_t b, int64_t h, int64_t s, int64_t d) { return k[((b * Hk + h) * Sk + s) * Dk + d]; };
    auto vAt = [&](int64_t b, int64_t h, int64_t s, int64_t d) { return v[((b * Hk + h) * Sk + s) * Dv + d]; };

    for (int64_t b = 0; b < B; ++b) {
        const int64_t qValid = c.padding ? c.qLengths[b] : Sq;
        const int64_t kvValid = c.padding ? c.kvLengths[b] : Sk;
        for (int64_t h = 0; h < Hq; ++h) {
            const int64_t hk = h / group;
            for (int64_t i = 0; i < qValid; ++i) {
                std::vector<double> scores(Sk, -1e30);
                double best = -1e30;
                for (int64_t j = 0; j < kvValid; ++j) {
                    if (!maskAllows(c, i, j, qValid, kvValid))
                        continue;
                    double dot = 0.0;
                    for (int64_t d = 0; d < Dk; ++d)
                        dot += static_cast<double>(qAt(b, h, i, d)) * kAt(b, hk, j, d);
                    double score = dot * scale;
                    if (!c.biasDims.empty())
                        score += bias[semanticIndex(c.biasDims, b, h, i, j)];
                    if (c.alibi)
                        score += static_cast<double>(slopes[h]) * static_cast<double>(j - i);
                    scores[j] = score;
                    best = std::max(best, score);
                }
                double sum = 0.0;
                for (int64_t j = 0; j < Sk; ++j)
                    if (scores[j] > -1e29)
                        sum += std::exp(scores[j] - best);
                for (int64_t j = 0; j < Sk; ++j) {
                    if (scores[j] <= -1e29)
                        continue;
                    // The FP8 path quantizes P to FP8 before P·V; the FP8 tolerance covers that.
                    r.probs[((b * Hq + h) * Sq + i) * Sk + j] = static_cast<float>(std::exp(scores[j] - best) / sum);
                }
                for (int64_t d = 0; d < Dv; ++d) {
                    double acc = 0.0;
                    for (int64_t j = 0; j < Sk; ++j)
                        acc += static_cast<double>(r.probs[((b * Hq + h) * Sq + i) * Sk + j]) * vAt(b, hk, j, d);
                    r.o[((b * Hq + h) * Sq + i) * Dv + d] = static_cast<float>(acc);
                }
            }
        }
    }
    if (dO.empty())
        return r;

    r.dQ.assign(q.size(), 0.0f);
    r.dK.assign(k.size(), 0.0f);
    r.dV.assign(v.size(), 0.0f);
    std::vector<double> dBiasDense(B * Hq * Sq * Sk, 0.0);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < Hq; ++h) {
            const int64_t hk = h / group;
            for (int64_t i = 0; i < Sq; ++i) {
                const size_t row = static_cast<size_t>((b * Hq + h) * Sq + i);
                double rowDot = 0.0;  // sum_d dO * O
                for (int64_t d = 0; d < Dv; ++d)
                    rowDot += static_cast<double>(dO[row * Dv + d]) * r.o[row * Dv + d];
                for (int64_t j = 0; j < Sk; ++j) {
                    const double p = r.probs[row * Sk + j];
                    if (p == 0.0)
                        continue;
                    double dP = 0.0;
                    for (int64_t d = 0; d < Dv; ++d) {
                        dP += static_cast<double>(dO[row * Dv + d]) * vAt(b, hk, j, d);
                        r.dV[((b * Hk + hk) * Sk + j) * Dv + d] += static_cast<float>(p * dO[row * Dv + d]);
                    }
                    const double dS = p * (dP - rowDot);
                    dBiasDense[row * Sk + j] = dS;
                    for (int64_t d = 0; d < Dk; ++d) {
                        r.dQ[row * Dk + d] += static_cast<float>(dS * scale * kAt(b, hk, j, d));
                        r.dK[((b * Hk + hk) * Sk + j) * Dk + d] += static_cast<float>(dS * scale * qAt(b, h, i, d));
                    }
                }
            }
        }
    }
    r.dBiasDense.assign(dBiasDense.begin(), dBiasDense.end());
    if (!c.biasDims.empty()) {
        const std::vector<int64_t>& dims = c.biasDims;
        r.dBias.assign(dims[0] * dims[1] * dims[2] * dims[3], 0.0f);
        std::vector<double> acc(r.dBias.size(), 0.0);
        for (int64_t b = 0; b < B; ++b)
            for (int64_t h = 0; h < Hq; ++h)
                for (int64_t i = 0; i < Sq; ++i)
                    for (int64_t j = 0; j < Sk; ++j)
                        acc[semanticIndex(dims, b, h, i, j)] += dBiasDense[((b * Hq + h) * Sq + i) * Sk + j];
        for (size_t i = 0; i < acc.size(); ++i)
            r.dBias[i] = static_cast<float>(acc[i]);
    }
    return r;
}

// Host values in semantic [B,H,S,D] order <-> the physical buffer an attention spec describes.
std::vector<float> toPhysical(const AttentionTensorSpec& spec, const std::vector<float>& semantic) {
    const std::vector<int64_t>& dims = spec.dimensions;
    std::vector<float> physical(semantic.size());
    size_t at = 0;
    for (int64_t b = 0; b < dims[0]; ++b)
        for (int64_t h = 0; h < dims[1]; ++h)
            for (int64_t s = 0; s < dims[2]; ++s)
                for (int64_t d = 0; d < dims[3]; ++d)
                    physical[b * spec.strides[0] + h * spec.strides[1] + s * spec.strides[2] + d * spec.strides[3]] = semantic[at++];
    return physical;
}

std::vector<float> fromPhysical(const AttentionTensorSpec& spec, const std::vector<float>& physical) {
    const std::vector<int64_t>& dims = spec.dimensions;
    std::vector<float> semantic(physical.size());
    size_t at = 0;
    for (int64_t b = 0; b < dims[0]; ++b)
        for (int64_t h = 0; h < dims[1]; ++h)
            for (int64_t s = 0; s < dims[2]; ++s)
                for (int64_t d = 0; d < dims[3]; ++d)
                    semantic[at++] = physical[b * spec.strides[0] + h * spec.strides[1] + s * spec.strides[2] + d * spec.strides[3]];
    return semantic;
}

AttentionTensorSpec denseScoreSpec(std::vector<int64_t> dims, DataType dataType) {
    AttentionTensorSpec spec;
    spec.dimensions = dims;
    spec.strides.assign(dims.size(), 1);
    for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i)
        spec.strides[i] = spec.strides[i + 1] * dims[i + 1];
    spec.dataType = dataType;
    return spec;
}

class AttentionProbe {
   public:
    AttentionProbe(const DeviceData& data, Report& report, int gpuNum) : data(data), report(report), gpuNum(gpuNum) {}

    void run(const AttentionCase& c) {
        ProbeRow row;
        row.section = "attention";
        row.name = c.name;
        row.thor = c.thor;
        if (!report.selected(row.name))
            return;
        try {
            runCase(c, row);
        } catch (const std::exception& e) {
            const std::string message = e.what();
            // cuDNN and cuDNN Frontend refusals come through Thor's "cuDNN Frontend" errors with the library's status or
            // reasons in them; anything else is a Thor check (the descriptor's or the wrapper's own).
            const bool library = message.find("cuDNN Frontend") != std::string::npos ||
                                 message.find("CUDNN_STATUS") != std::string::npos || message.find("Reason: ") != std::string::npos;
            row.status = library ? "rejected" : "thor_guard";
            row.reason = condenseReason(message);
            row.fullReason = message;
            const cudaError_t sticky = cudaGetLastError();
            if (sticky != cudaSuccess) {
                row.status = "error";
                row.reason = std::string("CUDA error: ") + cudaGetErrorString(sticky) + "; " + row.reason;
            }
        }
        report.add(std::move(row));
    }

   private:
    void runCase(const AttentionCase& c, ProbeRow& row) {
        const bool fp8 = isFp8(c.dataType);
        const bool paged = c.pagedBlock > 0;
        const int64_t pages = paged ? (c.kvLength + c.pagedBlock - 1) / c.pagedBlock : 0;
        const int64_t blocks = paged ? c.batch * pages : 0;

        // Paged K/V containers are [blocks, H, block, D]; Q and O go with them as BHSD.
        const AttentionTensorLayout layout = paged ? AttentionTensorLayout::BHSD : c.layout;
        CudnnAttentionDescriptor descriptor;
        descriptor.q = AttentionTensorSpec::fromLayout(layout, c.batch, c.queryHeads, c.queryLength, c.qkDim, c.dataType);
        descriptor.o = AttentionTensorSpec::fromLayout(layout, c.batch, c.queryHeads, c.queryLength, c.vDim, c.dataType);
        if (paged) {
            descriptor.k = AttentionTensorSpec::bhsd(blocks, c.kvHeads, c.pagedBlock, c.qkDim, c.dataType);
            descriptor.v = AttentionTensorSpec::bhsd(blocks, c.kvHeads, c.pagedBlock, c.vDim, c.dataType);
            descriptor.usePagedKvCache = true;
            descriptor.pagedKv.maxSequenceLengthKv = c.kvLength;
        } else {
            descriptor.k = AttentionTensorSpec::fromLayout(c.layout, c.batch, c.kvHeads, c.kvLength, c.qkDim, c.dataType);
            descriptor.v = AttentionTensorSpec::fromLayout(c.layout, c.batch, c.kvHeads, c.kvLength, c.vDim, c.dataType);
        }
        descriptor.computeDataType = DataType::FP32;
        descriptor.intermediateDataType = DataType::FP32;
        descriptor.maskKind = c.mask;
        descriptor.diagonalLeftBound = c.leftBound;
        descriptor.diagonalRightBound = c.rightBound;
        descriptor.useAlibiMask = c.alibi;
        descriptor.usePaddingMask = c.padding || paged;
        descriptor.useFp8 = fp8;
        descriptor.generateStats = c.backward;
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.qkDim));
        descriptor.attentionScale = scale;
        if (!c.biasDims.empty()) {
            descriptor.useBias = true;
            descriptor.bias = denseScoreSpec(c.biasDims, fp8 ? c.dataType : DataType::FP32);
            // Thor's wrapper takes only the full dense dBias; cuDNN's flash backward writes it in the I/O type.
            if (c.backward)
                descriptor.dBias = denseScoreSpec({c.batch, c.queryHeads, c.queryLength, c.kvLength}, c.dataType);
        }
        if (c.dropout) {
            descriptor.dropout.probability = 0.125f;
            descriptor.dropout.usePhilox = true;
        }
        descriptor.debugName = "thor_library_support_probe_" + c.name;

        // Inputs, in semantic order, as the dtype holds them.
        const int64_t qCount = c.batch * c.queryHeads * c.queryLength * c.qkDim;
        const int64_t kCount = c.batch * c.kvHeads * c.kvLength * c.qkDim;
        const int64_t vCount = c.batch * c.kvHeads * c.kvLength * c.vDim;
        const std::vector<float> q = data.quantize(randomValues(qCount, -1.0f, 1.0f, 101), c.dataType);
        const std::vector<float> k = data.quantize(randomValues(kCount, -1.0f, 1.0f, 103), c.dataType);
        const std::vector<float> v = data.quantize(randomValues(vCount, -1.0f, 1.0f, 107), c.dataType);
        std::vector<float> bias;
        if (!c.biasDims.empty())
            bias = data.quantize(randomValues(c.biasDims[0] * c.biasDims[1] * c.biasDims[2] * c.biasDims[3], -0.5f, 0.5f, 109),
                                 descriptor.bias->dataType);

        Tensor qT = data.upload(toPhysical(descriptor.q, q), c.dataType, physicalDimensionsForAttentionSpec(descriptor.q));
        Tensor kT;
        Tensor vT;
        std::optional<Tensor> pageTable;
        if (paged) {
            // Block b * pages + p holds batch item b's page p.
            std::vector<float> kContainer(blocks * c.kvHeads * c.pagedBlock * c.qkDim, 0.0f);
            std::vector<float> vContainer(blocks * c.kvHeads * c.pagedBlock * c.vDim, 0.0f);
            for (int64_t b = 0; b < c.batch; ++b)
                for (int64_t h = 0; h < c.kvHeads; ++h)
                    for (int64_t s = 0; s < c.kvLength; ++s) {
                        const int64_t block = b * pages + s / c.pagedBlock, slot = s % c.pagedBlock;
                        for (int64_t d = 0; d < c.qkDim; ++d)
                            kContainer[((block * c.kvHeads + h) * c.pagedBlock + slot) * c.qkDim + d] =
                                k[((b * c.kvHeads + h) * c.kvLength + s) * c.qkDim + d];
                        for (int64_t d = 0; d < c.vDim; ++d)
                            vContainer[((block * c.kvHeads + h) * c.pagedBlock + slot) * c.vDim + d] =
                                v[((b * c.kvHeads + h) * c.kvLength + s) * c.vDim + d];
                    }
            kT = data.upload(kContainer, c.dataType, physicalDimensionsForAttentionSpec(descriptor.k));
            vT = data.upload(vContainer, c.dataType, physicalDimensionsForAttentionSpec(descriptor.v));
            std::vector<float> table(c.batch * pages);
            for (int64_t i = 0; i < c.batch * pages; ++i)
                table[i] = static_cast<float>(i);
            pageTable = data.upload(table, DataType::INT32, {static_cast<uint64_t>(c.batch), 1, static_cast<uint64_t>(pages), 1});
        } else {
            kT = data.upload(toPhysical(descriptor.k, k), c.dataType, physicalDimensionsForAttentionSpec(descriptor.k));
            vT = data.upload(toPhysical(descriptor.v, v), c.dataType, physicalDimensionsForAttentionSpec(descriptor.v));
        }
        Tensor oT = data.zeros(c.dataType, physicalDimensionsForAttentionSpec(descriptor.o));
        Tensor stats = data.zeros(DataType::FP32,
                                  {static_cast<uint64_t>(c.batch), static_cast<uint64_t>(c.queryHeads), static_cast<uint64_t>(c.queryLength), 1});

        CudnnAttentionForwardArgs forward{.q = qT, .k = kT, .v = vT, .o = oT};
        if (c.backward)
            forward.stats = stats;
        std::optional<Tensor> biasT;
        if (!c.biasDims.empty()) {
            std::vector<uint64_t> dims(c.biasDims.begin(), c.biasDims.end());
            biasT = data.upload(bias, descriptor.bias->dataType, dims);
            forward.bias = biasT;
        }
        AttentionCase reference = c;
        if (descriptor.usePaddingMask) {
            if (!reference.padding) {
                reference.padding = true;
                reference.qLengths.assign(c.batch, static_cast<int32_t>(c.queryLength));
                reference.kvLengths.assign(c.batch, static_cast<int32_t>(c.kvLength));
            }
            std::vector<float> qLengths(reference.qLengths.begin(), reference.qLengths.end());
            std::vector<float> kvLengths(reference.kvLengths.begin(), reference.kvLengths.end());
            forward.seqLenQ = data.upload(qLengths, DataType::INT32, {static_cast<uint64_t>(c.batch)});
            forward.seqLenKv = data.upload(kvLengths, DataType::INT32, {static_cast<uint64_t>(c.batch)});
        }
        if (paged) {
            forward.pageTableK = pageTable;
            forward.pageTableV = pageTable;
        }
        if (c.dropout) {
            forward.dropoutSeed = data.scalar(DataType::INT64, 1234.0);
            forward.dropoutOffset = data.scalar(DataType::INT64, 0.0);
        }
        if (fp8) {
            forward.descaleQ = data.scalar(DataType::FP32, 1.0);
            forward.descaleK = data.scalar(DataType::FP32, 1.0);
            forward.descaleV = data.scalar(DataType::FP32, 1.0);
            forward.descaleS = data.scalar(DataType::FP32, 1.0);
            forward.scaleS = data.scalar(DataType::FP32, 1.0);
            forward.scaleO = data.scalar(DataType::FP32, 1.0);
            forward.amaxS = data.scalar(DataType::FP32, 0.0);
            forward.amaxO = data.scalar(DataType::FP32, 0.0);
        }

        CudnnScaledDotProductAttention& attention = CudnnScaledDotProductAttention::instance();
        attention.clearSelectionCache();
        Stream stream = data.getStream();
        CudnnAttentionExecutablePlan forwardPlan = attention.prepareForward(descriptor, forward, stream);
        std::optional<Tensor> forwardWorkspace = workspaceFor(attention.forwardWorkspaceSizeInBytes(descriptor, gpuNum));
        attention.forward(forwardPlan, forward, forwardWorkspace, stream);
        checkCuda(cudaStreamSynchronize(stream.getStream()), "attention forward");

        std::vector<float> dO;
        Tensor dOT, dQT, dKT, dVT;
        std::optional<Tensor> dBiasT;
        if (c.backward) {
            dO = data.quantize(randomValues(c.batch * c.queryHeads * c.queryLength * c.vDim, -1.0f, 1.0f, 113), c.dataType);
            dOT = data.upload(toPhysical(descriptor.o, dO), c.dataType, physicalDimensionsForAttentionSpec(descriptor.o));
            dQT = data.zeros(c.dataType, physicalDimensionsForAttentionSpec(descriptor.q));
            dKT = data.zeros(c.dataType, physicalDimensionsForAttentionSpec(descriptor.k));
            dVT = data.zeros(c.dataType, physicalDimensionsForAttentionSpec(descriptor.v));
            CudnnAttentionBackwardArgs backward{
                .q = qT, .k = kT, .v = vT, .o = oT, .dO = dOT, .stats = stats, .dQ = dQT, .dK = dKT, .dV = dVT};
            backward.bias = forward.bias;
            if (descriptor.dBias.has_value()) {
                const std::vector<int64_t>& dims = descriptor.dBias->dimensions;
                dBiasT = data.zeros(c.dataType, std::vector<uint64_t>(dims.begin(), dims.end()));
                backward.dBias = dBiasT;
            }
            backward.seqLenQ = forward.seqLenQ;
            backward.seqLenKv = forward.seqLenKv;
            backward.dropoutSeed = forward.dropoutSeed;
            backward.dropoutOffset = forward.dropoutOffset;
            if (fp8) {
                backward.descaleQ = forward.descaleQ;
                backward.descaleK = forward.descaleK;
                backward.descaleV = forward.descaleV;
                backward.descaleO = data.scalar(DataType::FP32, 1.0);
                backward.descaleDO = data.scalar(DataType::FP32, 1.0);
                backward.descaleS = forward.descaleS;
                backward.descaleDP = data.scalar(DataType::FP32, 1.0);
                backward.scaleS = forward.scaleS;
                backward.scaleDQ = data.scalar(DataType::FP32, 1.0);
                backward.scaleDK = data.scalar(DataType::FP32, 1.0);
                backward.scaleDV = data.scalar(DataType::FP32, 1.0);
                backward.scaleDP = data.scalar(DataType::FP32, 1.0);
                backward.amaxDQ = data.scalar(DataType::FP32, 0.0);
                backward.amaxDK = data.scalar(DataType::FP32, 0.0);
                backward.amaxDV = data.scalar(DataType::FP32, 0.0);
                backward.amaxDP = data.scalar(DataType::FP32, 0.0);
            }
            CudnnAttentionExecutablePlan backwardPlan = attention.prepareBackward(descriptor, backward, stream);
            std::optional<Tensor> backwardWorkspace = workspaceFor(attention.backwardWorkspaceSizeInBytes(descriptor, gpuNum));
            attention.backward(backwardPlan, backward, backwardWorkspace, stream);
            checkCuda(cudaStreamSynchronize(stream.getStream()), "attention backward");
        }

        if (c.dropout) {
            const std::vector<float> o = data.download(oT);
            bool finite = true;
            for (float value : o)
                finite = finite && std::isfinite(value);
            row.status = finite ? "ran" : "wrong";
            row.reason = finite ? "dropout: not checked against a reference" : "non-finite output";
            return;
        }

        const AttentionReference want = attentionReference(reference, q, k, v, bias, dO, scale);
        const double tolerance = fp8 ? 0.2 : (c.dataType == DataType::BF16 ? 8e-2 : 5e-2);
        std::ostringstream parts;
        double worst = normalizedError(fromPhysical(descriptor.o, data.download(oT)), data.quantize(want.o, c.dataType));
        parts << "o " << worst;
        if (c.backward) {
            if (paged) {
                parts << "; paged dK/dV not compared";
                const double dQ = normalizedError(fromPhysical(descriptor.q, data.download(dQT)), want.dQ);
                parts << "; dQ " << dQ;
                worst = std::max(worst, dQ);
            } else {
                const double dQ = normalizedError(fromPhysical(descriptor.q, data.download(dQT)), want.dQ);
                const double dK = normalizedError(fromPhysical(descriptor.k, data.download(dKT)), want.dK);
                const double dV = normalizedError(fromPhysical(descriptor.v, data.download(dVT)), want.dV);
                parts << "; dQ " << dQ << "; dK " << dK << "; dV " << dV;
                worst = std::max({worst, dQ, dK, dV});
            }
            if (dBiasT.has_value()) {
                const double dBias = normalizedError(data.download(dBiasT.value()), want.dBiasDense);
                parts << "; dBias " << dBias;
                worst = std::max(worst, dBias);
            }
        }
        row.error = worst;
        row.status = worst <= tolerance ? "ok" : "wrong";
        if (row.status == "wrong")
            row.reason = parts.str();
    }

    std::optional<Tensor> workspaceFor(uint64_t bytes) const {
        if (bytes == 0)
            return std::nullopt;
        return Tensor(data.placement(), TensorDescriptor(DataType::UINT8, {bytes}), 256);
    }

    const DeviceData& data;
    Report& report;
    int gpuNum;
};

std::vector<AttentionCase> attentionCases() {
    std::vector<AttentionCase> cases;
    auto add = [&](AttentionCase c) { cases.push_back(std::move(c)); };
    auto base = [](std::string name, std::string thor) {
        AttentionCase c;
        c.name = std::move(name);
        c.thor = std::move(thor);
        return c;
    };
    const DataType e4m3 = DataType::FP8_E4M3, e5m2 = DataType::FP8_E5M2;

    // Controls: what Thor ships. A failure here is a library regression.
    {
        AttentionCase c = base("f16 fwd+bwd", "allowed");
        c.backward = true;
        add(c);
        c = base("bf16 causal fwd+bwd", "allowed");
        c.dataType = DataType::BF16;
        c.mask = AttentionMaskKind::CausalTopLeft;
        c.backward = true;
        add(c);
        c = base("f16 gqa causal_br fwd+bwd", "allowed");
        c.kvHeads = 2;
        c.mask = AttentionMaskKind::CausalBottomRight;
        c.kvLength = 32;
        c.backward = true;
        add(c);
        c = base("f16 bias[B,H,Sq,Skv] fwd+bwd dBias", "allowed");
        c.biasDims = {2, 4, 16, 16};
        c.backward = true;
        add(c);
        c = base("bf16 bias[1,H,Sq,Skv] fwd+bwd dBias", "allowed");
        c.dataType = DataType::BF16;
        c.biasDims = {1, 4, 16, 16};
        c.backward = true;
        add(c);
        c = base("f16 alibi causal fwd", "allowed");
        c.mask = AttentionMaskKind::CausalTopLeft;
        c.alibi = true;
        add(c);
        c = base("f16 padding fwd+bwd", "allowed");
        c.padding = true;
        c.qLengths = {16, 11};
        c.kvLengths = {16, 9};
        c.backward = true;
        add(c);
        c = base("f16 paged_kv q1 fwd", "allowed");
        c.queryLength = 1;
        c.kvLength = 8;
        c.pagedBlock = 4;
        c.qkDim = c.vDim = 16;
        c.padding = true;
        c.qLengths = {1, 1};
        c.kvLengths = {8, 5};
        add(c);
    }

    // ALiBi beyond a causal diagonal with right bound 0.
    {
        AttentionCase c = base("f16 alibi no_mask fwd", "guarded");
        c.alibi = true;
        add(c);
        c = base("f16 alibi causal right_bound=2 fwd", "guarded");
        c.alibi = true;
        c.mask = AttentionMaskKind::CausalTopLeft;
        c.rightBound = 2;
        add(c);
        c = base("f16 alibi padding fwd", "guarded");
        c.alibi = true;
        c.padding = true;
        c.qLengths = {16, 11};
        c.kvLengths = {16, 9};
        add(c);
        c = base("f16 alibi causal fwd+bwd", "allowed");
        c.alibi = true;
        c.mask = AttentionMaskKind::CausalTopLeft;
        c.backward = true;
        add(c);
    }

    // Bottom-right (decode) masks with bias, ALiBi or dropout.
    for (const auto& [mask, maskName] : std::vector<std::pair<AttentionMaskKind, std::string>>{
             {AttentionMaskKind::CausalBottomRight, "causal_br"}, {AttentionMaskKind::SlidingWindowBottomRight, "sliding_br"}}) {
        AttentionCase c = base("f16 " + maskName + " bias fwd", "guarded");
        c.mask = mask;
        c.leftBound = mask == AttentionMaskKind::SlidingWindowBottomRight ? 8 : 0;
        c.kvLength = 32;
        c.biasDims = {2, 4, 16, 32};
        add(c);
        AttentionCase a = c;
        a.name = "f16 " + maskName + " alibi fwd";
        a.biasDims.clear();
        a.alibi = true;
        add(a);
        AttentionCase d = c;
        d.name = "f16 " + maskName + " dropout fwd";
        d.biasDims.clear();
        d.dropout = true;
        add(d);
    }

    // Sequence-broadcast bias backward: Thor materializes the bias to dense [B,H,Sq,Skv] before cuDNN backward (and
    // reduces dBias back). Here cuDNN gets the broadcast bias itself; dBias is the dense one. Thor's notes: some shapes
    // were rejected on sm_120 and some accepted Skv-vector shapes gave wrong gradients.
    for (const std::vector<int64_t>& dims : std::vector<std::vector<int64_t>>{
             {1, 1, 1, 16}, {1, 4, 1, 16}, {2, 1, 1, 16}, {2, 4, 1, 16}, {1, 1, 16, 1}, {2, 4, 16, 1}, {1, 1, 1, 1}, {2, 4, 1, 1}}) {
        std::ostringstream name;
        name << "f16 bias[" << dims[0] << ',' << dims[1] << ',' << dims[2] << ',' << dims[3] << "] bwd dBias";
        AttentionCase c = base(name.str(), "workaround");
        c.biasDims = dims;
        c.backward = true;
        add(c);
        // The forward with the same bias is what Thor ships.
        std::ostringstream forwardName;
        forwardName << "f16 bias[" << dims[0] << ',' << dims[1] << ',' << dims[2] << ',' << dims[3] << "] fwd";
        AttentionCase forward = base(forwardName.str(), "allowed");
        forward.biasDims = dims;
        add(forward);
    }

    // Paged KV with bias or dropout, and paged KV backward.
    {
        AttentionCase c = base("f16 paged_kv q1 bias fwd", "guarded");
        c.queryLength = 1;
        c.kvLength = 8;
        c.pagedBlock = 4;
        c.qkDim = c.vDim = 16;
        c.padding = true;
        c.qLengths = {1, 1};
        c.kvLengths = {8, 5};
        c.biasDims = {2, 4, 1, 8};
        add(c);
        AttentionCase d = c;
        d.name = "f16 paged_kv q1 dropout fwd";
        d.biasDims.clear();
        d.dropout = true;
        add(d);
        AttentionCase b = c;
        b.name = "f16 paged_kv q1 fwd+bwd";
        b.biasDims.clear();
        b.backward = true;
        add(b);
    }

    // FP8 (Thor: forward only; no bias, dropout, paged KV, head dim > 128, or Sq = 1).
    for (DataType dt : {e4m3, e5m2}) {
        const std::string p = dtypeName(dt) + " ";
        AttentionCase c = base(p + "fwd", "allowed");
        c.dataType = dt;
        add(c);
        AttentionCase g = c;
        g.name = p + "gqa causal fwd";
        g.kvHeads = 2;
        g.mask = AttentionMaskKind::CausalTopLeft;
        add(g);
        // Bottom-right at Skv > Sq, where it differs from top-left.
        AttentionCase br = c;
        br.name = p + "causal_br kv32 fwd";
        br.mask = AttentionMaskKind::CausalBottomRight;
        br.kvLength = 32;
        add(br);
        AttentionCase slidingBr = c;
        slidingBr.name = p + "sliding_br kv32 fwd";
        slidingBr.mask = AttentionMaskKind::SlidingWindowBottomRight;
        slidingBr.leftBound = 4;
        slidingBr.kvLength = 32;
        add(slidingBr);
        AttentionCase d128 = c;
        d128.name = p + "d128 fwd";
        d128.qkDim = d128.vDim = 128;
        add(d128);
        AttentionCase pad = c;
        pad.name = p + "padding fwd";
        pad.padding = true;
        pad.qLengths = {16, 11};
        pad.kvLengths = {16, 9};
        add(pad);

        AttentionCase d256 = c;
        d256.thor = "guarded";
        d256.name = p + "d256 fwd";
        d256.qkDim = d256.vDim = 256;
        add(d256);
        AttentionCase d192 = c;
        d192.thor = "guarded";
        d192.name = p + "qk192 v128 fwd";
        d192.qkDim = 192;
        d192.vDim = 128;
        add(d192);
        AttentionCase decode = c;
        decode.thor = "guarded";
        decode.name = p + "q1 kv64 causal fwd";
        decode.queryLength = 1;
        decode.kvLength = 64;
        decode.mask = AttentionMaskKind::CausalTopLeft;
        add(decode);
        AttentionCase bias = c;
        bias.thor = "guarded";
        bias.name = p + "bias fwd";
        bias.biasDims = {2, 4, 16, 16};
        add(bias);
        AttentionCase drop = c;
        drop.thor = "guarded";
        drop.name = p + "dropout fwd";
        drop.dropout = true;
        add(drop);
        AttentionCase alibi = c;
        alibi.name = p + "alibi causal fwd";
        alibi.alibi = true;
        alibi.mask = AttentionMaskKind::CausalTopLeft;
        add(alibi);
        AttentionCase sliding = c;
        sliding.name = p + "sliding_tl fwd";
        sliding.mask = AttentionMaskKind::SlidingWindowTopLeft;
        sliding.leftBound = 4;
        add(sliding);
        AttentionCase pagedKv = c;
        pagedKv.thor = "guarded";
        pagedKv.name = p + "paged_kv q1 fwd";
        pagedKv.queryLength = 1;
        pagedKv.kvLength = 8;
        pagedKv.pagedBlock = 4;
        pagedKv.qkDim = pagedKv.vDim = 64;
        pagedKv.padding = true;
        pagedKv.qLengths = {1, 1};
        pagedKv.kvLengths = {8, 5};
        add(pagedKv);
        AttentionCase bwd = c;
        bwd.thor = "guarded";
        bwd.name = p + "fwd+bwd";
        bwd.backward = true;
        add(bwd);
        AttentionCase bwdCausal = bwd;
        bwdCausal.name = p + "causal fwd+bwd";
        bwdCausal.mask = AttentionMaskKind::CausalTopLeft;
        add(bwdCausal);
    }
    return cases;
}

void runAttentionSection(const DeviceData& data, Report& report, int gpuNum) {
    // Thor's support-surface guards step aside for these; the library decides.
    setenv("THOR_EXPERIMENTAL_CUDNN_ATTENTION_SUPPORT_SURFACE", "1", 1);
    setenv("THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD", "1", 1);
    AttentionProbe probe(data, report, gpuNum);
    for (const AttentionCase& c : attentionCases())
        probe.run(c);
}

// ------------------------------------------------------------------------------------------------------------------

std::string versionsLine(int gpuNum) {
    cudaDeviceProp prop{};
    checkCuda(cudaGetDeviceProperties(&prop, gpuNum), "cudaGetDeviceProperties");
    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    std::ostringstream out;
    out << "gpu=\"" << prop.name << "\" sm=" << prop.major << prop.minor << " cuda_runtime=" << runtime << " driver=" << driver
        << " cublasLt=" << cublasLtGetVersion() << " cudnn=" << cudnnGetVersion();
#if defined(CUDNN_FRONTEND_VERSION)
    out << " cudnn_frontend=" << CUDNN_FRONTEND_VERSION;
#endif
    return out.str();
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> items;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ','))
        if (!item.empty())
            items.push_back(item);
    return items;
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const std::string& prefix) -> std::optional<std::string> {
            if (arg.rfind(prefix, 0) == 0)
                return arg.substr(prefix.size());
            return std::nullopt;
        };
        if (auto v = value("--sections="))
            options.sections = splitList(*v);
        else if (auto v = value("--case="))
            options.caseFilter = *v;
        else if (auto v = value("--csv="))
            options.csvPath = *v;
        else if (auto v = value("--baseline="))
            options.baselinePath = *v;
        else if (auto v = value("--gpu="))
            options.gpuNum = std::stoi(*v);
        else if (arg == "--verbose")
            options.verbose = true;
        else
            throw std::invalid_argument("unknown argument " + arg +
                                        " (usage: [--sections=cublaslt,attention] [--case=SUBSTRING] [--csv=PATH] "
                                        "[--baseline=PATH] [--gpu=N] [--verbose])");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        checkCuda(cudaSetDevice(options.gpuNum), "cudaSetDevice");
        const std::string versions = versionsLine(options.gpuNum);
        std::printf("%s\n\n%-12s %-9s %-10s %-58s\n", versions.c_str(), "status", "section", "thor", "case");

        Report report(options);
        Stream stream(options.gpuNum);
        DeviceData data(options.gpuNum, stream);
        auto wants = [&](const char* section) {
            return std::find(options.sections.begin(), options.sections.end(), section) != options.sections.end();
        };
        if (wants("cublaslt"))
            runCublasLtSection(data, report);
        if (wants("cublaslt_time"))
            runCublasLtTimeSection(data, report);
        if (wants("attention"))
            runAttentionSection(data, report, options.gpuNum);

        report.summarize();
        if (!options.baselinePath.empty())
            report.compareWithBaseline(options.baselinePath);
        if (!options.csvPath.empty()) {
            report.writeCsv(options.csvPath, versions);
            std::printf("\nWrote %s\n", options.csvPath.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_library_support_probe: %s\n", e.what());
        return 1;
    }
}
