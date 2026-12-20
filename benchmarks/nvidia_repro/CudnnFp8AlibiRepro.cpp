// Standalone reproducer: cuDNN scaled-dot-product attention forward, FP8 (E4M3 / E5M2) with an ALiBi mask.
//
// It uses only the CUDA runtime, cuDNN and cuDNN Frontend (no Thor code), so it can be sent as is.
//
// The question it answers: when the FP8 SDPA forward is asked for ALiBi (causal, top-left), does it return attention
// with ALiBi? Each run compares the output with two CPU references computed from the exact values the library reads:
//   - "alibi": softmax(scale * Q K^T + slope_h * (j - i), causal) V
//   - "plain": softmax(scale * Q K^T, causal) V
// and gives a verdict:
//   ok             the output matches the reference for what was asked;
//   ALIBI_IGNORED  ALiBi was asked for, and the output matches the plain reference instead;
//   WRONG          the output matches neither;
//   rejected       cuDNN refused the graph (its reason is printed); not a wrong answer.
//
// Controls in the same sweep:
//   - FP16, with and without ALiBi: checks the reference's ALiBi (slopes, sign, causal alignment) against cuDNN's;
//   - FP8 without ALiBi: the FP8 path's precision floor against the plain reference, and the size of ALiBi's effect.
// A config where the two references are closer than twice the tolerance can't tell ALiBi from none; it is marked
// "indistinct" and left out of the verdict counts.
//
// Every built plan (engine) of each graph runs on several seeds and FP8 descale factors (Q and K stored divided by the
// factor, with descale_q = descale_k = the factor, so the values attention sees are the same). The output buffer is
// filled with NaN before each run, so an unwritten output shows as non-finite.
//
// For a WRONG run, the first one in each group is also compared with references whose ALiBi term is multiplied by
// a factor (the attention scale, its inverse, descale^2, ...), to show whether ALiBi is mis-scaled.
//
// Usage: thor_cudnn_fp8_alibi_repro [--quick] [--device N] [--max-plans N] [--seeds N] [--csv FILE]
//   --quick      S in {16, 128}, H = 4, D = 64, one seed (a minute or two); the default sweep is S {16, 128, 512},
//                H {4, 8, 12}, D {64, 128}, two seeds
//   --max-plans  plans (engines) run per graph, from cuDNN's heuristic modes A and B (default 4)
//
// Build on its own (no Thor):
//   g++ -std=c++20 -O3 -fopenmp CudnnFp8AlibiRepro.cpp -I<cuda>/include -I<cudnn>/include -I<cudnn_frontend>/include
//       -L<cuda>/lib64 -L<cudnn>/lib -lcudnn -lcudart -ldl -o cudnn_fp8_alibi_repro

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <cudnn_frontend.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace fe = cudnn_frontend;

namespace {

// ------------------------------------------------------------------------------------------------------------------
// Types and conversions
// ------------------------------------------------------------------------------------------------------------------

enum class Io { FP16, E4M3, E5M2 };

const char* ioName(Io io) {
    switch (io) {
        case Io::FP16:
            return "fp16";
        case Io::E4M3:
            return "e4m3";
        case Io::E5M2:
            return "e5m2";
    }
    return "?";
}

bool isFp8(Io io) { return io != Io::FP16; }

size_t elementBytes(Io io) { return io == Io::FP16 ? 2 : 1; }

fe::DataType_t frontendType(Io io) {
    switch (io) {
        case Io::FP16:
            return fe::DataType_t::HALF;
        case Io::E4M3:
            return fe::DataType_t::FP8_E4M3;
        case Io::E5M2:
            return fe::DataType_t::FP8_E5M2;
    }
    return fe::DataType_t::HALF;
}

void storeValue(Io io, float x, uint8_t* p) {
    switch (io) {
        case Io::FP16: {
            const __half h = __float2half_rn(x);
            std::memcpy(p, &h, 2);
            return;
        }
        case Io::E4M3: {
            const __nv_fp8_e4m3 v(x);
            std::memcpy(p, &v, 1);
            return;
        }
        case Io::E5M2: {
            const __nv_fp8_e5m2 v(x);
            std::memcpy(p, &v, 1);
            return;
        }
    }
}

float loadValue(Io io, const uint8_t* p) {
    switch (io) {
        case Io::FP16: {
            __half h;
            std::memcpy(&h, p, 2);
            return __half2float(h);
        }
        case Io::E4M3: {
            __nv_fp8_e4m3 v;
            std::memcpy(&v, p, 1);
            return static_cast<float>(v);
        }
        case Io::E5M2: {
            __nv_fp8_e5m2 v;
            std::memcpy(&v, p, 1);
            return static_cast<float>(v);
        }
    }
    return 0.0f;
}

// The mask, as Thor's FP16 path asks for it (diagonal alignment top-left, right bound 0), or with the older
// set_causal_mask(true).
enum class MaskApi { Diagonal, CausalFlag };

const char* maskApiName(MaskApi m) { return m == MaskApi::Diagonal ? "diag_tl_rb0" : "causal_flag"; }

void checkCuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void checkCudnn(cudnnStatus_t s, const char* what) {
    if (s != CUDNN_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuDNN error at %s: %s\n", what, cudnnGetErrorString(s));
        std::exit(2);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Reference
// ------------------------------------------------------------------------------------------------------------------

// The ALiBi slopes of Press et al. (and cuDNN's FP16 path, which the FP16 control checks): for the largest power of two
// n <= H, 2^(-8 i / n) for i = 1..n, then 2^(-4 (2 i + 1) / n) for the remaining heads.
std::vector<double> alibiSlopes(int64_t heads) {
    const int64_t closest = int64_t{1} << static_cast<int64_t>(std::floor(std::log2(static_cast<double>(heads))));
    std::vector<double> slopes;
    const double base = std::pow(2.0, -8.0 / static_cast<double>(closest));
    for (int64_t i = 1; i <= closest; ++i)
        slopes.push_back(std::pow(base, static_cast<double>(i)));
    const double extraBase = std::pow(2.0, -4.0 / static_cast<double>(closest));
    for (int64_t i = 0; i < heads - closest; ++i)
        slopes.push_back(std::pow(extraBase, static_cast<double>(1 + 2 * i)));
    return slopes;
}

struct Shape {
    int64_t B, H, S, D;
    int64_t count() const { return B * H * S * D; }
};

// O = softmax(scale * Q K^T + alibiFactor * slope_h * (j - i)) V over j <= i (causal, top-left), [B, H, S, D] dense.
std::vector<float> referenceAttention(
    const Shape& s, const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, double scale, double alibiFactor) {
    const std::vector<double> slopes = alibiSlopes(s.H);
    std::vector<float> o(static_cast<size_t>(s.count()), 0.0f);
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int64_t b = 0; b < s.B; ++b) {
        for (int64_t h = 0; h < s.H; ++h) {
            const size_t base = static_cast<size_t>((b * s.H + h) * s.S * s.D);
            std::vector<double> scores(static_cast<size_t>(s.S));
            for (int64_t i = 0; i < s.S; ++i) {
                double best = -1e300;
                for (int64_t j = 0; j <= i; ++j) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < s.D; ++d)
                        dot += static_cast<double>(q[base + i * s.D + d]) * static_cast<double>(k[base + j * s.D + d]);
                    const double score = dot * scale + alibiFactor * slopes[h] * static_cast<double>(j - i);
                    scores[j] = score;
                    best = std::max(best, score);
                }
                double sum = 0.0;
                for (int64_t j = 0; j <= i; ++j) {
                    scores[j] = std::exp(scores[j] - best);
                    sum += scores[j];
                }
                for (int64_t d = 0; d < s.D; ++d) {
                    double acc = 0.0;
                    for (int64_t j = 0; j <= i; ++j)
                        acc += scores[j] * static_cast<double>(v[base + j * s.D + d]);
                    o[base + i * s.D + d] = static_cast<float>(acc / sum);
                }
            }
        }
    }
    return o;
}

// Largest absolute difference over max(1, largest |want|); 1e30 for a non-finite output.
double normalizedError(const std::vector<float>& got, const std::vector<float>& want) {
    double scale = 1.0;
    for (float w : want)
        scale = std::max(scale, static_cast<double>(std::fabs(w)));
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i]))
            return 1e30;
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i])));
    }
    return worst / scale;
}

// ------------------------------------------------------------------------------------------------------------------
// Inputs
// ------------------------------------------------------------------------------------------------------------------

// One tensor as stored (bytes) and as the library reads it (stored value times its descale).
struct Stored {
    std::vector<uint8_t> bytes;
    std::vector<float> seen;
};

Stored makeInput(Io io, int64_t count, uint32_t seed, double descale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Stored out;
    out.bytes.resize(static_cast<size_t>(count) * elementBytes(io));
    out.seen.resize(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        const float value = dist(rng);
        uint8_t* p = out.bytes.data() + static_cast<size_t>(i) * elementBytes(io);
        storeValue(io, static_cast<float>(value / descale), p);
        out.seen[static_cast<size_t>(i)] = static_cast<float>(loadValue(io, p) * descale);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------------------------
// Graph
// ------------------------------------------------------------------------------------------------------------------

constexpr int64_t UID_Q = 1, UID_K = 2, UID_V = 3, UID_O = 4;
constexpr int64_t UID_DESCALE_Q = 10, UID_DESCALE_K = 11, UID_DESCALE_V = 12, UID_DESCALE_S = 13;
constexpr int64_t UID_SCALE_S = 14, UID_SCALE_O = 15, UID_AMAX_S = 16, UID_AMAX_O = 17;

struct GraphConfig {
    Io io;
    MaskApi mask;
    bool alibi;
    Shape shape;
    double attnScale() const { return 1.0 / std::sqrt(static_cast<double>(shape.D)); }
};

std::vector<int64_t> denseStrides(const Shape& s) { return {s.H * s.S * s.D, s.S * s.D, s.D, 1}; }

std::shared_ptr<fe::graph::Tensor_attributes> scalarTensor(fe::graph::Graph& g, const char* name, int64_t uid) {
    return g.tensor(fe::graph::Tensor_attributes()
                        .set_name(name)
                        .set_uid(uid)
                        .set_dim({1, 1, 1, 1})
                        .set_stride({1, 1, 1, 1})
                        .set_data_type(fe::DataType_t::FLOAT));
}

std::shared_ptr<fe::graph::Graph> makeGraph(const GraphConfig& c) {
    auto g = std::make_shared<fe::graph::Graph>();
    g->set_io_data_type(frontendType(c.io))
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);
    const std::vector<int64_t> dims = {c.shape.B, c.shape.H, c.shape.S, c.shape.D};
    const std::vector<int64_t> strides = denseStrides(c.shape);
    auto io = [&](const char* name, int64_t uid) {
        return g->tensor(
            fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim(dims).set_stride(strides).set_data_type(frontendType(c.io)));
    };
    auto q = io("Q", UID_Q);
    auto k = io("K", UID_K);
    auto v = io("V", UID_V);

    auto attrs = fe::graph::SDPA_attributes().set_name("sdpa").set_generate_stats(false).set_attn_scale(static_cast<float>(c.attnScale()));
    if (c.mask == MaskApi::Diagonal)
        attrs.set_diagonal_alignment(fe::DiagonalAlignment_t::TOP_LEFT).set_diagonal_band_right_bound(0);
    else
        attrs.set_causal_mask(true);
    if (c.alibi)
        attrs.set_alibi_mask(true);

    std::shared_ptr<fe::graph::Tensor_attributes> o;
    if (!isFp8(c.io)) {
        auto [out, stats] = g->sdpa(q, k, v, attrs);
        (void)stats;
        o = out;
    } else {
        auto [out, stats, amaxS, amaxO] = g->sdpa_fp8(q,
                                                      k,
                                                      v,
                                                      scalarTensor(*g, "descale_q", UID_DESCALE_Q),
                                                      scalarTensor(*g, "descale_k", UID_DESCALE_K),
                                                      scalarTensor(*g, "descale_v", UID_DESCALE_V),
                                                      scalarTensor(*g, "descale_s", UID_DESCALE_S),
                                                      scalarTensor(*g, "scale_s", UID_SCALE_S),
                                                      scalarTensor(*g, "scale_o", UID_SCALE_O),
                                                      attrs);
        (void)stats;
        o = out;
        amaxS->set_output(true).set_uid(UID_AMAX_S).set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1}).set_data_type(fe::DataType_t::FLOAT);
        amaxO->set_output(true).set_uid(UID_AMAX_O).set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1}).set_data_type(fe::DataType_t::FLOAT);
    }
    o->set_output(true).set_uid(UID_O).set_dim(dims).set_stride(strides).set_data_type(frontendType(c.io));
    return g;
}

// ------------------------------------------------------------------------------------------------------------------
// Device buffers
// ------------------------------------------------------------------------------------------------------------------

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) : bytes(n) { checkCuda(cudaMalloc(&ptr, std::max<size_t>(n, 1)), "cudaMalloc"); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), bytes(other.bytes) { other.ptr = nullptr; }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        std::swap(ptr, other.ptr);
        std::swap(bytes, other.bytes);
        return *this;
    }
    ~DeviceBuffer() {
        if (ptr)
            cudaFree(ptr);
    }
};

// ------------------------------------------------------------------------------------------------------------------
// Sweep
// ------------------------------------------------------------------------------------------------------------------

struct Options {
    bool quick = false;
    int device = 0;
    int maxPlans = 4;
    int seeds = 2;
    std::string csv;
};

struct Row {
    std::string io, mask;
    bool alibi = false;
    Shape shape{};
    uint32_t seed = 0;
    double descale = 1.0;
    int64_t planIndex = -1;
    int64_t engine = -1;
    std::string status;  // ran / rejected / plan_build_failed / exec_failed
    double errAlibi = -1.0, errPlain = -1.0, refGap = -1.0;
    std::string verdict;
    std::string note;
};

double toleranceFor(Io io) { return isFp8(io) ? 0.2 : 2e-2; }

std::string verdictFor(const GraphConfig& c, double errAlibi, double errPlain, double refGap) {
    const double tol = toleranceFor(c.io);
    if (refGap <= 2.0 * tol)
        return "indistinct";
    const bool matchesAlibi = errAlibi <= tol;
    const bool matchesPlain = errPlain <= tol;
    if (c.alibi) {
        if (matchesAlibi)
            return "ok";
        return matchesPlain ? "ALIBI_IGNORED" : "WRONG";
    }
    if (matchesPlain)
        return "ok";
    return matchesAlibi ? "ALIBI_APPLIED_UNASKED" : "WRONG";
}

std::string shortReason(std::string message) {
    for (char& ch : message)
        if (ch == '\n' || ch == ',')
            ch = ' ';
    if (message.size() > 200)
        message = message.substr(0, 200) + "...";
    return message;
}

class Sweep {
   public:
    explicit Sweep(const Options& options) : options(options) {
        checkCuda(cudaSetDevice(options.device), "cudaSetDevice");
        checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        checkCudnn(cudnnCreate(&handle), "cudnnCreate");
        checkCudnn(cudnnSetStream(handle, stream), "cudnnSetStream");
    }
    ~Sweep() {
        cudnnDestroy(handle);
        cudaStreamDestroy(stream);
    }

    void runGraph(const GraphConfig& c, const std::vector<uint32_t>& seeds, const std::vector<double>& descales) {
        auto g = makeGraph(c);
        Row base;
        base.io = ioName(c.io);
        base.mask = maskApiName(c.mask);
        base.alibi = c.alibi;
        base.shape = c.shape;

        // error_t::get_message() is not const in cuDNN Frontend 1.34, so the status is taken by value.
        auto reject = [&](const std::string& what, fe::error_t status) {
            Row row = base;
            row.status = "rejected";
            row.verdict = "rejected";
            row.note = what + ": " + shortReason(status.get_message());
            print(row);
        };
        if (auto s = g->validate(); !s.is_good())
            return reject("validate", s);
        if (auto s = g->build_operation_graph(handle); !s.is_good())
            return reject("build_operation_graph", s);
        if (auto s = g->create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::B}); !s.is_good())
            return reject("create_execution_plans", s);

        const int64_t planCount = g->get_execution_plan_count();
        int built = 0;
        std::string lastFailure;
        std::vector<int64_t> enginesSeen;
        for (int64_t planIndex = 0; planIndex < planCount && built < options.maxPlans; ++planIndex) {
            int64_t engine = -1;
            std::unordered_map<fe::KnobType_t, int64_t> knobs;
            (void)g->get_engine_and_knobs_at_index(planIndex, engine, knobs);
            // build_plan_at_index also makes this plan the one execute() runs.
            if (auto s = g->build_plan_at_index(handle, planIndex); !s.is_good()) {
                lastFailure = s.get_message();
                continue;
            }
            ++built;
            const int64_t workspaceBytes = g->get_workspace_size_plan_at_index(planIndex);
            DeviceBuffer workspace(static_cast<size_t>(std::max<int64_t>(workspaceBytes, 0)));
            for (uint32_t seed : seeds)
                for (double descale : (isFp8(c.io) ? descales : std::vector<double>{1.0}))
                    runData(*g, c, base, planIndex, engine, workspace, seed, descale);
        }
        if (built == 0) {
            Row row = base;
            row.status = "plan_build_failed";
            row.verdict = "rejected";
            row.note = "no plan of " + std::to_string(planCount) + " built: " + shortReason(lastFailure);
            print(row);
        }
    }

    void printSummary() const {
        std::cout << "\n=== Summary (runs by verdict; 'indistinct' runs are those where ALiBi's effect is under twice the "
                     "tolerance) ===\n";
        std::cout << "io    mask         alibi descale | runs   ok  ALIBI_IGNORED  WRONG  ALIBI_APPLIED_UNASKED  indistinct  "
                     "rejected | engines\n";
        for (const auto& [key, s] : summary) {
            const auto& [io, mask, alibi, descale] = key;
            char line[512];
            std::snprintf(line,
                          sizeof(line),
                          "%-5s %-12s %-5s %7.2f | %4d %4d %14d %6d %22d %11d %9d | ",
                          io.c_str(),
                          mask.c_str(),
                          alibi ? "on" : "off",
                          descale,
                          s.runs,
                          s.ok,
                          s.ignored,
                          s.wrong,
                          s.unasked,
                          s.indistinct,
                          s.rejected);
            std::cout << line;
            for (int64_t e : s.engines)
                std::cout << e << ' ';
            std::cout << '\n';
        }
        std::cout << "\nWorst error against the ALiBi reference when ALiBi was asked for, and against the plain reference "
                     "when it was not:\n";
        for (const auto& [key, s] : summary) {
            const auto& [io, mask, alibi, descale] = key;
            std::printf("  %-5s %-12s alibi=%-3s descale=%.2f: %.4g (tolerance %.3g)\n",
                        io.c_str(),
                        mask.c_str(),
                        alibi ? "on" : "off",
                        descale,
                        s.worstAskedError,
                        s.tolerance);
        }
    }

    std::ofstream csv;

   private:
    struct Counts {
        int runs = 0, ok = 0, ignored = 0, wrong = 0, unasked = 0, indistinct = 0, rejected = 0;
        double worstAskedError = 0.0;
        double tolerance = 0.0;
        std::vector<int64_t> engines;
    };
    using Key = std::tuple<std::string, std::string, bool, double>;

    // References are cached per inputs: (io, shape, seed, descale, alibi factor).
    struct Inputs {
        Stored q, k, v;
    };

    const Inputs& inputsFor(Io io, const Shape& s, uint32_t seed, double descale) {
        auto key = std::make_tuple(static_cast<int>(io), s.B, s.H, s.S, s.D, seed, descale);
        auto it = inputCache.find(key);
        if (it != inputCache.end())
            return it->second;
        Inputs in;
        in.q = makeInput(io, s.count(), seed * 3 + 1, descale);
        in.k = makeInput(io, s.count(), seed * 3 + 2, descale);
        in.v = makeInput(io, s.count(), seed * 3 + 3, 1.0);
        return inputCache.emplace(key, std::move(in)).first->second;
    }

    const std::vector<float>& referenceFor(Io io, const Shape& s, uint32_t seed, double descale, double alibiFactor) {
        auto key = std::make_tuple(static_cast<int>(io), s.B, s.H, s.S, s.D, seed, descale, alibiFactor);
        auto it = referenceCache.find(key);
        if (it != referenceCache.end())
            return it->second;
        const Inputs& in = inputsFor(io, s, seed, descale);
        const double scale = 1.0 / std::sqrt(static_cast<double>(s.D));
        return referenceCache.emplace(key, referenceAttention(s, in.q.seen, in.k.seen, in.v.seen, scale, alibiFactor)).first->second;
    }

    void runData(fe::graph::Graph& g,
                 const GraphConfig& c,
                 const Row& base,
                 int64_t planIndex,
                 int64_t engine,
                 DeviceBuffer& workspace,
                 uint32_t seed,
                 double descale) {
        const Shape& s = c.shape;
        const Inputs& in = inputsFor(c.io, s, seed, descale);
        const size_t bytes = static_cast<size_t>(s.count()) * elementBytes(c.io);
        DeviceBuffer dq(bytes), dk(bytes), dv(bytes), dout(bytes);
        checkCuda(cudaMemcpy(dq.ptr, in.q.bytes.data(), bytes, cudaMemcpyHostToDevice), "upload q");
        checkCuda(cudaMemcpy(dk.ptr, in.k.bytes.data(), bytes, cudaMemcpyHostToDevice), "upload k");
        checkCuda(cudaMemcpy(dv.ptr, in.v.bytes.data(), bytes, cudaMemcpyHostToDevice), "upload v");
        // NaN in every one of these formats: an output element the library does not write stays non-finite.
        checkCuda(cudaMemset(dout.ptr, 0xFF, bytes), "fill output");

        std::unordered_map<int64_t, void*> pack = {{UID_Q, dq.ptr}, {UID_K, dk.ptr}, {UID_V, dv.ptr}, {UID_O, dout.ptr}};
        // descale_q, descale_k, descale_v, descale_s, scale_s, scale_o, amax_s, amax_o
        const float scalars[8] = {static_cast<float>(descale), static_cast<float>(descale), 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f};
        DeviceBuffer dscalars(sizeof(scalars));
        if (isFp8(c.io)) {
            checkCuda(cudaMemcpy(dscalars.ptr, scalars, sizeof(scalars), cudaMemcpyHostToDevice), "upload scalars");
            float* f = static_cast<float*>(dscalars.ptr);
            pack[UID_DESCALE_Q] = f + 0;
            pack[UID_DESCALE_K] = f + 1;
            pack[UID_DESCALE_V] = f + 2;
            pack[UID_DESCALE_S] = f + 3;
            pack[UID_SCALE_S] = f + 4;
            pack[UID_SCALE_O] = f + 5;
            pack[UID_AMAX_S] = f + 6;
            pack[UID_AMAX_O] = f + 7;
        }

        Row row = base;
        row.seed = seed;
        row.descale = descale;
        row.planIndex = planIndex;
        row.engine = engine;
        auto status = g.execute(handle, pack, workspace.ptr);
        const cudaError_t syncError = cudaStreamSynchronize(stream);
        if (!status.is_good() || syncError != cudaSuccess) {
            row.status = "exec_failed";
            row.verdict = "rejected";
            row.note = status.is_good() ? std::string("CUDA: ") + cudaGetErrorString(syncError) : shortReason(status.get_message());
            if (syncError != cudaSuccess) {
                print(row);
                std::fprintf(stderr, "A CUDA error during execution leaves the context unusable; stopping.\n");
                std::exit(3);
            }
            print(row);
            return;
        }
        std::vector<uint8_t> outBytes(bytes);
        checkCuda(cudaMemcpy(outBytes.data(), dout.ptr, bytes, cudaMemcpyDeviceToHost), "download o");
        std::vector<float> out(static_cast<size_t>(s.count()));
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = loadValue(c.io, outBytes.data() + i * elementBytes(c.io));

        const std::vector<float>& refAlibi = referenceFor(c.io, s, seed, descale, 1.0);
        const std::vector<float>& refPlain = referenceFor(c.io, s, seed, descale, 0.0);
        row.status = "ran";
        row.errAlibi = normalizedError(out, refAlibi);
        row.errPlain = normalizedError(out, refPlain);
        row.refGap = normalizedError(refPlain, refAlibi);
        row.verdict = verdictFor(c, row.errAlibi, row.errPlain, row.refGap);

        if (row.verdict == "WRONG") {
            const Key group{base.io, base.mask, base.alibi, descale};
            if (diagnosed.insert(group).second)
                row.note = diagnose(c, out, seed, descale);
        }
        print(row);
    }

    // Which multiple of ALiBi the output is closest to, among a few candidates for a mis-scaled ALiBi term.
    std::string diagnose(const GraphConfig& c, const std::vector<float>& out, uint32_t seed, double descale) {
        const double scale = c.attnScale();
        std::vector<std::pair<std::string, double>> factors = {
            {"0", 0.0}, {"attn_scale", scale}, {"1/attn_scale", 1.0 / scale}, {"0.5", 0.5}, {"2", 2.0}, {"-1", -1.0}};
        if (descale != 1.0) {
            factors.emplace_back("descale^2", descale * descale);
            factors.emplace_back("1/descale^2", 1.0 / (descale * descale));
            factors.emplace_back("attn_scale*descale^2", scale * descale * descale);
        }
        std::ostringstream note;
        note << "alibi factor fit:";
        double best = 1e300;
        std::string bestName;
        for (const auto& [name, factor] : factors) {
            const double e = normalizedError(out, referenceFor(c.io, c.shape, seed, descale, factor));
            note << ' ' << name << '=' << e;
            if (e < best) {
                best = e;
                bestName = name;
            }
        }
        note << " -> closest " << bestName;
        return note.str();
    }

    void print(const Row& r) {
        char line[1024];
        std::snprintf(line,
                      sizeof(line),
                      "%-5s %-12s alibi=%-3s B%ld H%-2ld S%-4ld D%-3ld seed=%u descale=%.2f plan=%ld engine=%ld %-17s "
                      "err_alibi=%-10.4g err_plain=%-10.4g ref_gap=%-8.4g %s",
                      r.io.c_str(),
                      r.mask.c_str(),
                      r.alibi ? "on" : "off",
                      static_cast<long>(r.shape.B),
                      static_cast<long>(r.shape.H),
                      static_cast<long>(r.shape.S),
                      static_cast<long>(r.shape.D),
                      r.seed,
                      r.descale,
                      static_cast<long>(r.planIndex),
                      static_cast<long>(r.engine),
                      r.status.c_str(),
                      r.errAlibi,
                      r.errPlain,
                      r.refGap,
                      r.verdict.c_str());
        std::cout << line;
        if (!r.note.empty())
            std::cout << "  [" << r.note << ']';
        std::cout << std::endl;
        if (csv.is_open())
            csv << r.io << ',' << r.mask << ',' << (r.alibi ? 1 : 0) << ',' << r.shape.B << ',' << r.shape.H << ',' << r.shape.S << ','
                << r.shape.D << ',' << r.seed << ',' << r.descale << ',' << r.planIndex << ',' << r.engine << ',' << r.status << ','
                << r.errAlibi << ',' << r.errPlain << ',' << r.refGap << ',' << r.verdict << ',' << r.note << '\n';

        Counts& s = summary[Key{r.io, r.mask, r.alibi, r.descale}];
        ++s.runs;
        s.tolerance = r.io == "fp16" ? 2e-2 : 0.2;
        if (r.verdict == "ok")
            ++s.ok;
        else if (r.verdict == "ALIBI_IGNORED")
            ++s.ignored;
        else if (r.verdict == "WRONG")
            ++s.wrong;
        else if (r.verdict == "ALIBI_APPLIED_UNASKED")
            ++s.unasked;
        else if (r.verdict == "indistinct")
            ++s.indistinct;
        else
            ++s.rejected;
        if (r.status == "ran" && r.verdict != "indistinct")
            s.worstAskedError = std::max(s.worstAskedError, r.alibi ? r.errAlibi : r.errPlain);
        if (r.engine >= 0 && std::find(s.engines.begin(), s.engines.end(), r.engine) == s.engines.end())
            s.engines.push_back(r.engine);
    }

    Options options;
    cudaStream_t stream = nullptr;
    cudnnHandle_t handle = nullptr;
    std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, uint32_t, double>, Inputs> inputCache;
    std::map<std::tuple<int, int64_t, int64_t, int64_t, int64_t, uint32_t, double, double>, std::vector<float>> referenceCache;
    std::map<Key, Counts> summary;
    std::set<Key> diagnosed;
};

void printVersions(int device) {
    cudaDeviceProp prop{};
    checkCuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    std::cout << "device " << device << ": " << prop.name << " (sm_" << prop.major << prop.minor << ")\n"
              << "CUDA runtime " << runtime << ", driver " << driver << ", cuDNN " << cudnnGetVersion()
#if defined(CUDNN_FRONTEND_VERSION)
              << ", cuDNN Frontend " << CUDNN_FRONTEND_VERSION
#endif
              << "\n\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", arg.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--quick")
            options.quick = true;
        else if (arg == "--device")
            options.device = std::stoi(next());
        else if (arg == "--max-plans")
            options.maxPlans = std::stoi(next());
        else if (arg == "--seeds")
            options.seeds = std::stoi(next());
        else if (arg == "--csv")
            options.csv = next();
        else {
            std::fprintf(stderr, "usage: %s [--quick] [--device N] [--max-plans N] [--seeds N] [--csv FILE]\n", argv[0]);
            return 1;
        }
    }

    printVersions(options.device);
    Sweep sweep(options);
    if (!options.csv.empty()) {
        sweep.csv.open(options.csv);
        sweep.csv << "io,mask,alibi,B,H,S,D,seed,descale,plan,engine,status,err_alibi,err_plain,ref_gap,verdict,note\n";
    }

    const std::vector<int64_t> lengths = options.quick ? std::vector<int64_t>{16, 128} : std::vector<int64_t>{16, 128, 512};
    // 4 and 8 are powers of two; 12 takes the slopes' second series.
    const std::vector<int64_t> heads = options.quick ? std::vector<int64_t>{4} : std::vector<int64_t>{4, 8, 12};
    const std::vector<int64_t> headDims = options.quick ? std::vector<int64_t>{64} : std::vector<int64_t>{64, 128};
    const std::vector<double> descales = {1.0, 4.0};
    std::vector<uint32_t> seeds;
    for (int i = 1; i <= std::max(1, options.quick ? 1 : options.seeds); ++i)
        seeds.push_back(static_cast<uint32_t>(i));

    for (Io io : {Io::FP16, Io::E4M3, Io::E5M2})
        for (MaskApi mask : {MaskApi::Diagonal, MaskApi::CausalFlag})
            for (bool alibi : {false, true})
                for (int64_t S : lengths)
                    for (int64_t H : heads)
                        for (int64_t D : headDims)
                            sweep.runGraph(GraphConfig{io, mask, alibi, Shape{2, H, S, D}}, seeds, descales);

    sweep.printSummary();
    return 0;
}
