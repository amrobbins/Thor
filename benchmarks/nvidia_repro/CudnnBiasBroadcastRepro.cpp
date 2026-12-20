// Standalone reproducer: cuDNN scaled-dot-product attention (FP16 I/O) with an additive score bias that is broadcast
// over some of its [B, H, Sq, Skv] dimensions, forward and backward.
//
// It uses only the CUDA runtime, cuDNN and cuDNN Frontend (no Thor code), so it can be sent as is.
//
// The question it answers: for which bias configurations does cuDNN return correct attention (forward) and correct
// dQ, dK, dV and dBias (backward), and are the wrong ones inside or outside cuDNN's documented contract? The
// documented bias is FP16/BF16 with dimensions (1|B, 1|H, Sq, Skv): only batch and head broadcast. A configuration
// cuDNN accepts and then answers wrongly is a bug either way; outside the contract the fix is for cuDNN to reject it.
//
// Every combination is swept:
//   bias shape   all 16 of (1|B, 1|H, 1|Sq, 1|Skv)
//   bias dtype   FP16 (documented) or FP32 (what a framework holding the bias in the compute type sends)
//   bias layout  packed      the broadcast tensor stored densely, strides of its own (extent-1) shape
//                zero        the same storage, stride 0 on each broadcast dimension
//                dense       the bias materialized to [B, H, Sq, Skv] (the control: no broadcast at all)
//   dBias        none, like_bias (the bias's shape, FP16), dense FP16, or dense FP32 ([B, H, Sq, Skv])
// The forward is checked on O (stats are printed, not judged). The backward is given Q, K, V, dO, and the O and stats
// of a separate forward with the dense bias (checked first), so a backward error can't come from its forward.
//
// The device bias buffer is always [B, H, Sq, Skv] elements long, the bias's own values first and zeros after them,
// so a kernel that reads past the broadcast tensor reads zeros, not garbage, and the result is reproducible. For the
// first WRONG run in each group the output is fitted against references that read the bias another way:
//   none          no bias at all;
//   raw_strides   offset = sum(index * stride) with the packed strides, no broadcasting of extent-1 dimensions;
//   as_dense      the buffer read as a dense [B, H, Sq, Skv] tensor;
//   transposed    the bias with its last two dimensions swapped.
// The forward fit compares O; the backward fit compares dV (which depends only on the backward's probabilities,
// exp(score + bias - stats), with the correct stats).
//
// Verdicts: ok (within tolerance), WRONG, rejected (cuDNN refused the graph; its reason is printed).
//
// Usage: thor_cudnn_bias_broadcast_repro [--quick] [--device N] [--max-plans N] [--seeds N] [--csv FILE]
//   --quick      S = 16, one seed, two plans per graph; the default sweep is S in {16, 128}, two seeds, four plans
//
// Build on its own (no Thor):
//   g++ -std=c++20 -O3 -fopenmp CudnnBiasBroadcastRepro.cpp -I<cuda>/include -I<cudnn>/include -I<cudnn_frontend>/include
//       -L<cuda>/lib64 -L<cudnn>/lib -lcudnn -lcudart -ldl -o cudnn_bias_broadcast_repro

#include <cuda_fp16.h>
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

float roundToHalf(float x) { return __half2float(__float2half_rn(x)); }

// ------------------------------------------------------------------------------------------------------------------
// Configuration
// ------------------------------------------------------------------------------------------------------------------

constexpr int64_t kBatch = 2, kHeads = 4, kHeadDim = 64;

enum class Pass { Forward, Backward };
enum class BiasType { Half, Float };
enum class Layout { Packed, Zero, Dense };
enum class DBias { None, LikeBias, DenseHalf, DenseFloat };

const char* passName(Pass p) { return p == Pass::Forward ? "fwd" : "bwd"; }
const char* typeName(BiasType t) { return t == BiasType::Half ? "f16" : "f32"; }
const char* layoutName(Layout l) {
    switch (l) {
        case Layout::Packed:
            return "packed";
        case Layout::Zero:
            return "zero";
        case Layout::Dense:
            return "dense";
    }
    return "?";
}
const char* dbiasName(DBias d) {
    switch (d) {
        case DBias::None:
            return "none";
        case DBias::LikeBias:
            return "like_bias";
        case DBias::DenseHalf:
            return "dense_f16";
        case DBias::DenseFloat:
            return "dense_f32";
    }
    return "?";
}
size_t typeBytes(BiasType t) { return t == BiasType::Half ? 2 : 4; }
fe::DataType_t frontendType(BiasType t) { return t == BiasType::Half ? fe::DataType_t::HALF : fe::DataType_t::FLOAT; }

// Bit 3: B full, bit 2: H full, bit 1: Sq full, bit 0: Skv full (a clear bit is an extent-1, broadcast dimension).
std::vector<int64_t> biasDims(int mask, int64_t S) {
    return {mask & 8 ? kBatch : 1, mask & 4 ? kHeads : 1, mask & 2 ? S : 1, mask & 1 ? S : 1};
}
std::vector<int64_t> denseDims(int64_t S) { return {kBatch, kHeads, S, S}; }

std::string shapeName(int mask) {
    std::string s = "[";
    s += mask & 8 ? "B" : "1";
    s += ',';
    s += mask & 4 ? "H" : "1";
    s += ',';
    s += mask & 2 ? "Sq" : "1";
    s += ',';
    s += mask & 1 ? "Skv" : "1";
    return s + "]";
}

// cuDNN's documented bias: FP16/BF16, (1|B, 1|H, Sq, Skv). (A dense-layout configuration sends [B, H, Sq, Skv].)
bool documented(int mask, BiasType t) { return (mask & 3) == 3 && t == BiasType::Half; }

std::vector<int64_t> packedStrides(const std::vector<int64_t>& dims) {
    std::vector<int64_t> strides(dims.size(), 1);
    for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * dims[i + 1];
    return strides;
}

std::vector<int64_t> zeroStrides(const std::vector<int64_t>& dims) {
    std::vector<int64_t> strides = packedStrides(dims);
    for (size_t i = 0; i < dims.size(); ++i)
        if (dims[i] == 1)
            strides[i] = 0;
    return strides;
}

int64_t product(const std::vector<int64_t>& dims) {
    int64_t n = 1;
    for (int64_t d : dims)
        n *= d;
    return n;
}

struct Config;
bool documented(const Config& c);

struct Config {
    Pass pass = Pass::Forward;
    int mask = 15;
    BiasType type = BiasType::Half;
    Layout layout = Layout::Packed;
    DBias dbias = DBias::None;
    int64_t S = 16;

    std::vector<int64_t> tensorDims() const { return layout == Layout::Dense ? denseDims(S) : biasDims(mask, S); }
    std::vector<int64_t> tensorStrides() const {
        return layout == Layout::Zero ? zeroStrides(tensorDims()) : packedStrides(tensorDims());
    }
    std::vector<int64_t> dbiasDims() const { return dbias == DBias::LikeBias ? tensorDims() : denseDims(S); }
    fe::DataType_t dbiasType() const { return dbias == DBias::DenseFloat ? fe::DataType_t::FLOAT : fe::DataType_t::HALF; }
    size_t dbiasBytes() const { return dbias == DBias::DenseFloat ? 4 : 2; }
};

bool documented(const Config& c) { return documented(c.layout == Layout::Dense ? 15 : c.mask, c.type); }

// ------------------------------------------------------------------------------------------------------------------
// Inputs and CPU reference ([B, H, S, D] dense, FP64 accumulation, from the values the library reads)
// ------------------------------------------------------------------------------------------------------------------

struct Inputs {
    std::vector<float> q, k, v, dO;  // FP16-representable
    std::vector<float> bias;         // the bias's own elements (packed order of biasDims), FP16-representable
    std::vector<float> denseBias;    // materialized [B, H, Sq, Skv]
};

std::vector<float> halfValues(int64_t count, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(static_cast<size_t>(count));
    for (float& x : out)
        x = roundToHalf(dist(rng));
    return out;
}

// Element (b, h, i, j) of a bias with these dims, broadcasting extent-1 dimensions, in packed order.
int64_t broadcastIndex(const std::vector<int64_t>& dims, int64_t b, int64_t h, int64_t i, int64_t j) {
    const int64_t bb = dims[0] == 1 ? 0 : b;
    const int64_t hh = dims[1] == 1 ? 0 : h;
    const int64_t ii = dims[2] == 1 ? 0 : i;
    const int64_t jj = dims[3] == 1 ? 0 : j;
    return ((bb * dims[1] + hh) * dims[2] + ii) * dims[3] + jj;
}

Inputs makeInputs(int mask, int64_t S, uint32_t seed) {
    const int64_t qkv = kBatch * kHeads * S * kHeadDim;
    Inputs in;
    in.q = halfValues(qkv, seed * 7 + 1, -1.0f, 1.0f);
    in.k = halfValues(qkv, seed * 7 + 2, -1.0f, 1.0f);
    in.v = halfValues(qkv, seed * 7 + 3, -1.0f, 1.0f);
    in.dO = halfValues(qkv, seed * 7 + 4, -1.0f, 1.0f);
    const std::vector<int64_t> dims = biasDims(mask, S);
    // Large enough to dominate the scores (|scale * q.k| is about 0.3), so a misread bias is plain.
    in.bias = halfValues(product(dims), seed * 7 + 5 + static_cast<uint32_t>(mask) * 101, -2.0f, 2.0f);
    in.denseBias.resize(static_cast<size_t>(kBatch * kHeads * S * S));
    for (int64_t b = 0; b < kBatch; ++b)
        for (int64_t h = 0; h < kHeads; ++h)
            for (int64_t i = 0; i < S; ++i)
                for (int64_t j = 0; j < S; ++j)
                    in.denseBias[static_cast<size_t>(((b * kHeads + h) * S + i) * S + j)] = in.bias[broadcastIndex(dims, b, h, i, j)];
    return in;
}

struct ForwardReference {
    std::vector<float> o;      // [B, H, S, D]
    std::vector<double> lse;   // [B, H, S]
    std::vector<double> score; // scale * q.k, [B, H, S, S] (no bias)
};

ForwardReference forwardReference(int64_t S, const Inputs& in, const std::vector<float>& denseBias) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    ForwardReference r;
    r.o.assign(static_cast<size_t>(kBatch * kHeads * S * kHeadDim), 0.0f);
    r.lse.assign(static_cast<size_t>(kBatch * kHeads * S), 0.0);
    r.score.assign(static_cast<size_t>(kBatch * kHeads * S * S), 0.0);
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int64_t b = 0; b < kBatch; ++b) {
        for (int64_t h = 0; h < kHeads; ++h) {
            const size_t base = static_cast<size_t>((b * kHeads + h) * S);
            std::vector<double> p(static_cast<size_t>(S));
            for (int64_t i = 0; i < S; ++i) {
                double best = -1e300;
                for (int64_t j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < kHeadDim; ++d)
                        dot += static_cast<double>(in.q[(base + i) * kHeadDim + d]) * in.k[(base + j) * kHeadDim + d];
                    r.score[(base + i) * S + j] = dot * scale;
                    p[j] = dot * scale + denseBias[(base + i) * S + j];
                    best = std::max(best, p[j]);
                }
                double sum = 0.0;
                for (int64_t j = 0; j < S; ++j) {
                    p[j] = std::exp(p[j] - best);
                    sum += p[j];
                }
                r.lse[base + i] = best + std::log(sum);
                for (int64_t d = 0; d < kHeadDim; ++d) {
                    double acc = 0.0;
                    for (int64_t j = 0; j < S; ++j)
                        acc += p[j] * in.v[(base + j) * kHeadDim + d];
                    r.o[(base + i) * kHeadDim + d] = static_cast<float>(acc / sum);
                }
            }
        }
    }
    return r;
}

struct BackwardReference {
    std::vector<float> dQ, dK, dV;
    std::vector<double> dS;  // [B, H, S, S]
};

BackwardReference backwardReference(int64_t S, const Inputs& in, const std::vector<float>& denseBias, const ForwardReference& f) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    const size_t qkv = static_cast<size_t>(kBatch * kHeads * S * kHeadDim);
    BackwardReference r;
    r.dQ.assign(qkv, 0.0f);
    r.dK.assign(qkv, 0.0f);
    r.dV.assign(qkv, 0.0f);
    r.dS.assign(static_cast<size_t>(kBatch * kHeads * S * S), 0.0);
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int64_t b = 0; b < kBatch; ++b) {
        for (int64_t h = 0; h < kHeads; ++h) {
            const size_t base = static_cast<size_t>((b * kHeads + h) * S);
            std::vector<double> dq(static_cast<size_t>(S * kHeadDim), 0.0), dk(dq.size(), 0.0), dv(dq.size(), 0.0);
            for (int64_t i = 0; i < S; ++i) {
                double rowDot = 0.0;
                for (int64_t d = 0; d < kHeadDim; ++d)
                    rowDot += static_cast<double>(in.dO[(base + i) * kHeadDim + d]) * f.o[(base + i) * kHeadDim + d];
                for (int64_t j = 0; j < S; ++j) {
                    const double p = std::exp(f.score[(base + i) * S + j] + denseBias[(base + i) * S + j] - f.lse[base + i]);
                    double dP = 0.0;
                    for (int64_t d = 0; d < kHeadDim; ++d) {
                        dP += static_cast<double>(in.dO[(base + i) * kHeadDim + d]) * in.v[(base + j) * kHeadDim + d];
                        dv[j * kHeadDim + d] += p * in.dO[(base + i) * kHeadDim + d];
                    }
                    const double dS = p * (dP - rowDot);
                    r.dS[(base + i) * S + j] = dS;
                    for (int64_t d = 0; d < kHeadDim; ++d) {
                        dq[i * kHeadDim + d] += dS * scale * in.k[(base + j) * kHeadDim + d];
                        dk[j * kHeadDim + d] += dS * scale * in.q[(base + i) * kHeadDim + d];
                    }
                }
            }
            for (size_t x = 0; x < dq.size(); ++x) {
                r.dQ[base * kHeadDim + x] = static_cast<float>(dq[x]);
                r.dK[base * kHeadDim + x] = static_cast<float>(dk[x]);
                r.dV[base * kHeadDim + x] = static_cast<float>(dv[x]);
            }
        }
    }
    return r;
}

// dV of a backward whose probabilities are exp(score + bias - lse), with lse the correct forward's.
std::vector<float> dVWithBias(int64_t S, const Inputs& in, const std::vector<float>& denseBias, const ForwardReference& f) {
    std::vector<float> dV(static_cast<size_t>(kBatch * kHeads * S * kHeadDim), 0.0f);
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int64_t b = 0; b < kBatch; ++b) {
        for (int64_t h = 0; h < kHeads; ++h) {
            const size_t base = static_cast<size_t>((b * kHeads + h) * S);
            for (int64_t j = 0; j < S; ++j) {
                for (int64_t d = 0; d < kHeadDim; ++d) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < S; ++i)
                        acc += std::exp(f.score[(base + i) * S + j] + denseBias[(base + i) * S + j] - f.lse[base + i]) *
                               in.dO[(base + i) * kHeadDim + d];
                    dV[(base + j) * kHeadDim + d] = static_cast<float>(acc);
                }
            }
        }
    }
    return dV;
}

// dS reduced (summed) to dims, broadcasting extent-1 dimensions.
std::vector<float> reduceTo(const std::vector<int64_t>& dims, int64_t S, const std::vector<double>& dS) {
    std::vector<double> acc(static_cast<size_t>(product(dims)), 0.0);
    for (int64_t b = 0; b < kBatch; ++b)
        for (int64_t h = 0; h < kHeads; ++h)
            for (int64_t i = 0; i < S; ++i)
                for (int64_t j = 0; j < S; ++j)
                    acc[broadcastIndex(dims, b, h, i, j)] += dS[static_cast<size_t>(((b * kHeads + h) * S + i) * S + j)];
    return std::vector<float>(acc.begin(), acc.end());
}

// The bias as a kernel that reads it some other way would see it ([B, H, S, S]). `buffer` is the device buffer's
// contents: the bias's own elements, then zeros, [B, H, S, S] elements in all.
std::vector<float> interpretBias(const std::string& how, const Config& c, const Inputs& in, const std::vector<float>& buffer) {
    const int64_t S = c.S;
    std::vector<float> out(static_cast<size_t>(kBatch * kHeads * S * S), 0.0f);
    if (how == "none")
        return out;
    const std::vector<int64_t> dims = c.tensorDims();
    const std::vector<int64_t> strides = packedStrides(dims);
    for (int64_t b = 0; b < kBatch; ++b)
        for (int64_t h = 0; h < kHeads; ++h)
            for (int64_t i = 0; i < S; ++i)
                for (int64_t j = 0; j < S; ++j) {
                    const size_t dense = static_cast<size_t>(((b * kHeads + h) * S + i) * S + j);
                    int64_t offset = 0;
                    if (how == "raw_strides")
                        offset = b * strides[0] + h * strides[1] + i * strides[2] + j * strides[3];
                    else if (how == "as_dense")
                        offset = static_cast<int64_t>(dense);
                    else if (how == "transposed")
                        offset = c.layout == Layout::Dense ? ((b * kHeads + h) * S + j) * S + i : broadcastIndex(dims, b, h, j, i);
                    out[dense] = offset >= 0 && offset < static_cast<int64_t>(buffer.size()) ? buffer[static_cast<size_t>(offset)] : 0.0f;
                }
    (void)in;
    return out;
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

DeviceBuffer uploadHalf(const std::vector<float>& values) {
    std::vector<__half> h(values.size());
    for (size_t i = 0; i < values.size(); ++i)
        h[i] = __float2half_rn(values[i]);
    DeviceBuffer d(h.size() * sizeof(__half));
    checkCuda(cudaMemcpy(d.ptr, h.data(), d.bytes, cudaMemcpyHostToDevice), "upload half");
    return d;
}

// `values` padded with zeros to `count` elements, stored as `type`.
DeviceBuffer uploadPadded(const std::vector<float>& values, int64_t count, BiasType type) {
    DeviceBuffer d(static_cast<size_t>(count) * typeBytes(type));
    if (type == BiasType::Half) {
        std::vector<__half> h(static_cast<size_t>(count), __float2half_rn(0.0f));
        for (size_t i = 0; i < values.size(); ++i)
            h[i] = __float2half_rn(values[i]);
        checkCuda(cudaMemcpy(d.ptr, h.data(), d.bytes, cudaMemcpyHostToDevice), "upload bias");
    } else {
        std::vector<float> f(static_cast<size_t>(count), 0.0f);
        std::copy(values.begin(), values.end(), f.begin());
        checkCuda(cudaMemcpy(d.ptr, f.data(), d.bytes, cudaMemcpyHostToDevice), "upload bias");
    }
    return d;
}

std::vector<float> download(const DeviceBuffer& d, size_t count, size_t elementBytes) {
    std::vector<float> out(count);
    if (elementBytes == 2) {
        std::vector<__half> h(count);
        checkCuda(cudaMemcpy(h.data(), d.ptr, count * 2, cudaMemcpyDeviceToHost), "download half");
        for (size_t i = 0; i < count; ++i)
            out[i] = __half2float(h[i]);
    } else {
        checkCuda(cudaMemcpy(out.data(), d.ptr, count * 4, cudaMemcpyDeviceToHost), "download float");
    }
    return out;
}

// ------------------------------------------------------------------------------------------------------------------
// Graphs
// ------------------------------------------------------------------------------------------------------------------

constexpr int64_t UID_Q = 1, UID_K = 2, UID_V = 3, UID_O = 4, UID_STATS = 5, UID_BIAS = 6, UID_DO = 7;
constexpr int64_t UID_DQ = 8, UID_DK = 9, UID_DV = 10, UID_DBIAS = 11;

using TensorPtr = std::shared_ptr<fe::graph::Tensor_attributes>;

std::vector<int64_t> qkvDims(int64_t S) { return {kBatch, kHeads, S, kHeadDim}; }
std::vector<int64_t> statsDims(int64_t S) { return {kBatch, kHeads, S, 1}; }

TensorPtr makeTensor(fe::graph::Graph& g,
                     const char* name,
                     int64_t uid,
                     const std::vector<int64_t>& dims,
                     const std::vector<int64_t>& strides,
                     fe::DataType_t type) {
    return g.tensor(fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim(dims).set_stride(strides).set_data_type(type));
}

std::shared_ptr<fe::graph::Graph> newGraph() {
    auto g = std::make_shared<fe::graph::Graph>();
    g->set_io_data_type(fe::DataType_t::HALF)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);
    return g;
}

float attnScale() { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim))); }

std::shared_ptr<fe::graph::Graph> makeForwardGraph(const Config& c) {
    auto g = newGraph();
    const std::vector<int64_t> dims = qkvDims(c.S), strides = packedStrides(dims);
    auto q = makeTensor(*g, "Q", UID_Q, dims, strides, fe::DataType_t::HALF);
    auto k = makeTensor(*g, "K", UID_K, dims, strides, fe::DataType_t::HALF);
    auto v = makeTensor(*g, "V", UID_V, dims, strides, fe::DataType_t::HALF);
    auto bias = makeTensor(*g, "bias", UID_BIAS, c.tensorDims(), c.tensorStrides(), frontendType(c.type));
    auto attrs = fe::graph::SDPA_attributes().set_name("sdpa").set_generate_stats(true).set_attn_scale(attnScale());
    attrs.set_bias(bias);
    auto [o, stats] = g->sdpa(q, k, v, attrs);
    o->set_output(true).set_uid(UID_O).set_dim(dims).set_stride(strides).set_data_type(fe::DataType_t::HALF);
    stats->set_output(true)
        .set_uid(UID_STATS)
        .set_dim(statsDims(c.S))
        .set_stride(packedStrides(statsDims(c.S)))
        .set_data_type(fe::DataType_t::FLOAT);
    return g;
}

std::shared_ptr<fe::graph::Graph> makeBackwardGraph(const Config& c) {
    auto g = newGraph();
    const std::vector<int64_t> dims = qkvDims(c.S), strides = packedStrides(dims);
    auto q = makeTensor(*g, "Q", UID_Q, dims, strides, fe::DataType_t::HALF);
    auto k = makeTensor(*g, "K", UID_K, dims, strides, fe::DataType_t::HALF);
    auto v = makeTensor(*g, "V", UID_V, dims, strides, fe::DataType_t::HALF);
    auto o = makeTensor(*g, "O", UID_O, dims, strides, fe::DataType_t::HALF);
    auto dO = makeTensor(*g, "dO", UID_DO, dims, strides, fe::DataType_t::HALF);
    auto stats = makeTensor(*g, "stats", UID_STATS, statsDims(c.S), packedStrides(statsDims(c.S)), fe::DataType_t::FLOAT);
    auto bias = makeTensor(*g, "bias", UID_BIAS, c.tensorDims(), c.tensorStrides(), frontendType(c.type));
    auto attrs = fe::graph::SDPA_backward_attributes().set_name("sdpa_backward").set_attn_scale(attnScale());
    attrs.set_bias(bias);
    if (c.dbias != DBias::None)
        attrs.set_dbias(makeTensor(*g, "dBias", UID_DBIAS, c.dbiasDims(), packedStrides(c.dbiasDims()), c.dbiasType()));
    auto [dQ, dK, dV] = g->sdpa_backward(q, k, v, o, dO, stats, attrs);
    dQ->set_output(true).set_uid(UID_DQ).set_dim(dims).set_stride(strides).set_data_type(fe::DataType_t::HALF);
    dK->set_output(true).set_uid(UID_DK).set_dim(dims).set_stride(strides).set_data_type(fe::DataType_t::HALF);
    dV->set_output(true).set_uid(UID_DV).set_dim(dims).set_stride(strides).set_data_type(fe::DataType_t::HALF);
    return g;
}

std::string shortReason(std::string message) {
    for (char& ch : message)
        if (ch == '\n' || ch == ',')
            ch = ' ';
    if (message.size() > 200)
        message = message.substr(0, 200) + "...";
    return message;
}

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
    Config config;
    uint32_t seed = 0;
    int64_t planIndex = -1;
    int64_t engine = -1;
    std::string status;  // ran / rejected / plan_build_failed / exec_failed
    double errO = -1, errStats = -1, errDQ = -1, errDK = -1, errDV = -1, errDBias = -1;
    std::string verdict;
    std::string note;
};

constexpr double kTolerance = 2e-2;

class Sweep {
   public:
    explicit Sweep(const Options& options) : options(options) {
        checkCuda(cudaSetDevice(options.device), "cudaSetDevice");
        checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        checkCudnn(cudnnCreate(&handle), "cudnnCreate");
        checkCudnn(cudnnSetStream(handle, stream), "cudnnSetStream");
    }
    ~Sweep() {
        referenceForwards.clear();
        cudnnDestroy(handle);
        cudaStreamDestroy(stream);
    }

    void runGraph(const Config& c, const std::vector<uint32_t>& seeds) {
        auto g = c.pass == Pass::Forward ? makeForwardGraph(c) : makeBackwardGraph(c);
        Row base;
        base.config = c;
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
            DeviceBuffer workspace(static_cast<size_t>(std::max<int64_t>(g->get_workspace_size_plan_at_index(planIndex), 0)));
            for (uint32_t seed : seeds) {
                Row row = base;
                row.seed = seed;
                row.planIndex = planIndex;
                row.engine = engine;
                if (c.pass == Pass::Forward)
                    runForward(*g, c, row, workspace);
                else
                    runBackward(*g, c, row, workspace);
            }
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
        std::cout << "\n=== Summary by configuration (doc = inside cuDNN's documented bias contract) ===\n";
        std::cout << "pass shape            bias layout  dBias     doc | runs   ok WRONG rejected | worst error | engines | "
                     "first rejection\n";
        for (const auto& [key, s] : summary) {
            std::printf("%-4s %-16s %-4s %-6s %-9s %-3s | %4d %4d %5d %8d | %11.4g | ",
                        std::get<0>(key).c_str(),
                        std::get<1>(key).c_str(),
                        std::get<2>(key).c_str(),
                        std::get<3>(key).c_str(),
                        std::get<4>(key).c_str(),
                        s.documented ? "yes" : "no",
                        s.runs,
                        s.ok,
                        s.wrong,
                        s.rejected,
                        s.worst);
            for (int64_t e : s.engines)
                std::cout << e << ' ';
            std::cout << "| " << s.rejection << '\n';
        }

        std::cout << "\n=== Wrong answers ===\n";
        int documentedWrong = 0, undocumentedWrong = 0;
        for (const auto& [key, s] : summary) {
            if (s.wrong == 0)
                continue;
            (s.documented ? documentedWrong : undocumentedWrong) += 1;
            std::printf("  %-4s %-16s bias %-4s %-6s dBias %-9s %s: %d of %d runs WRONG, worst %.4g\n",
                        std::get<0>(key).c_str(),
                        std::get<1>(key).c_str(),
                        std::get<2>(key).c_str(),
                        std::get<3>(key).c_str(),
                        std::get<4>(key).c_str(),
                        s.documented ? "DOCUMENTED" : "undocumented",
                        s.wrong,
                        s.runs,
                        s.worst);
        }
        std::printf("Configurations with wrong answers: %d documented, %d undocumented (tolerance %.3g).\n",
                    documentedWrong,
                    undocumentedWrong,
                    kTolerance);
    }

    std::ofstream csv;

   private:
    struct Counts {
        int runs = 0, ok = 0, wrong = 0, rejected = 0;
        double worst = 0.0;
        bool documented = false;
        std::vector<int64_t> engines;
        std::string rejection;
    };
    using Key = std::tuple<std::string, std::string, std::string, std::string, std::string>;

    struct Data {
        Inputs in;
        ForwardReference fwd;
        std::optional<BackwardReference> bwd;
    };

    // Inputs and references, per (mask, S, seed).
    Data& dataFor(int mask, int64_t S, uint32_t seed, bool needBackward) {
        auto key = std::make_tuple(mask, S, seed);
        auto it = dataCache.find(key);
        if (it == dataCache.end()) {
            Data d;
            d.in = makeInputs(mask, S, seed);
            d.fwd = forwardReference(S, d.in, d.in.denseBias);
            it = dataCache.emplace(key, std::move(d)).first;
        }
        if (needBackward && !it->second.bwd.has_value())
            it->second.bwd = backwardReference(S, it->second.in, it->second.in.denseBias, it->second.fwd);
        return it->second;
    }

    // The bias's device buffer: [B, H, S, S] elements, the configuration's own elements first, zeros after.
    std::vector<float> biasBufferContents(const Config& c, const Inputs& in) const {
        std::vector<float> buffer(static_cast<size_t>(kBatch * kHeads * c.S * c.S), 0.0f);
        const std::vector<float>& own = c.layout == Layout::Dense ? in.denseBias : in.bias;
        std::copy(own.begin(), own.end(), buffer.begin());
        return buffer;
    }

    void runForward(fe::graph::Graph& g, const Config& c, Row& row, DeviceBuffer& workspace) {
        const Data& data = dataFor(c.mask, c.S, row.seed, false);
        const std::vector<float> buffer = biasBufferContents(c, data.in);
        DeviceBuffer q = uploadHalf(data.in.q), k = uploadHalf(data.in.k), v = uploadHalf(data.in.v);
        DeviceBuffer bias = uploadPadded(buffer, static_cast<int64_t>(buffer.size()), c.type);
        const size_t qkv = data.in.q.size();
        const size_t rows = static_cast<size_t>(kBatch * kHeads * c.S);
        DeviceBuffer o(qkv * 2), stats(rows * 4);
        checkCuda(cudaMemset(o.ptr, 0xFF, o.bytes), "fill o");
        checkCuda(cudaMemset(stats.ptr, 0xFF, stats.bytes), "fill stats");
        std::unordered_map<int64_t, void*> pack = {
            {UID_Q, q.ptr}, {UID_K, k.ptr}, {UID_V, v.ptr}, {UID_BIAS, bias.ptr}, {UID_O, o.ptr}, {UID_STATS, stats.ptr}};
        if (!execute(g, pack, workspace, row))
            return;
        const std::vector<float> got = download(o, qkv, 2);
        const std::vector<float> gotStats = download(stats, rows, 4);
        row.status = "ran";
        row.errO = normalizedError(got, data.fwd.o);
        row.errStats = normalizedError(gotStats, std::vector<float>(data.fwd.lse.begin(), data.fwd.lse.end()));
        row.verdict = row.errO <= kTolerance ? "ok" : "WRONG";
        if (row.verdict == "WRONG" && diagnosed.insert(keyOf(c)).second) {
            std::ostringstream note;
            note << "O fit:";
            fit(note, c, data, buffer, [&](const std::vector<float>& alt) {
                return normalizedError(got, forwardReference(c.S, data.in, alt).o);
            });
            row.note = note.str();
        }
        print(row);
    }

    void runBackward(fe::graph::Graph& g, const Config& c, Row& row, DeviceBuffer& workspace) {
        const Data& data = dataFor(c.mask, c.S, row.seed, true);
        const BackwardReference& want = data.bwd.value();
        const ReferenceForward& rf = referenceForward(c, data, row.seed);
        if (!rf.ok) {
            row.status = "ref_forward_failed";
            row.verdict = "rejected";
            row.note = rf.note;
            print(row);
            return;
        }
        const std::vector<float> buffer = biasBufferContents(c, data.in);
        DeviceBuffer q = uploadHalf(data.in.q), k = uploadHalf(data.in.k), v = uploadHalf(data.in.v), dO = uploadHalf(data.in.dO);
        DeviceBuffer bias = uploadPadded(buffer, static_cast<int64_t>(buffer.size()), c.type);
        const size_t qkv = data.in.q.size();
        DeviceBuffer dQ(qkv * 2), dK(qkv * 2), dV(qkv * 2);
        const std::vector<int64_t> dbDims = c.dbiasDims();
        const size_t dbCount = static_cast<size_t>(product(dbDims));
        DeviceBuffer dBias(dbCount * c.dbiasBytes());
        for (DeviceBuffer* b : {&dQ, &dK, &dV, &dBias})
            checkCuda(cudaMemset(b->ptr, 0xFF, b->bytes), "fill gradients");
        std::unordered_map<int64_t, void*> pack = {{UID_Q, q.ptr},
                                                   {UID_K, k.ptr},
                                                   {UID_V, v.ptr},
                                                   {UID_O, rf.o.ptr},
                                                   {UID_STATS, rf.stats.ptr},
                                                   {UID_DO, dO.ptr},
                                                   {UID_BIAS, bias.ptr},
                                                   {UID_DQ, dQ.ptr},
                                                   {UID_DK, dK.ptr},
                                                   {UID_DV, dV.ptr}};
        if (c.dbias != DBias::None)
            pack[UID_DBIAS] = dBias.ptr;
        if (!execute(g, pack, workspace, row))
            return;
        const std::vector<float> gotDV = download(dV, qkv, 2);
        row.status = "ran";
        row.errDQ = normalizedError(download(dQ, qkv, 2), want.dQ);
        row.errDK = normalizedError(download(dK, qkv, 2), want.dK);
        row.errDV = normalizedError(gotDV, want.dV);
        double worst = std::max({row.errDQ, row.errDK, row.errDV});
        if (c.dbias != DBias::None) {
            row.errDBias = normalizedError(download(dBias, dbCount, c.dbiasBytes()), reduceTo(dbDims, c.S, want.dS));
            worst = std::max(worst, row.errDBias);
        }
        row.verdict = worst <= kTolerance ? "ok" : "WRONG";
        if (row.verdict == "WRONG" && row.errDV > kTolerance && diagnosed.insert(keyOf(c)).second) {
            std::ostringstream note;
            note << "dV fit:";
            fit(note, c, data, buffer, [&](const std::vector<float>& alt) {
                return normalizedError(gotDV, dVWithBias(c.S, data.in, alt, data.fwd));
            });
            row.note = note.str();
        }
        print(row);
    }

    template <typename ErrorOf>
    void fit(std::ostringstream& note, const Config& c, const Data& data, const std::vector<float>& buffer, ErrorOf errorOf) {
        double best = 1e300;
        std::string bestName = "correct";
        {
            const double e = errorOf(data.in.denseBias);
            note << " correct=" << e;
            best = e;
        }
        for (const char* how : {"none", "raw_strides", "as_dense", "transposed"}) {
            const double e = errorOf(interpretBias(how, c, data.in, buffer));
            note << ' ' << how << '=' << e;
            if (e < best) {
                best = e;
                bestName = how;
            }
        }
        note << " -> closest " << bestName;
    }

    bool execute(fe::graph::Graph& g, std::unordered_map<int64_t, void*>& pack, DeviceBuffer& workspace, Row& row) {
        auto status = g.execute(handle, pack, workspace.ptr);
        const cudaError_t syncError = cudaStreamSynchronize(stream);
        if (status.is_good() && syncError == cudaSuccess)
            return true;
        row.status = "exec_failed";
        row.verdict = "rejected";
        row.note = status.is_good() ? std::string("CUDA: ") + cudaGetErrorString(syncError) : shortReason(status.get_message());
        print(row);
        if (syncError != cudaSuccess) {
            std::fprintf(stderr, "A CUDA error during execution leaves the context unusable; stopping.\n");
            std::exit(3);
        }
        return false;
    }

    // The backward's O and stats come from a forward with the bias materialized to [B, H, S, S] in the same dtype (the
    // documented layout), checked against the CPU reference first.
    struct ReferenceForward {
        bool ok = false;
        std::string note;
        DeviceBuffer o, stats;
    };

    const ReferenceForward& referenceForward(const Config& c, const Data& data, uint32_t seed) {
        auto key = std::make_tuple(c.mask, c.S, seed, static_cast<int>(c.type));
        auto it = referenceForwards.find(key);
        if (it != referenceForwards.end())
            return *it->second;
        auto rf = std::make_unique<ReferenceForward>();
        Config dense = c;
        dense.pass = Pass::Forward;
        dense.layout = Layout::Dense;
        dense.dbias = DBias::None;
        auto& graph = referenceGraph(dense);
        if (!graph.g) {
            rf->note = "reference forward: " + graph.failure;
        } else {
            DeviceBuffer q = uploadHalf(data.in.q), k = uploadHalf(data.in.k), v = uploadHalf(data.in.v);
            DeviceBuffer bias = uploadPadded(data.in.denseBias, static_cast<int64_t>(data.in.denseBias.size()), c.type);
            const size_t qkv = data.in.q.size();
            const size_t rows = static_cast<size_t>(kBatch * kHeads * c.S);
            rf->o = DeviceBuffer(qkv * 2);
            rf->stats = DeviceBuffer(rows * 4);
            std::unordered_map<int64_t, void*> pack = {
                {UID_Q, q.ptr}, {UID_K, k.ptr}, {UID_V, v.ptr}, {UID_BIAS, bias.ptr}, {UID_O, rf->o.ptr}, {UID_STATS, rf->stats.ptr}};
            auto status = graph.g->execute(handle, pack, graph.workspace.ptr);
            checkCuda(cudaStreamSynchronize(stream), "reference forward");
            if (!status.is_good()) {
                rf->note = "reference forward execute: " + shortReason(status.get_message());
            } else {
                const double errO = normalizedError(download(rf->o, qkv, 2), data.fwd.o);
                const double errStats =
                    normalizedError(download(rf->stats, rows, 4), std::vector<float>(data.fwd.lse.begin(), data.fwd.lse.end()));
                rf->ok = errO <= kTolerance;
                std::ostringstream note;
                note << "reference forward (dense bias): O error " << errO << ", stats error " << errStats;
                rf->note = note.str();
            }
        }
        return *referenceForwards.emplace(key, std::move(rf)).first->second;
    }

    struct BuiltGraph {
        std::shared_ptr<fe::graph::Graph> g;
        DeviceBuffer workspace;
        std::string failure;
    };

    BuiltGraph& referenceGraph(const Config& dense) {
        auto key = std::make_tuple(dense.S, static_cast<int>(dense.type));
        auto it = referenceGraphs.find(key);
        if (it != referenceGraphs.end())
            return it->second;
        BuiltGraph built;
        auto g = makeForwardGraph(dense);
        std::string failure;
        if (auto s = g->validate(); !s.is_good())
            failure = "validate: " + shortReason(s.get_message());
        else if (auto s2 = g->build_operation_graph(handle); !s2.is_good())
            failure = "build_operation_graph: " + shortReason(s2.get_message());
        else if (auto s3 = g->create_execution_plans({fe::HeurMode_t::A}); !s3.is_good())
            failure = "create_execution_plans: " + shortReason(s3.get_message());
        else {
            failure = "no plan built";
            for (int64_t i = 0; i < g->get_execution_plan_count(); ++i) {
                if (g->build_plan_at_index(handle, i).is_good()) {
                    built.g = g;
                    built.workspace = DeviceBuffer(static_cast<size_t>(std::max<int64_t>(g->get_workspace_size_plan_at_index(i), 0)));
                    failure.clear();
                    break;
                }
            }
        }
        built.failure = failure;
        return referenceGraphs.emplace(key, std::move(built)).first->second;
    }

    Key keyOf(const Config& c) const {
        return Key{passName(c.pass), shapeName(c.mask), typeName(c.type), layoutName(c.layout), c.pass == Pass::Forward ? "-" : dbiasName(c.dbias)};
    }

    void print(const Row& r) {
        const Config& c = r.config;
        char line[1024];
        std::snprintf(line,
                      sizeof(line),
                      "%-3s %-16s bias=%-3s %-6s dBias=%-9s S%-4ld seed=%u plan=%ld engine=%ld %-17s o=%-9.3g stats=%-9.3g "
                      "dQ=%-9.3g dK=%-9.3g dV=%-9.3g dBias=%-9.3g %s",
                      passName(c.pass),
                      shapeName(c.mask).c_str(),
                      typeName(c.type),
                      layoutName(c.layout),
                      c.pass == Pass::Forward ? "-" : dbiasName(c.dbias),
                      static_cast<long>(c.S),
                      r.seed,
                      static_cast<long>(r.planIndex),
                      static_cast<long>(r.engine),
                      r.status.c_str(),
                      r.errO,
                      r.errStats,
                      r.errDQ,
                      r.errDK,
                      r.errDV,
                      r.errDBias,
                      r.verdict.c_str());
        std::cout << line;
        if (!r.note.empty())
            std::cout << "  [" << r.note << ']';
        std::cout << std::endl;
        if (csv.is_open())
            csv << passName(c.pass) << ',' << shapeName(c.mask) << ',' << typeName(c.type) << ',' << layoutName(c.layout) << ','
                << (c.pass == Pass::Forward ? "-" : dbiasName(c.dbias)) << ',' << (documented(c) ? 1 : 0) << ',' << c.S
                << ',' << r.seed << ',' << r.planIndex << ',' << r.engine << ',' << r.status << ',' << r.errO << ',' << r.errStats
                << ',' << r.errDQ << ',' << r.errDK << ',' << r.errDV << ',' << r.errDBias << ',' << r.verdict << ',' << r.note
                << '\n';

        Counts& s = summary[keyOf(c)];
        s.documented = documented(c);
        ++s.runs;
        if (r.verdict == "ok")
            ++s.ok;
        else if (r.verdict == "WRONG")
            ++s.wrong;
        else {
            ++s.rejected;
            if (s.rejection.empty())
                s.rejection = r.note;
        }
        if (r.status == "ran")
            s.worst = std::max({s.worst, r.errO, r.errDQ, r.errDK, r.errDV, r.errDBias});
        if (r.engine >= 0 && std::find(s.engines.begin(), s.engines.end(), r.engine) == s.engines.end())
            s.engines.push_back(r.engine);
    }

    Options options;
    cudaStream_t stream = nullptr;
    cudnnHandle_t handle = nullptr;
    std::map<std::tuple<int, int64_t, uint32_t>, Data> dataCache;
    std::map<std::tuple<int, int64_t, uint32_t, int>, std::unique_ptr<ReferenceForward>> referenceForwards;
    std::map<std::tuple<int64_t, int>, BuiltGraph> referenceGraphs;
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
              << "\nB=" << kBatch << " H=" << kHeads << " D=" << kHeadDim << ", FP16 I/O, FP32 compute, no mask, tolerance "
              << kTolerance << " (largest |error| over max(1, largest |reference|))\n\n";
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
    if (options.quick)
        options.maxPlans = std::min(options.maxPlans, 2);

    printVersions(options.device);
    Sweep sweep(options);
    if (!options.csv.empty()) {
        sweep.csv.open(options.csv);
        sweep.csv << "pass,shape,bias_type,layout,dbias,documented,S,seed,plan,engine,status,err_o,err_stats,err_dq,err_dk,err_dv,"
                     "err_dbias,verdict,note\n";
    }

    const std::vector<int64_t> lengths = options.quick ? std::vector<int64_t>{16} : std::vector<int64_t>{16, 128};
    std::vector<uint32_t> seeds;
    for (int i = 1; i <= std::max(1, options.quick ? 1 : options.seeds); ++i)
        seeds.push_back(static_cast<uint32_t>(i));

    for (int64_t S : lengths) {
        for (int mask = 15; mask >= 0; --mask) {
            for (BiasType type : {BiasType::Half, BiasType::Float}) {
                // A full-shape bias has no broadcast dimension: its zero-stride and dense layouts are the packed one.
                const std::vector<Layout> layouts =
                    mask == 15 ? std::vector<Layout>{Layout::Packed} : std::vector<Layout>{Layout::Packed, Layout::Zero, Layout::Dense};
                for (Layout layout : layouts) {
                    Config c;
                    c.mask = mask;
                    c.type = type;
                    c.layout = layout;
                    c.S = S;
                    c.pass = Pass::Forward;
                    sweep.runGraph(c, seeds);
                    c.pass = Pass::Backward;
                    for (DBias dbias : {DBias::None, DBias::LikeBias, DBias::DenseHalf, DBias::DenseFloat}) {
                        // Dense bias: its own shape is the dense one.
                        if (dbias == DBias::LikeBias && (layout == Layout::Dense || mask == 15))
                            continue;
                        c.dbias = dbias;
                        sweep.runGraph(c, seeds);
                    }
                }
            }
        }
    }

    sweep.printSummary();
    return 0;
}
