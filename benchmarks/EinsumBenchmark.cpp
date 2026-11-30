// Einsum benchmark (thor_einsum_benchmark): the production einsum on a suite of equations of the kinds deep learning
// models write, against what each could run at. benchmarks/EinsumBenchmark.md has the columns and the runs.
//
// For every case and dtype (FP32, BF16, FP16):
//   - production: Einsum::stamp, its execution path, its stages and its time;
//   - TB/s of the bytes an einsum has to move (every input read once, the output written once) and TFLOP/s of the
//     selected plan's matmul FMAs (2 FLOPs each);
//   - bound_us: those bytes at the measured device copy rate or those FLOPs at the dtype's measured large-GEMM rate,
//     whichever is longer;
//   - gemm_us (a GEMM pair): one GEMM of the same batch, M, N and K on dense canonical operands; what the pair costs
//     beyond it is layout work (operand and output permutations, groups, pre-reductions);
//   - generic_us: the whole-equation broadcast product and reduction (stampGenericReference), when its FP32 broadcast
//     tensor is at most --max-generic-mib; production is checked against it then;
//   - best_tree_us (three and four operands): every binary contraction tree, each pair run as an einsum of its own; the
//     fastest tree and its time. Every tree is checked against production;
//   - fused_us / copy_us (unary permutations): the permutation as Expression's fused gather (the strided view times
//     one, so not a pure copy; through 1759 einsum's copies were this gather, from 1760 they are DenseCopy stages), and
//     as a direct DenseCopy (planCopyToDense / launchCopyToDense);
//   - transpose_us / transpose_stages (a permutation of the last two axes only): Expression's transpose op, whose
//     output takes the emitter's tiled shared-memory transpose, and its stages.
//
// Timing: a case stamps `sets` copies, each on inputs of its own, sets x footprint at least --cold-mib (at most
// --max-sets), so a launch does not find its inputs in L2 from the launch before. A sample runs every set `passes`
// times back to back between two events (about --sample-us of GPU time); the reported time is the median sample over
// its launch count.

#include "DeepLearning/Implementation/Tensor/StridedSpan.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "Utilities/TensorOperations/Einsum/Einsum.h"
#include "Utilities/TensorOperations/Einsum/EinsumPlanner.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ThorImplementation;

namespace {

constexpr uint64_t MiB = 1ULL << 20;

struct Options {
    int device = 0;
    std::string profile = "large";
    std::vector<std::string> families;  // empty: all
    std::vector<std::string> case_filters;  // substrings; empty: all
    std::vector<std::string> dtypes{"fp32", "bf16", "fp16"};
    int samples = 9;
    int warmup = 2;
    double sample_us = 2000.0;
    uint64_t cold_bytes = 256 * MiB;
    uint64_t max_sets = 8;
    uint64_t max_case_bytes = 6ULL << 30;  // all sets of one variant together
    double max_generic_mib = 1024.0;
    size_t max_tree_operands = 4;
    uint64_t max_tree_intermediate_bytes = 1024 * MiB;
    uint64_t max_tree_intermediate_ratio = 16;
    bool generic = true;
    bool gemm_floor = true;
    bool trees = true;
    bool verify = true;
    bool verbose_plan = false;
    std::string csv;
};

struct Case {
    std::string name;
    std::string family;
    std::string equation;
    std::vector<std::vector<uint64_t>> dims;
};

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

std::vector<std::string> splitList(const std::string& raw, char separator = ',') {
    std::vector<std::string> out;
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, separator)) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

DataType dtypeNamed(const std::string& name) {
    if (name == "fp32") return DataType::FP32;
    if (name == "bf16") return DataType::BF16;
    if (name == "fp16") return DataType::FP16;
    throw std::invalid_argument("unknown dtype " + name + " (fp32, bf16, fp16)");
}

uint64_t dtypeBytes(DataType dtype) { return dtype == DataType::FP32 ? 4 : 2; }

uint64_t product(const std::vector<uint64_t>& dims) {
    uint64_t p = 1;
    for (uint64_t d : dims) p *= d;
    return p;
}

std::string dimsText(const std::vector<std::vector<uint64_t>>& dims) {
    std::ostringstream out;
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i) out << ',';
        for (size_t j = 0; j < dims[i].size(); ++j) {
            if (j) out << 'x';
            out << dims[i][j];
        }
    }
    return out.str();
}

// ---------------------------------------------------------------------------------------------------------------------
// Equations of letters only (the suite has no ellipsis).

struct SimpleEquation {
    std::vector<std::string> inputs;
    std::string output;
    std::map<char, uint64_t> label_dims;
};

SimpleEquation parseSimple(const std::string& equation, const std::vector<std::vector<uint64_t>>& dims) {
    const size_t arrow = equation.find("->");
    if (arrow == std::string::npos) throw std::invalid_argument("benchmark equations are explicit: " + equation);
    SimpleEquation out;
    out.inputs = splitList(equation.substr(0, arrow));
    out.output = equation.substr(arrow + 2);
    if (out.inputs.size() != dims.size()) throw std::invalid_argument("operand count differs from dims: " + equation);
    for (size_t i = 0; i < out.inputs.size(); ++i) {
        if (out.inputs[i].size() != dims[i].size()) throw std::invalid_argument("rank differs from dims: " + equation);
        for (size_t a = 0; a < dims[i].size(); ++a) {
            const char label = out.inputs[i][a];
            auto [it, inserted] = out.label_dims.emplace(label, dims[i][a]);
            if (!inserted && it->second != dims[i][a]) throw std::invalid_argument("label extents differ: " + equation);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The suite. Sizes: large (default) is the size a training step sees; small divides it down to launch-bound sizes.

std::vector<Case> makeCases(bool large) {
    auto P = [large](uint64_t l, uint64_t s) { return large ? l : s; };
    std::vector<Case> c;

    // One GEMM: the four operand orders and a swapped output.
    const uint64_t g = P(4096, 512);
    c.push_back({"gemm_nn", "gemm", "mk,kn->mn", {{g, g}, {g, g}}});
    c.push_back({"gemm_tn", "gemm", "km,kn->mn", {{g, g}, {g, g}}});
    c.push_back({"gemm_nt", "gemm", "mk,nk->mn", {{g, g}, {g, g}}});
    c.push_back({"gemm_out_swap", "gemm", "mk,kn->nm", {{g, g}, {g, g}}});

    // Projections as an EinsumLayer writes them (batch, sequence, features), with their two gradients.
    const uint64_t b = P(16, 4), s = P(1024, 256), d = P(1024, 512), f = P(4096, 1024);
    c.push_back({"proj", "projection", "bsd,df->bsf", {{b, s, d}, {d, f}}});
    c.push_back({"proj_dx", "projection", "bsf,df->bsd", {{b, s, f}, {d, f}}});
    c.push_back({"proj_dw", "projection", "bsd,bsf->df", {{b, s, d}, {b, s, f}}});
    // Multi-head projections: heads split out of the weight, in the two weight layouts.
    const uint64_t h = P(16, 8), hk = P(64, 64);
    c.push_back({"heads_in_hdk", "projection", "bsd,hdk->bshk", {{b, s, d}, {h, d, hk}}});
    c.push_back({"heads_in_dhk", "projection", "bsd,dhk->bshk", {{b, s, d}, {d, h, hk}}});
    c.push_back({"heads_out_hdk", "projection", "bshk,hdk->bsd", {{b, s, h, hk}, {h, d, hk}}});
    c.push_back({"heads_out_hkd", "projection", "bshk,hkd->bsd", {{b, s, h, hk}, {h, hk, d}}});

    // Attention-shaped batched GEMMs: heads outside or interleaved with the sequence.
    const uint64_t ab = P(4, 2), ah = P(16, 8), aq = P(1024, 256), ad = 64;
    c.push_back({"attn_scores", "attention", "bhqd,bhkd->bhqk", {{ab, ah, aq, ad}, {ab, ah, aq, ad}}});
    c.push_back({"attn_values", "attention", "bhqk,bhkd->bhqd", {{ab, ah, aq, aq}, {ab, ah, aq, ad}}});
    c.push_back({"attn_scores_bqhd", "attention", "bqhd,bkhd->bhqk", {{ab, aq, ah, ad}, {ab, aq, ah, ad}}});
    c.push_back({"attn_values_bqhd", "attention", "bhqk,bkhd->bqhd", {{ab, ah, aq, aq}, {ab, aq, ah, ad}}});
    const uint64_t db = P(16, 4), dh = P(32, 8), dk = P(2048, 512), dd = 128;
    c.push_back({"decode_scores", "attention", "bhd,bhkd->bhk", {{db, dh, dd}, {db, dh, dk, dd}}});
    c.push_back({"decode_values", "attention", "bhk,bhkd->bhd", {{db, dh, dk}, {db, dh, dk, dd}}});
    const uint64_t bb = P(64, 16), bm = P(512, 128);
    c.push_back({"bmm", "attention", "bij,bjk->bik", {{bb, bm, bm}, {bb, bm, bm}}});

    // GEMMs with a degenerate side, outer and elementwise products.
    const uint64_t rb = P(262144, 4096), rd = 256;
    c.push_back({"row_dot", "degenerate", "bd,bd->b", {{rb, rd}, {rb, rd}}});
    const uint64_t hb = P(8192, 256), hh = 32, hd = 128;
    c.push_back({"row_dot_heads", "degenerate", "bhd,bhd->bh", {{hb, hh, hd}, {hb, hh, hd}}});
    const uint64_t kb = P(256, 32), ki = P(256, 128);
    c.push_back({"small_k4", "degenerate", "bik,bjk->bij", {{kb, ki, 4}, {kb, ki, 4}}});
    c.push_back({"small_k16", "degenerate", "bik,bjk->bij", {{kb, ki, 16}, {kb, ki, 16}}});
    const uint64_t mv = P(8192, 1024), mvn = P(16384, 1024);
    c.push_back({"matvec", "degenerate", "ij,j->i", {{mv, mvn}, {mvn}}});
    c.push_back({"vecmat", "degenerate", "i,ij->j", {{mv}, {mv, mvn}}});
    const uint64_t o = P(8192, 1024);
    c.push_back({"outer", "degenerate", "i,j->ij", {{o}, {o}}});
    const uint64_t ob = P(1024, 64), oi = 256;
    c.push_back({"batched_outer", "degenerate", "bi,bj->bij", {{ob, oi}, {ob, oi}}});
    const uint64_t eb = P(65536, 2048), ed = 1024;
    c.push_back({"hadamard", "degenerate", "bd,bd->bd", {{eb, ed}, {eb, ed}}});
    c.push_back({"scale_cols", "degenerate", "bd,d->bd", {{eb, ed}, {ed}}});
    c.push_back({"row_dot_k32", "degenerate", "bd,bd->b", {{P(1048576, 16384), 32}, {P(1048576, 16384), 32}}});
    c.push_back({"row_dot_k4096", "degenerate", "bd,bd->b", {{P(16384, 1024), 4096}, {P(16384, 1024), 4096}}});
    const uint64_t lb = P(64, 16), li = 256, lk = P(1024, 512), lj = P(1024, 512);
    c.push_back({"local_reduce_gemm", "degenerate", "bik,kj->bj", {{lb, li, lk}, {lk, lj}}});

    // GEMMs whose operand or output needs a permutation that moves its innermost axis (a transpose, not a row copy).
    const uint64_t yb = P(16, 4), ym = P(512, 256);
    c.push_back({"out_rotate", "layout", "bmk,bkn->nbm", {{yb, ym, ym}, {yb, ym, ym}}});
    c.push_back({"lhs_kbm", "layout", "kbm,bkn->bmn", {{ym, yb, ym}, {yb, ym, ym}}});
    c.push_back({"rhs_nbk", "layout", "bmk,nbk->bmn", {{yb, ym, ym}, {ym, yb, ym}}});

    // One operand: permutations, reductions, diagonals.
    const uint64_t t = P(8192, 1024);
    c.push_back({"transpose", "unary", "ij->ji", {{t, t}}});
    const uint64_t pb = P(16, 4), ps = P(1024, 256), ph = 16, pd = 64;
    c.push_back({"split_heads", "unary", "bshd->bhsd", {{pb, ps, ph, pd}}});
    c.push_back({"merge_heads", "unary", "bhsd->bshd", {{pb, ph, ps, pd}}});
    c.push_back({"rotate3", "unary", "abc->cab", {{P(64, 16), P(512, 128), P(1024, 256)}}});
    const uint64_t ri = P(4096, 512), rj = P(4096, 512), rbat = P(16, 4);
    c.push_back({"reduce_inner", "unary", "bij->bi", {{rbat, ri, rj}}});
    c.push_back({"reduce_middle", "unary", "bij->bj", {{rbat, ri, rj}}});
    c.push_back({"reduce_outer", "unary", "bij->ij", {{rbat, ri, rj}}});
    c.push_back({"reduce_all", "unary", "ij->", {{t, t}}});
    c.push_back({"diagonal", "unary", "ii->i", {{t, t}}});
    c.push_back({"batched_trace", "unary", "bii->b", {{P(256, 16), P(1024, 512), P(1024, 512)}}});

    // Several operands.
    const uint64_t x = P(4096, 1024), y = P(512, 128);
    c.push_back({"chain3_wide_narrow", "multi", "ab,bc,cd->ad", {{x, y}, {y, x}, {x, y}}});
    c.push_back({"chain3_narrow_wide", "multi", "ab,bc,cd->ad", {{y, x}, {x, y}, {y, x}}});
    const uint64_t bl = P(16384, 2048), bi = P(1024, 512);
    c.push_back({"bilinear", "multi", "bi,ij,bj->b", {{bl, bi}, {bi, bi}, {bl, bi}}});
    const uint64_t lab = P(4, 2), lah = 8, laq = P(2048, 512), lad = 64;
    c.push_back({"linear_attention",
                 "multi",
                 "bhqd,bhkd,bhkv->bhqv",
                 {{lab, lah, laq, lad}, {lab, lah, laq, lad}, {lab, lah, laq, lad}}});
    const uint64_t cw = P(2048, 512), cn = P(256, 64);
    c.push_back({"chain4", "multi", "ab,bc,cd,de->ae", {{cw, cn}, {cn, cw}, {cw, cn}, {cn, cw}}});
    const uint64_t ta = P(512, 128), tb = 64, tc = P(256, 64), td = P(256, 64), te = P(512, 128);
    c.push_back({"tensor_network", "multi", "abc,cd,dbe->ae", {{ta, tb, tc}, {tc, td}, {td, tb, te}}});
    const uint64_t qa = P(1024, 256), qb = P(64, 32), qc = P(2048, 256), qd = P(128, 32), qe = P(1024, 256),
                   qf = P(96, 32);
    c.push_back({"chain5_mixed",
                 "multi",
                 "ab,bc,cd,de,ef->af",
                 {{qa, qb}, {qb, qc}, {qc, qd}, {qd, qe}, {qe, qf}}});
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Timing.

struct Timing {
    double us = 0.0;
    double best_us = 0.0;
};

struct EventPair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    EventPair() {
        checkCuda(cudaEventCreate(&start), "cudaEventCreate");
        checkCuda(cudaEventCreate(&stop), "cudaEventCreate");
    }
    ~EventPair() {
        if (start) (void)cudaEventDestroy(start);
        if (stop) (void)cudaEventDestroy(stop);
    }
    EventPair(const EventPair&) = delete;
    EventPair& operator=(const EventPair&) = delete;
    double elapsedUs() const {
        checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        return static_cast<double>(ms) * 1000.0;
    }
};

// runSet(i) enqueues set i on the stream.
Timing timeSets(const std::function<void(size_t)>& runSet, size_t sets, Stream& stream, const Options& options) {
    for (int w = 0; w < std::max(1, options.warmup); ++w) {
        for (size_t i = 0; i < sets; ++i) runSet(i);
    }
    stream.synchronize();

    EventPair events;
    checkCuda(cudaEventRecord(events.start, stream.getStream()), "cudaEventRecord");
    for (size_t i = 0; i < sets; ++i) runSet(i);
    checkCuda(cudaEventRecord(events.stop, stream.getStream()), "cudaEventRecord");
    const double probe_us = std::max(1.0, events.elapsedUs() / static_cast<double>(sets));
    const uint64_t passes = static_cast<uint64_t>(
        std::clamp(std::ceil(options.sample_us / (probe_us * static_cast<double>(sets))), 1.0, 1000.0));

    std::vector<double> samples;
    for (int sample = 0; sample < std::max(1, options.samples); ++sample) {
        checkCuda(cudaEventRecord(events.start, stream.getStream()), "cudaEventRecord");
        for (uint64_t p = 0; p < passes; ++p) {
            for (size_t i = 0; i < sets; ++i) runSet(i);
        }
        checkCuda(cudaEventRecord(events.stop, stream.getStream()), "cudaEventRecord");
        samples.push_back(events.elapsedUs() / static_cast<double>(passes * sets));
    }
    std::sort(samples.begin(), samples.end());
    return Timing{samples[samples.size() / 2], samples.front()};
}

size_t setCount(uint64_t footprint_bytes, const Options& options) {
    footprint_bytes = std::max<uint64_t>(footprint_bytes, 1);
    uint64_t sets = (options.cold_bytes + footprint_bytes - 1) / footprint_bytes;
    sets = std::clamp<uint64_t>(sets, 1, std::max<uint64_t>(1, options.max_sets));
    while (sets > 1 && sets * footprint_bytes > options.max_case_bytes) --sets;
    return static_cast<size_t>(sets);
}

// A variant's sets: production's, so its inputs are as cold, unless its own temporaries (the generic broadcast, a
// tree's intermediates) put that many sets over --max-case-mib.
size_t variantSetCount(size_t production_sets, uint64_t variant_bytes, const Options& options) {
    size_t sets = production_sets;
    while (sets > 1 && static_cast<uint64_t>(sets) * variant_bytes > options.max_case_bytes) --sets;
    return sets;
}

// The device copy rate in bytes per second, counting the read and the write: cudaMemcpyAsync of 512 MiB, device to
// device, median of 9.
double measureCopyBytesPerSecond(Stream& stream) {
    const uint64_t bytes = 512 * MiB;
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    Tensor a(gpu, TensorDescriptor(DataType::UINT8, {bytes}));
    Tensor b(gpu, TensorDescriptor(DataType::UINT8, {bytes}));
    auto copy = [&]() {
        checkCuda(cudaMemcpyAsync(b.getMemPtr<uint8_t>(), a.getMemPtr<uint8_t>(), bytes, cudaMemcpyDeviceToDevice,
                                  stream.getStream()),
                  "cudaMemcpyAsync");
    };
    for (int i = 0; i < 3; ++i) copy();
    stream.synchronize();
    EventPair events;
    std::vector<double> samples;
    for (int i = 0; i < 9; ++i) {
        checkCuda(cudaEventRecord(events.start, stream.getStream()), "cudaEventRecord");
        copy();
        checkCuda(cudaEventRecord(events.stop, stream.getStream()), "cudaEventRecord");
        samples.push_back(events.elapsedUs());
    }
    std::sort(samples.begin(), samples.end());
    return 2.0 * static_cast<double>(bytes) / (samples[samples.size() / 2] * 1e-6);
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensors.

Tensor makeInput(const std::vector<uint64_t>& dims, DataType dtype, Stream& stream) {
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    Tensor t(gpu, TensorDescriptor(dtype, dims));
    t.fillRandom(-1.0, 1.0, stream);
    return t;
}

std::vector<Tensor> makeInputs(const std::vector<std::vector<uint64_t>>& dims, DataType dtype, Stream& stream) {
    std::vector<Tensor> out;
    out.reserve(dims.size());
    for (const auto& d : dims) out.push_back(makeInput(d, dtype, stream));
    return out;
}

uint64_t inputBytes(const std::vector<std::vector<uint64_t>>& dims, DataType dtype) {
    uint64_t total = 0;
    for (const auto& d : dims) total += product(d) * dtypeBytes(dtype);
    return total;
}

std::vector<float> toHostFloats(const Tensor& gpu, Stream& stream) {
    const TensorPlacement cpu(TensorPlacement::MemDevices::CPU);
    Tensor wide(gpu.getPlacement(), TensorDescriptor(DataType::FP32, gpu.getDimensions()));
    wide.copyFromAsync(gpu, stream);
    Tensor host(cpu, wide.getDescriptor());
    host.copyFromAsync(wide, stream);
    stream.synchronize();
    const float* p = host.getMemPtr<float>();
    return std::vector<float>(p, p + host.getTotalNumElements());
}

// The largest difference over the reference's RMS. Rounding of 16-bit intermediates, and FP32 sums in another order,
// stay well under the limit; a wrong element (a wrong tree, a wrong permutation) is about 1 or more.
double rmsScaledError(const std::vector<float>& value, const std::vector<float>& reference) {
    if (value.size() != reference.size()) return INFINITY;
    double sum_sq = 0.0;
    for (float r : reference) sum_sq += static_cast<double>(r) * r;
    const double rms = std::sqrt(sum_sq / std::max<size_t>(1, reference.size()));
    double worst = 0.0;
    for (size_t i = 0; i < value.size(); ++i) {
        const double diff = std::abs(static_cast<double>(value[i]) - reference[i]);
        if (!std::isfinite(diff)) return INFINITY;
        worst = std::max(worst, diff);
    }
    return rms > 0.0 ? worst / rms : worst;
}

double errorLimit(DataType dtype) { return dtype == DataType::FP32 ? 1e-3 : 6e-2; }

// ---------------------------------------------------------------------------------------------------------------------
// The production plan's description.

const char* pathName(EinsumExecutionPath path) {
    switch (path) {
        case EinsumExecutionPath::GENERIC: return "generic";
        case EinsumExecutionPath::GEMM: return "gemm";
        case EinsumExecutionPath::BATCHED_GEMM: return "batched_gemm";
        case EinsumExecutionPath::PAIR_PRODUCT: return "pair_product";
        case EinsumExecutionPath::EXACT_CONTRACTION: return "exact_tree";
        case EinsumExecutionPath::BEAM_CONTRACTION: return "beam_tree";
    }
    return "unknown";
}

// Stage kinds in order, runs collapsed: "FusedKernel+Matmul" or "Matmul*16".
std::string stagesText(const std::vector<std::string>& kinds) {
    std::ostringstream out;
    for (size_t i = 0; i < kinds.size();) {
        size_t j = i;
        while (j < kinds.size() && kinds[j] == kinds[i]) ++j;
        if (i) out << '+';
        out << kinds[i];
        if (j - i > 1) out << '*' << (j - i);
        i = j;
    }
    return out.str();
}

uint64_t plannedMatmulFmas(const EinsumPlan& plan) {
    if (plan.exact_contraction.has_value()) return plan.exact_contraction->cost.matmul_fma_count;
    if (plan.beam_contraction.has_value()) return plan.beam_contraction->cost.matmul_fma_count;
    if (plan.pair_contraction.has_value() && !plan.pair_contraction->physical_candidates.empty()) {
        const auto& pair = *plan.pair_contraction;
        return pair.physical_candidates.at(pair.preferred_physical_candidate).cost.matmul_fma_count;
    }
    return 0;
}

uint64_t plannedEstimatedUnits(const EinsumPlan& plan) {
    if (plan.exact_contraction.has_value()) return plan.exact_contraction->cost.estimated_execution_units;
    if (plan.beam_contraction.has_value()) return plan.beam_contraction->cost.estimated_execution_units;
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// Contraction trees over three or four operands, each pair run as an einsum of its own.

struct TreeStep {
    int lhs = -1;  // value index: operands first, then step results in order
    int rhs = -1;
    std::string equation;
    std::vector<uint64_t> output_dims;
};

struct Tree {
    std::string text;
    std::vector<TreeStep> steps;
    uint64_t peak_intermediate_elements = 0;
};

struct SubTree {
    std::string text;
    std::vector<std::pair<uint32_t, uint32_t>> merges;  // (lhs mask, rhs mask), postorder
};

std::vector<SubTree> subTrees(uint32_t mask) {
    std::vector<SubTree> out;
    if ((mask & (mask - 1)) == 0) {
        int index = 0;
        while (((mask >> index) & 1u) == 0) ++index;
        out.push_back({std::to_string(index), {}});
        return out;
    }
    const uint32_t lowest = mask & (~mask + 1);
    for (uint32_t a = (mask - 1) & mask; a != 0; a = (a - 1) & mask) {
        if ((a & lowest) == 0) continue;  // each split once: the part holding the lowest operand on the left
        const uint32_t bmask = mask & ~a;
        for (const SubTree& ta : subTrees(a)) {
            for (const SubTree& tb : subTrees(bmask)) {
                SubTree t;
                t.text = "(" + ta.text + "," + tb.text + ")";
                t.merges = ta.merges;
                t.merges.insert(t.merges.end(), tb.merges.begin(), tb.merges.end());
                t.merges.emplace_back(a, bmask);
                out.push_back(std::move(t));
            }
        }
    }
    return out;
}

std::vector<Tree> enumerateTrees(const SimpleEquation& eq) {
    const size_t n = eq.inputs.size();
    const uint32_t full = (1u << n) - 1;
    // Labels a subset keeps: those of its operands that the output or an operand outside it has.
    auto survivors = [&](uint32_t mask, const std::string& ordered_labels) {
        std::string out;
        for (char label : ordered_labels) {
            if (out.find(label) != std::string::npos) continue;
            bool keep = eq.output.find(label) != std::string::npos;
            for (size_t i = 0; i < n && !keep; ++i) {
                if (((mask >> i) & 1u) == 0 && eq.inputs[i].find(label) != std::string::npos) keep = true;
            }
            if (keep) out.push_back(label);
        }
        return out;
    };

    std::vector<Tree> trees;
    for (const SubTree& sub : subTrees(full)) {
        Tree tree;
        tree.text = sub.text;
        std::map<uint32_t, int> value_of_mask;
        std::map<int, std::string> labels_of_value;
        for (size_t i = 0; i < n; ++i) {
            value_of_mask[1u << i] = static_cast<int>(i);
            labels_of_value[static_cast<int>(i)] = eq.inputs[i];
        }
        int next_value = static_cast<int>(n);
        for (const auto& [lhs_mask, rhs_mask] : sub.merges) {
            TreeStep step;
            step.lhs = value_of_mask.at(lhs_mask);
            step.rhs = value_of_mask.at(rhs_mask);
            const std::string& lhs_labels = labels_of_value.at(step.lhs);
            const std::string& rhs_labels = labels_of_value.at(step.rhs);
            const uint32_t merged = lhs_mask | rhs_mask;
            const std::string out_labels = merged == full ? eq.output : survivors(merged, lhs_labels + rhs_labels);
            step.equation = lhs_labels + "," + rhs_labels + "->" + out_labels;
            uint64_t elements = 1;
            for (char label : out_labels) {
                step.output_dims.push_back(eq.label_dims.at(label));
                elements *= eq.label_dims.at(label);
            }
            if (merged != full) tree.peak_intermediate_elements = std::max(tree.peak_intermediate_elements, elements);
            labels_of_value[next_value] = out_labels;
            value_of_mask[merged] = next_value++;
            tree.steps.push_back(std::move(step));
        }
        trees.push_back(std::move(tree));
    }
    return trees;
}

// One stamped tree: its steps' einsums, in order, on one input set.
struct StampedTree {
    std::vector<std::shared_ptr<StampedEinsum>> steps;
    Tensor output;
};

StampedTree stampTree(const Tree& tree, const std::vector<Tensor>& inputs, Stream& stream) {
    StampedTree out;
    std::vector<Tensor> values = inputs;
    for (const TreeStep& step : tree.steps) {
        std::shared_ptr<StampedEinsum> stamped =
            Einsum(step.equation).stamp({values.at(static_cast<size_t>(step.lhs)), values.at(static_cast<size_t>(step.rhs))},
                                        stream);
        values.push_back(stamped->getOutputTensor());
        out.steps.push_back(std::move(stamped));
    }
    out.output = values.back();
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// The unary permutation as Expression's fused gather, as a direct DenseCopy, and (last two axes swapped only) as
// Expression's transpose op.

struct PermutationView {
    std::vector<uint64_t> dims;
    std::vector<uint64_t> strides;
};

// The output-order view of a one-operand permutation (no repeated label, nothing reduced), else nothing.
std::optional<PermutationView> permutationView(const SimpleEquation& eq, const std::vector<uint64_t>& input_dims) {
    if (eq.inputs.size() != 1) return std::nullopt;
    const std::string& in = eq.inputs[0];
    if (eq.output.size() != in.size() || eq.output.empty() || eq.output == in) return std::nullopt;
    std::vector<uint64_t> strides(in.size(), 1);
    for (size_t a = in.size() - 1; a > 0; --a) strides[a - 1] = strides[a] * input_dims[a];
    PermutationView view;
    for (char label : eq.output) {
        const size_t axis = in.find(label);
        if (axis == std::string::npos || in.find(label, axis + 1) != std::string::npos) return std::nullopt;
        view.dims.push_back(input_dims[axis]);
        view.strides.push_back(strides[axis]);
    }
    return view;
}

// Whether a one-operand permutation swaps the last two axes and keeps the others (Expression's transpose op).
bool swapsLastTwoAxes(const SimpleEquation& eq) {
    if (eq.inputs.size() != 1) return false;
    const std::string& in = eq.inputs[0];
    if (in.size() < 2 || eq.output.size() != in.size()) return false;
    std::string swapped = in;
    std::swap(swapped[swapped.size() - 1], swapped[swapped.size() - 2]);
    return swapped == eq.output;
}

// ---------------------------------------------------------------------------------------------------------------------

struct Row {
    std::string name, family, equation, dims, dtype, path, stages;
    size_t sets = 0;
    double us = 0.0;
    double min_mib = 0.0;
    double tbps = 0.0;
    double tflops = 0.0;
    double bound_us = 0.0;
    std::optional<double> gemm_us, generic_us, best_tree_us, fused_us, copy_us, transpose_us;
    std::string best_tree, selected_tree, transpose_stages = "-";
    uint64_t estimated_units = 0;
    size_t trees_timed = 0, trees_skipped = 0;
    std::string verified = "n/a";
};

std::string fmt(double value, int precision = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, value);
    return buf;
}

std::string fmtOpt(const std::optional<double>& value, int precision = 2) {
    return value.has_value() ? fmt(*value, precision) : std::string("-");
}

struct Peaks {
    double copy_bytes_per_second = 0.0;
    std::map<std::string, double> gemm_flops_per_second;  // by dtype name
};

// The dtype's large-GEMM rate: "mk,kn->mn" at 8192 (4096 in the small profile).
double measureGemmFlopsPerSecond(DataType dtype, bool large, Stream& stream, const Options& options) {
    const uint64_t n = large ? 8192 : 4096;
    std::vector<Tensor> inputs = makeInputs({{n, n}, {n, n}}, dtype, stream);
    std::shared_ptr<StampedEinsum> gemm = Einsum("mk,kn->mn").stamp(inputs, stream);
    const Timing t = timeSets([&](size_t) { gemm->runOn(stream); }, 1, stream, options);
    return 2.0 * static_cast<double>(n) * n * n / (t.us * 1e-6);
}

Row runCase(const Case& c, const std::string& dtype_name, const Peaks& peaks, Stream& stream, const Options& options) {
    const DataType dtype = dtypeNamed(dtype_name);
    const SimpleEquation eq = parseSimple(c.equation, c.dims);
    Row row;
    row.name = c.name;
    row.family = c.family;
    row.equation = c.equation;
    row.dims = dimsText(c.dims);
    row.dtype = dtype_name;

    std::vector<uint64_t> output_dims;
    for (char label : eq.output) output_dims.push_back(eq.label_dims.at(label));
    const uint64_t output_bytes = product(output_dims) * dtypeBytes(dtype);
    const uint64_t min_bytes = inputBytes(c.dims, dtype) + output_bytes;
    row.min_mib = static_cast<double>(min_bytes) / MiB;

    // Production.
    const size_t sets = setCount(min_bytes, options);
    row.sets = sets;
    std::vector<std::vector<Tensor>> inputs;
    std::vector<std::shared_ptr<StampedEinsum>> production;
    const Einsum einsum(c.equation);
    for (size_t i = 0; i < sets; ++i) {
        inputs.push_back(makeInputs(c.dims, dtype, stream));
        production.push_back(einsum.stamp(inputs.back(), stream));
    }
    const StampedEinsum& first = *production.front();
    const EinsumPlan& plan = first.getPlan();
    row.path = pathName(first.getExecutionPath());
    row.stages = stagesText(first.getExpressionStageKindNames());
    row.estimated_units = plannedEstimatedUnits(plan);
    if (options.verbose_plan) {
        row.selected_tree = EinsumPlanner::describeExactContraction(plan);
        if (row.selected_tree.empty()) row.selected_tree = EinsumPlanner::describeBeamContraction(plan);
    }
    const Timing prod = timeSets([&](size_t i) { production[i]->runOn(stream); }, sets, stream, options);
    row.us = prod.us;
    row.tbps = static_cast<double>(min_bytes) / (prod.us * 1e-6) / 1e12;
    const uint64_t fmas = plannedMatmulFmas(plan);
    row.tflops = 2.0 * static_cast<double>(fmas) / (prod.us * 1e-6) / 1e12;
    const double byte_bound_us = static_cast<double>(min_bytes) / peaks.copy_bytes_per_second * 1e6;
    const double flop_bound_us = fmas == 0 ? 0.0 : 2.0 * static_cast<double>(fmas) / peaks.gemm_flops_per_second.at(dtype_name) * 1e6;
    row.bound_us = std::max(byte_bound_us, flop_bound_us);

    std::optional<std::vector<float>> production_values;
    auto productionValues = [&]() -> const std::vector<float>& {
        if (!production_values.has_value()) production_values = toHostFloats(first.getOutputTensor(), stream);
        return *production_values;
    };
    std::vector<std::string> verified;

    // One GEMM of the pair's batch, M, N and K on dense canonical operands.
    if (options.gemm_floor && c.dims.size() == 2 && plan.matrix_multiply.has_value() &&
        (first.getExecutionPath() == EinsumExecutionPath::GEMM ||
         first.getExecutionPath() == EinsumExecutionPath::BATCHED_GEMM)) {
        const EinsumMatrixMultiplyPlan& mm = *plan.matrix_multiply;
        const bool batched = mm.batch_count > 1;
        const std::string floor_eq = batched ? "zmk,zkn->zmn" : "mk,kn->mn";
        std::vector<std::vector<uint64_t>> floor_dims =
            batched ? std::vector<std::vector<uint64_t>>{{mm.batch_count, mm.m, mm.k}, {mm.batch_count, mm.k, mm.n}}
                    : std::vector<std::vector<uint64_t>>{{mm.m, mm.k}, {mm.k, mm.n}};
        const uint64_t floor_bytes = inputBytes(floor_dims, dtype) + mm.batch_count * mm.m * mm.n * dtypeBytes(dtype);
        const size_t floor_sets = setCount(floor_bytes, options);
        std::vector<std::vector<Tensor>> floor_inputs;
        std::vector<std::shared_ptr<StampedEinsum>> floor;
        for (size_t i = 0; i < floor_sets; ++i) {
            floor_inputs.push_back(makeInputs(floor_dims, dtype, stream));
            floor.push_back(Einsum(floor_eq).stamp(floor_inputs.back(), stream));
        }
        row.gemm_us = timeSets([&](size_t i) { floor[i]->runOn(stream); }, floor_sets, stream, options).us;
    }

    // The whole-equation broadcast product and reduction.
    if (options.generic) {
        uint64_t iteration_elements = 1;
        for (uint64_t d : plan.iteration_dimensions) iteration_elements *= d;
        const double generic_mib = static_cast<double>(iteration_elements) * 4.0 / MiB;
        if (generic_mib <= options.max_generic_mib) {
            const uint64_t generic_bytes = min_bytes + iteration_elements * 4;
            const size_t generic_sets = variantSetCount(sets, generic_bytes, options);
            std::vector<std::shared_ptr<StampedEinsum>> generic;
            for (size_t i = 0; i < generic_sets; ++i) generic.push_back(einsum.stampGenericReference(inputs[i], stream));
            row.generic_us = timeSets([&](size_t i) { generic[i]->runOn(stream); }, generic_sets, stream, options).us;
            if (options.verify && first.getExecutionPath() != EinsumExecutionPath::GENERIC) {
                const double e = rmsScaledError(productionValues(), toHostFloats(generic[0]->getOutputTensor(), stream));
                if (!(e <= errorLimit(dtype))) {
                    throw std::runtime_error(c.name + " " + dtype_name + ": production differs from the generic reference (" +
                                             fmt(e, 4) + " of its RMS)");
                }
                verified.push_back("generic");
            }
        }
    }

    // Every contraction tree.
    if (options.trees && c.dims.size() >= 3 && c.dims.size() <= options.max_tree_operands) {
        const std::vector<Tree> trees = enumerateTrees(eq);
        double best = INFINITY;
        for (const Tree& tree : trees) {
            const uint64_t intermediate_bytes = tree.peak_intermediate_elements * dtypeBytes(dtype);
            const uint64_t tree_bytes = min_bytes + intermediate_bytes;
            // A tree whose intermediate is many times the einsum's own bytes is never the fastest; its steps would
            // also allocate several tensors of that size.
            if (intermediate_bytes > options.max_tree_intermediate_bytes ||
                intermediate_bytes > options.max_tree_intermediate_ratio * min_bytes) {
                ++row.trees_skipped;
                continue;
            }
            const size_t tree_sets = variantSetCount(sets, tree_bytes, options);
            std::vector<StampedTree> stamped;
            for (size_t i = 0; i < tree_sets; ++i) stamped.push_back(stampTree(tree, inputs[i], stream));
            const Timing t = timeSets(
                [&](size_t i) {
                    for (const auto& step : stamped[i].steps) step->runOn(stream);
                },
                tree_sets,
                stream,
                options);
            ++row.trees_timed;
            if (options.verify) {
                const double e = rmsScaledError(toHostFloats(stamped[0].output, stream), productionValues());
                if (!(e <= errorLimit(dtype))) {
                    throw std::runtime_error(c.name + " " + dtype_name + ": tree " + tree.text +
                                             " differs from production (" + fmt(e, 4) + " of its RMS)");
                }
            }
            if (t.us < best) {
                best = t.us;
                row.best_tree = tree.text;
            }
        }
        if (row.trees_timed > 0) {
            row.best_tree_us = best;
            if (options.verify) verified.push_back("trees");
        }
    }

    // A unary permutation as Expression's fused gather and as a direct DenseCopy. The gather is the view times one: a
    // same-dtype cast alone is a pure copy, which Expression runs as a DenseCopy stage since 1760 (FusedEquation.cpp's
    // denseCopySourceForFusedStage). Times one is exact in every dtype here.
    if (const std::optional<PermutationView> view = permutationView(eq, c.dims[0]); view.has_value()) {
        const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
        std::vector<Tensor> fused_outputs, copy_outputs;
        std::vector<std::shared_ptr<StampedExecutionPlan>> fused;
        std::vector<DenseCopyPlan> copies;
        std::vector<StridedSpan> copy_sources, copy_destinations;
        const Expression permuted =
            (Expression::input("x").stridedView(view->dims, view->strides) * Expression::constantScalar(1.0)).cast(dtype);
        const FusedEquation fused_equation =
            FusedEquation::compile(Expression::outputs({{"y", permuted}}).physicalOutputs(), stream.getGpuNum());
        for (size_t i = 0; i < sets; ++i) {
            fused_outputs.emplace_back(gpu, TensorDescriptor(dtype, view->dims));
            fused.push_back(std::make_shared<StampedExecutionPlan>(
                fused_equation.stamp({{"x", inputs[i][0]}}, stream, {}, {{"y", fused_outputs.back()}})));
            copy_outputs.emplace_back(gpu, TensorDescriptor(dtype, view->dims));
            copy_sources.emplace_back(inputs[i][0], 0, view->dims, view->strides);
            copy_destinations.emplace_back(copy_outputs.back());
            copies.push_back(planCopyToDense(copy_sources.back(), copy_destinations.back()));
        }
        row.fused_us = timeSets([&](size_t i) { fused[i]->runOn(stream); }, sets, stream, options).us;
        row.copy_us = timeSets([&](size_t i) { launchCopyToDense(copies[i], copy_sources[i], copy_destinations[i], stream); },
                               sets,
                               stream,
                               options)
                          .us;
        if (options.verify) {
            const std::vector<float> expected = productionValues();
            const double ef = rmsScaledError(toHostFloats(fused_outputs[0], stream), expected);
            const double ec = rmsScaledError(toHostFloats(copy_outputs[0], stream), expected);
            if (ef != 0.0 || ec != 0.0) {
                throw std::runtime_error(c.name + " " + dtype_name + ": a permutation variant differs from production");
            }
            verified.push_back("permutation");
        }

        // The last two axes swapped: Expression's transpose op, whose terminal output takes the emitter's tiled
        // (shared-memory) transpose; a strided view never reaches that path.
        std::vector<Tensor> transpose_outputs;
        std::vector<std::shared_ptr<StampedExecutionPlan>> transposes;
        if (swapsLastTwoAxes(eq)) {
            try {
                const FusedEquation transpose_equation = FusedEquation::compile(
                    Expression::outputs({{"y", Expression::input("x").transpose()}}).physicalOutputs(),
                    stream.getGpuNum());
                for (size_t i = 0; i < sets; ++i) {
                    transpose_outputs.emplace_back(gpu, TensorDescriptor(dtype, view->dims));
                    transposes.push_back(std::make_shared<StampedExecutionPlan>(transpose_equation.stamp(
                        {{"x", inputs[i][0]}}, stream, {}, {{"y", transpose_outputs.back()}})));
                }
            } catch (const std::exception& e) {
                std::cerr << c.name << " " << dtype_name << ": the transpose op did not stamp: " << e.what() << "\n";
                row.transpose_stages = "unsupported";
                transposes.clear();
            }
        }
        if (!transposes.empty()) {
            row.transpose_stages = stagesText(transposes[0]->stageKindNames());
            row.transpose_us = timeSets([&](size_t i) { transposes[i]->runOn(stream); }, sets, stream, options).us;
            if (options.verify &&
                rmsScaledError(toHostFloats(transpose_outputs[0], stream), productionValues()) != 0.0) {
                throw std::runtime_error(c.name + " " + dtype_name + ": the transpose op differs from production");
            }
        }
    }

    if (!verified.empty()) {
        row.verified.clear();
        for (size_t i = 0; i < verified.size(); ++i) row.verified += (i ? "+" : "") + verified[i];
    }
    stream.synchronize();
    return row;
}

const char* kHeader =
    "case,family,dtype,equation,dims,path,stages,sets,us,min_mib,tbps,tflops,bound_us,gemm_us,generic_us,best_tree_us,"
    "best_tree,trees_timed,trees_skipped,fused_us,copy_us,transpose_us,transpose_stages,estimated_units,verified";

// A field holding a comma (equations, dims, trees) is quoted.
std::string csvField(const std::string& value) {
    return value.find(',') == std::string::npos ? value : "\"" + value + "\"";
}

std::string csvLine(const Row& r) {
    std::ostringstream out;
    out << r.name << ',' << r.family << ',' << r.dtype << ',' << csvField(r.equation) << ',' << csvField(r.dims) << ','
        << r.path << ',' << r.stages << ',' << r.sets << ',' << fmt(r.us) << ',' << fmt(r.min_mib, 1) << ',' << fmt(r.tbps, 3) << ','
        << fmt(r.tflops, 2) << ',' << fmt(r.bound_us) << ',' << fmtOpt(r.gemm_us) << ',' << fmtOpt(r.generic_us) << ','
        << fmtOpt(r.best_tree_us) << ',' << (r.best_tree.empty() ? "-" : csvField(r.best_tree)) << ',' << r.trees_timed << ','
        << r.trees_skipped << ',' << fmtOpt(r.fused_us) << ',' << fmtOpt(r.copy_us) << ',' << fmtOpt(r.transpose_us)
        << ',' << r.transpose_stages << ',' << r.estimated_units << ',' << r.verified;
    return out.str();
}

// What the rows say against production: a faster way that exists.
void printFindings(const std::vector<Row>& rows) {
    std::cout << "\n# findings (another way at most 0.95 of production's time; a GEMM pair over 1.25 of its canonical "
                 "GEMM or bound)\n";
    bool any = false;
    for (const Row& r : rows) {
        std::vector<std::string> notes;
        if (r.generic_us && *r.generic_us <= 0.95 * r.us) {
            notes.push_back("generic " + fmt(*r.generic_us) + " us");
        }
        if (r.best_tree_us && *r.best_tree_us <= 0.95 * r.us) {
            notes.push_back("tree " + r.best_tree + " " + fmt(*r.best_tree_us) + " us");
        }
        if (r.fused_us && *r.fused_us <= 0.95 * r.us) {
            notes.push_back("fused gather " + fmt(*r.fused_us) + " us");
        }
        if (r.transpose_us && *r.transpose_us <= 0.95 * r.us) {
            notes.push_back("transpose op " + fmt(*r.transpose_us) + " us (" + r.transpose_stages + ")");
        }
        if (r.copy_us && *r.copy_us <= 0.95 * r.us) {
            notes.push_back("DenseCopy " + fmt(*r.copy_us) + " us");
        }
        // Against the canonical GEMM or the bytes' bound, whichever is longer: a pre-reduction reads more than its GEMM.
        if (r.gemm_us && r.us > 1.25 * std::max(*r.gemm_us, r.bound_us)) {
            notes.push_back("canonical GEMM " + fmt(*r.gemm_us) + " us, bound " + fmt(r.bound_us) + " us");
        }
        if (notes.empty()) continue;
        any = true;
        std::cout << r.name << ' ' << r.dtype << " (" << r.path << ", " << r.stages << ") " << fmt(r.us) << " us:";
        for (size_t i = 0; i < notes.size(); ++i) std::cout << (i ? "; " : " ") << notes[i];
        std::cout << '\n';
    }
    if (!any) std::cout << "none\n";
}

Options parseOptions(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const size_t eq = arg.find('=');
        const std::string key = arg.substr(0, eq);
        const std::string value = eq == std::string::npos ? std::string() : arg.substr(eq + 1);
        auto need = [&]() {
            if (eq == std::string::npos) throw std::invalid_argument(key + " takes a value (" + key + "=...)");
            return value;
        };
        if (key == "--device") o.device = std::stoi(need());
        else if (key == "--profile") o.profile = need();
        else if (key == "--families") o.families = splitList(need());
        else if (key == "--cases") o.case_filters = splitList(need());
        else if (key == "--dtypes") o.dtypes = splitList(need());
        else if (key == "--samples") o.samples = std::stoi(need());
        else if (key == "--warmup") o.warmup = std::stoi(need());
        else if (key == "--sample-us") o.sample_us = std::stod(need());
        else if (key == "--cold-mib") o.cold_bytes = std::stoull(need()) * MiB;
        else if (key == "--max-sets") o.max_sets = std::stoull(need());
        else if (key == "--max-case-mib") o.max_case_bytes = std::stoull(need()) * MiB;
        else if (key == "--max-generic-mib") o.max_generic_mib = std::stod(need());
        else if (key == "--max-tree-operands") o.max_tree_operands = std::stoull(need());
        else if (key == "--max-tree-intermediate-mib") o.max_tree_intermediate_bytes = std::stoull(need()) * MiB;
        else if (key == "--no-generic") o.generic = false;
        else if (key == "--no-gemm") o.gemm_floor = false;
        else if (key == "--no-trees") o.trees = false;
        else if (key == "--no-verify") o.verify = false;
        else if (key == "--verbose-plan") o.verbose_plan = true;
        else if (key == "--csv") o.csv = need();
        else if (key == "--help" || key == "-h") {
            std::cout << "thor_einsum_benchmark [--profile=large|small] [--families=gemm,projection,attention,"
                         "degenerate,unary,multi] [--cases=substr,...] [--dtypes=fp32,bf16,fp16] [--samples=N] "
                         "[--warmup=N] [--sample-us=N] [--cold-mib=N] [--max-sets=N] [--max-case-mib=N] "
                         "[--max-generic-mib=N] [--max-tree-operands=N] [--max-tree-intermediate-mib=N] [--no-generic] [--no-gemm] [--no-trees] "
                         "[--no-verify] [--verbose-plan] [--csv=path] [--device=N]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option " + arg + " (--help)");
        }
    }
    if (o.profile != "large" && o.profile != "small") throw std::invalid_argument("--profile is large or small");
    return o;
}

bool selected(const Case& c, const Options& o) {
    if (!o.families.empty() && std::find(o.families.begin(), o.families.end(), c.family) == o.families.end()) return false;
    if (o.case_filters.empty()) return true;
    for (const std::string& f : o.case_filters) {
        if (c.name.find(f) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        checkCuda(cudaSetDevice(options.device), "cudaSetDevice");
        Stream stream(options.device);
        const bool large = options.profile == "large";

        Peaks peaks;
        peaks.copy_bytes_per_second = measureCopyBytesPerSecond(stream);
        std::cout << "# device copy " << fmt(peaks.copy_bytes_per_second / 1e12, 3) << " TB/s (read + write)\n";
        for (const std::string& dtype : options.dtypes) {
            peaks.gemm_flops_per_second[dtype] = measureGemmFlopsPerSecond(dtypeNamed(dtype), large, stream, options);
            std::cout << "# " << dtype << " GEMM " << fmt(peaks.gemm_flops_per_second[dtype] / 1e12, 1)
                      << " TFLOP/s\n";
        }

        std::ofstream csv;
        if (!options.csv.empty()) {
            csv.open(options.csv);
            if (!csv) throw std::runtime_error("cannot write " + options.csv);
            csv << kHeader << '\n';
        }
        std::cout << kHeader << '\n';

        std::vector<Row> rows;
        for (const Case& c : makeCases(large)) {
            if (!selected(c, options)) continue;
            for (const std::string& dtype : options.dtypes) {
                Row row = runCase(c, dtype, peaks, stream, options);
                const std::string line = csvLine(row);
                std::cout << line << std::endl;
                if (csv) csv << line << '\n';
                if (options.verbose_plan && !row.selected_tree.empty()) std::cout << "#   " << row.selected_tree << '\n';
                rows.push_back(std::move(row));
            }
        }
        printFindings(rows);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "thor_einsum_benchmark: " << e.what() << '\n';
        return 1;
    }
}
