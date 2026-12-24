// The packed LayerNorm backward kernels against a CPU reference in double, across dtypes, widths (rows narrower than a
// warp, one warp, several warps, chunked 1024-thread rows, column strips, widths that are not a multiple of 16 bytes),
// every configuration, grid sizes, active prefixes with poisoned inactive tails, and bit-for-bit repeats.

#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ThorImplementation;

namespace {

// The plans of this file, whose kernels stay compiled: a plan's own are there while it is, and most plans here share theirs.
void keepKernels(const PackedLayerNormBackwardPlan& plan) {
    static std::vector<std::shared_ptr<const PackedLayerNormBackwardKernels>> kept;
    kept.push_back(plan.kernels);
}
PackedLayerNormBackwardPlan layerNormPlan(DataType dtype, uint64_t rows, uint64_t hidden, int gpu, PackedLayerNormBackwardTuning tuning = {}) {
    PackedLayerNormBackwardPlan plan = planPackedLayerNormBackward(dtype, rows, hidden, gpu, tuning);
    keepKernels(plan);
    return plan;
}
PackedLayerNormBackwardPlan normPlan(DataType dtype, uint64_t samples, uint64_t rows, uint64_t hidden, int gpu, PackedLayerNormBackwardTuning tuning = {}) {
    PackedLayerNormBackwardPlan plan = planPackedNormBackward(dtype, samples, rows, hidden, gpu, tuning);
    keepKernels(plan);
    return plan;
}

bool hasCudaPlnb() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

uint32_t bytesOf(DataType t) { return t == DataType::FP32 ? 4 : 2; }
double unitRoundoff(DataType t) { return t == DataType::FP32 ? 0x1p-24 : (t == DataType::FP16 ? 0x1p-11 : 0x1p-8); }

// Values held as float, stored in the dtype's bits.
float roundTo(DataType t, float v) {
    if (t == DataType::FP16) return __half2float(__float2half_rn(v));
    if (t == DataType::BF16) return __bfloat162float(__float2bfloat16_rn(v));
    return v;
}
void storeAs(DataType t, const std::vector<float>& v, void* out) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (t == DataType::FP32) {
            static_cast<float*>(out)[i] = v[i];
        } else if (t == DataType::FP16) {
            static_cast<__half*>(out)[i] = __float2half_rn(v[i]);
        } else {
            static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(v[i]);
        }
    }
}
std::vector<float> loadAs(DataType t, const void* in, size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        if (t == DataType::FP32) {
            v[i] = static_cast<const float*>(in)[i];
        } else if (t == DataType::FP16) {
            v[i] = __half2float(static_cast<const __half*>(in)[i]);
        } else {
            v[i] = __bfloat162float(static_cast<const __nv_bfloat16*>(in)[i]);
        }
    }
    return v;
}

Tensor upload(DataType t, const std::vector<uint64_t>& dims, const std::vector<float>& v, Stream& stream) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(t, dims));
    storeAs(t, v, host.getMemPtr());
    Tensor device(TensorPlacement(TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

std::vector<uint8_t> downloadBytes(const Tensor& device, Stream& stream) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), device.getDescriptor());
    host.copyFromAsync(device, stream);
    stream.synchronize();
    const uint8_t* p = static_cast<const uint8_t*>(host.getMemPtr());
    return {p, p + host.getArraySizeInBytes()};
}

float pseudo(uint64_t seed, uint64_t i) {
    uint64_t h = (seed + 1) * 0x9E3779B97F4A7C15ULL + i * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 29;
    return static_cast<float>(h >> 40) * 0x1p-23f - 1.0f;  // [-1, 1)
}

// The CPU reference of a case at an active row count, in double: dX, each row's term scale (for dX's bound), dScale and
// dBias and the sums of their terms' magnitudes.
struct Reference {
    std::vector<double> dx;  // active rows x hidden
    std::vector<double> termScale;
    std::vector<double> dgamma, dbeta, absG, absB;
};

// A case's device inputs.
struct Inputs {
    Tensor x, dy, gamma, mean, inv;
};

struct Case {
    DataType dtype;
    uint64_t capacity, hidden;
    std::vector<float> x, dy, gamma, mean, inv;  // x, dy already rounded to the dtype; NaN past the active rows
    // Made once and kept: the tests launch one case under several tunings, schedules and workspace starts.
    mutable std::optional<Inputs> inputs;
    mutable std::map<uint64_t, Reference> references;  // by active rows
};

Case makeCase(DataType dtype, uint64_t capacity, uint64_t hidden, uint64_t active) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Case c;
    c.dtype = dtype;
    c.capacity = capacity;
    c.hidden = hidden;
    c.x.assign(capacity * hidden, nan);
    c.dy.assign(capacity * hidden, nan);
    c.gamma.assign(hidden, 0.0f);
    c.mean.assign(capacity, nan);
    c.inv.assign(capacity, nan);
    for (uint64_t j = 0; j < hidden; ++j) c.gamma[j] = 1.0f + 0.2f * pseudo(1, j);
    for (uint64_t r = 0; r < active; ++r) {
        double sum = 0.0;
        for (uint64_t j = 0; j < hidden; ++j) {
            const uint64_t i = r * hidden + j;
            c.x[i] = roundTo(dtype, 0.3f * pseudo(2, r) + (0.5f + 0.4f * pseudo(3, r)) * pseudo(4, i));
            c.dy[i] = roundTo(dtype, 0.1f * pseudo(5, i));
            sum += c.x[i];
        }
        const double mu = sum / hidden;
        double var = 0.0;
        for (uint64_t j = 0; j < hidden; ++j) var += (c.x[r * hidden + j] - mu) * (c.x[r * hidden + j] - mu);
        c.mean[r] = static_cast<float>(mu);
        c.inv[r] = static_cast<float>(1.0 / std::sqrt(var / hidden + 1.0e-5));
    }
    return c;
}

struct Outputs {
    std::vector<uint8_t> dx, dgamma, dbeta;
};

// workspaceStart: how the workspace starts: 0 as allocated, 1 initialized (claims from the first launch), 2 all zero.
// claimState: if given, the workspace's first 12 bytes after the launch.
Outputs run(const Case& c, uint64_t active, PackedLayerNormBackwardTuning tuning, Stream& stream, float dxSentinel,
            int workspaceStart = 1, std::vector<uint32_t>* claimState = nullptr) {
    const std::vector<uint64_t> dims{c.capacity, c.hidden};
    if (!c.inputs) {
        c.inputs = Inputs{upload(c.dtype, dims, c.x, stream), upload(c.dtype, dims, c.dy, stream),
                          upload(DataType::FP32, {c.hidden}, c.gamma, stream),
                          upload(DataType::FP32, {c.capacity}, c.mean, stream),
                          upload(DataType::FP32, {c.capacity}, c.inv, stream)};
    }
    Tensor x = c.inputs->x, dy = c.inputs->dy, gamma = c.inputs->gamma, mean = c.inputs->mean, inv = c.inputs->inv;
    Tensor dx = upload(c.dtype, dims, std::vector<float>(c.capacity * c.hidden, dxSentinel), stream);
    Tensor dgamma = upload(DataType::FP32, {c.hidden}, std::vector<float>(c.hidden, -123.0f), stream);
    Tensor dbeta = upload(DataType::FP32, {c.hidden}, std::vector<float>(c.hidden, -123.0f), stream);
    const PackedLayerNormBackwardPlan plan = layerNormPlan(c.dtype, c.capacity, c.hidden, 0, tuning);
    Tensor workspace(TensorPlacement(TensorPlacement::MemDevices::GPU, 0),
                     TensorDescriptor(DataType::UINT8, {plan.workspaceBytes}), 256);
    if (workspaceStart == 1) initializePackedLayerNormBackwardWorkspace(workspace, stream.getStream());
    if (workspaceStart == 2) EXPECT_EQ(cudaMemsetAsync(workspace.getMemPtr(), 0, plan.workspaceBytes, stream.getStream()), cudaSuccess);
    launchPackedLayerNormBackwardActivePrefix(
        plan, x, gamma, dy, mean, inv, dx, dgamma, dbeta, workspace, active, stream.getStream());
    if (claimState != nullptr) {
        const std::vector<uint8_t> bytes = downloadBytes(workspace, stream);
        claimState->assign(3, 0);
        std::memcpy(claimState->data(), bytes.data(), 3 * sizeof(uint32_t));
    }
    return {downloadBytes(dx, stream), downloadBytes(dgamma, stream), downloadBytes(dbeta, stream)};
}

std::string label(const Case& c, uint64_t active, PackedLayerNormBackwardTuning t) {
    return std::string(c.dtype == DataType::FP32 ? "fp32" : (c.dtype == DataType::FP16 ? "fp16" : "bf16")) + " capacity " +
           std::to_string(c.capacity) + " hidden " + std::to_string(c.hidden) + " active " + std::to_string(active) +
           " vecs " + std::to_string(t.vecs) + " chunks " + std::to_string(t.chunks) + " grid " + std::to_string(t.gridBlocks);
}

const Reference& referenceOf(const Case& c, uint64_t active) {
    if (const auto it = c.references.find(active); it != c.references.end()) return it->second;
    const uint64_t H = c.hidden;
    Reference ref;
    ref.dx.resize(active * H);
    ref.termScale.resize(active);
    ref.dgamma.assign(H, 0.0);
    ref.dbeta.assign(H, 0.0);
    ref.absG.assign(H, 0.0);
    ref.absB.assign(H, 0.0);
    for (uint64_t r = 0; r < active; ++r) {
        const double mu = c.mean[r], inv = c.inv[r];
        double sumQ = 0.0, sumQZ = 0.0, absQ = 0.0, absQZ = 0.0;
        for (uint64_t j = 0; j < H; ++j) {
            const double d = c.dy[r * H + j], z = (c.x[r * H + j] - mu) * inv, q = d * c.gamma[j];
            sumQ += q;
            sumQZ += q * z;
            absQ += std::fabs(q);
            absQZ += std::fabs(q * z);
            ref.dgamma[j] += d * z;
            ref.dbeta[j] += d;
            ref.absG[j] += std::fabs(d * z);
            ref.absB[j] += std::fabs(d);
        }
        ref.termScale[r] = inv * (absQ / H + std::sqrt(static_cast<double>(H)) * absQZ / H);
        for (uint64_t j = 0; j < H; ++j) {
            const double d = c.dy[r * H + j], z = (c.x[r * H + j] - mu) * inv, q = d * c.gamma[j];
            ref.dx[r * H + j] = inv * (q - sumQ / H - z * sumQZ / H);
        }
    }
    return c.references.emplace(active, std::move(ref)).first->second;
}

// dX within 2 u |ref| + 1e-5 x the row's term scale; dScale / dBias within 1e-5 of the sum of their terms' magnitudes;
// inactive dX untouched; zero active rows: dScale / dBias exactly 0.
void check(const Case& c, uint64_t active, PackedLayerNormBackwardTuning tuning, Stream& stream, int workspaceStart = 1) {
    constexpr float kSentinel = 7.25f;
    const Outputs out = run(c, active, tuning, stream, kSentinel, workspaceStart);
    const std::string what = label(c, active, tuning);
    const uint64_t H = c.hidden;
    const std::vector<float> dx = loadAs(c.dtype, out.dx.data(), c.capacity * H);
    std::vector<float> dgamma(H), dbeta(H);
    std::memcpy(dgamma.data(), out.dgamma.data(), H * sizeof(float));
    std::memcpy(dbeta.data(), out.dbeta.data(), H * sizeof(float));
    const Reference& ref = referenceOf(c, active);
    uint32_t failures = 0;
    for (uint64_t r = 0; r < active && failures < 5; ++r) {
        for (uint64_t j = 0; j < H && failures < 5; ++j) {
            const double want = ref.dx[r * H + j];
            const double bound = 2.0 * unitRoundoff(c.dtype) * std::fabs(want) + 1.0e-5 * ref.termScale[r] + 1e-30;
            if (!(std::fabs(dx[r * H + j] - want) <= bound)) {
                ADD_FAILURE() << what << ": dX row " << r << " column " << j << " got " << dx[r * H + j] << " want " << want;
                ++failures;
            }
        }
    }
    const float sentinel = roundTo(c.dtype, kSentinel);
    for (uint64_t i = active * H; i < c.capacity * H && failures < 5; ++i) {
        if (dx[i] != sentinel) {
            ADD_FAILURE() << what << ": inactive dX changed at " << i;
            ++failures;
        }
    }
    for (uint64_t j = 0; j < H && failures < 5; ++j) {
        const bool okG =
            active == 0 ? dgamma[j] == 0.0f : std::fabs(dgamma[j] - ref.dgamma[j]) <= 1.0e-5 * ref.absG[j] + 1e-30;
        const bool okB =
            active == 0 ? dbeta[j] == 0.0f : std::fabs(dbeta[j] - ref.dbeta[j]) <= 1.0e-5 * ref.absB[j] + 1e-30;
        if (!okG || !okB) {
            ADD_FAILURE() << what << ": column " << j << " dScale " << dgamma[j] << " want " << ref.dgamma[j]
                          << ", dBias " << dbeta[j] << " want " << ref.dbeta[j];
            ++failures;
        }
    }
}

const DataType kDtypes[] = {DataType::FP32, DataType::FP16, DataType::BF16};

}  // namespace

TEST(PackedLayerNormBackwardKernel, PlanLayouts) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    // bf16: 16-byte vectors of 8; one a thread under 24 vectors (192) and past 384 (3072), two between but from 257
    // to 320 (2560); chunked 512-thread rows above 8192, strips above 16384.
    PackedLayerNormBackwardPlan p = layerNormPlan(DataType::BF16, 64, 64, 0);
    EXPECT_EQ(p.vecWidth, 8U);
    EXPECT_EQ(p.vecs, 1U);
    EXPECT_EQ(p.threadsPerRow, 8U);
    EXPECT_EQ(p.groups, 32U);
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 184, 0).vecs, 1U);  // 23 vectors
    p = layerNormPlan(DataType::BF16, 64, 256, 0);
    EXPECT_EQ(p.vecs, 2U);
    EXPECT_EQ(p.threadsPerRow, 16U);
    EXPECT_EQ(p.groups, 16U);
    p = layerNormPlan(DataType::BF16, 64, 512, 0);
    EXPECT_EQ(p.threadsPerRow, 32U);
    EXPECT_EQ(p.groups, 8U);
    EXPECT_EQ(p.blockThreads, 256U);
    p = layerNormPlan(DataType::BF16, 64, 768, 0);  // 48 threads' worth: a row on 64
    EXPECT_EQ(p.threadsPerRow, 64U);
    EXPECT_EQ(p.groups, 4U);
    EXPECT_EQ(p.blockThreads, 256U);
    p = layerNormPlan(DataType::BF16, 64, 2048, 0);
    EXPECT_EQ(p.vecs, 2U);
    EXPECT_EQ(p.threadsPerRow, 128U);
    EXPECT_EQ(p.groups, 2U);
    p = layerNormPlan(DataType::FP16, 64, 3072, 0);
    EXPECT_EQ(p.vecs, 2U);
    EXPECT_EQ(p.threadsPerRow, 192U);
    EXPECT_EQ(p.groups, 1U);
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 3080, 0).vecs, 1U);  // 385 vectors
    for (const DataType dtype : {DataType::BF16, DataType::FP16}) {
        p = layerNormPlan(dtype, 64, 2560, 0);  // 320 vectors: two were 20% slower (the 2417 variants run)
        EXPECT_EQ(p.vecs, 1U);
        EXPECT_EQ(p.threadsPerRow, 320U);
        EXPECT_EQ(p.launchBound, 768U);
        EXPECT_EQ(layerNormPlan(dtype, 64, 2056, 0).vecs, 1U);  // 257: two would be the same 160 threads a row
        EXPECT_EQ(layerNormPlan(dtype, 64, 2568, 0).vecs, 2U);  // 321: 192 threads a row
    }
    // Many samples: 16-bit rows of 385 to 512 vectors take two vectors a thread from 64 samples (256-thread blocks, two
    // an SM, where one vector's are 512 threads and one an SM), while the rows at capacity are under 256 MiB of x, dY
    // and dX.
    for (const DataType dtype : {DataType::BF16, DataType::FP16}) {
        p = normPlan(dtype, 64, 61, 4096, 0);
        EXPECT_EQ(p.vecs, 2U);
        EXPECT_EQ(p.threadsPerRow, 256U);
        EXPECT_EQ(p.groups, 1U);
        EXPECT_EQ(p.launchBound, 512U);
        EXPECT_EQ(normPlan(dtype, 1024, 3, 3080, 0).vecs, 2U);  // 385 vectors
        p = normPlan(dtype, 63, 61, 4096, 0);
        EXPECT_EQ(p.vecs, 1U);
        EXPECT_EQ(p.threadsPerRow, 512U);
        EXPECT_EQ(p.launchBound, 768U);
        EXPECT_EQ(normPlan(dtype, 1, 4096, 4096, 0).vecs, 1U);
        EXPECT_EQ(normPlan(dtype, 64, 170, 4096, 0).vecs, 2U);  // 255 MiB
        EXPECT_EQ(normPlan(dtype, 64, 171, 4096, 0).vecs, 1U);  // 256.5 MiB: from DRAM one vector is the faster
        EXPECT_EQ(layerNormPlan(dtype, 4096, 4096, 0).vecs, 1U);  // not a sampled plan
        EXPECT_EQ(normPlan(dtype, 64, 61, 4104, 0).vecs, 2U);     // 513 vectors: two as ever
    }
    EXPECT_EQ(normPlan(DataType::FP32, 64, 61, 2048, 0).vecs, 1U);  // FP32 keeps its rule
    p = layerNormPlan(DataType::BF16, 64, 4096, 0);
    EXPECT_EQ(p.vecs, 1U);
    EXPECT_EQ(p.threadsPerRow, 512U);
    EXPECT_EQ(p.groups, 1U);
    // fp32: two vectors of 4 a thread from 48 to 256 vectors (192 to 1024).
    EXPECT_EQ(layerNormPlan(DataType::FP32, 64, 128, 0).vecs, 1U);
    p = layerNormPlan(DataType::FP32, 64, 192, 0);
    EXPECT_EQ(p.vecs, 2U);
    EXPECT_EQ(p.threadsPerRow, 32U);
    EXPECT_EQ(p.groups, 8U);
    EXPECT_EQ(layerNormPlan(DataType::FP32, 64, 1024, 0).vecs, 2U);
    p = layerNormPlan(DataType::FP32, 64, 1028, 0);
    EXPECT_EQ(p.vecs, 1U);
    EXPECT_EQ(p.threadsPerRow, 288U);
    EXPECT_EQ(layerNormPlan(DataType::FP32, 64, 2048, 0).vecs, 1U);
    p = layerNormPlan(DataType::BF16, 64, 8192, 0);
    EXPECT_EQ(p.vecs, 2U);
    EXPECT_EQ(p.threadsPerRow, 512U);
    p = layerNormPlan(DataType::FP32, 64, 8192, 0);
    EXPECT_EQ(p.vecs, 4U);
    EXPECT_EQ(p.chunks, 1U);
    EXPECT_EQ(p.threadsPerRow, 512U);
    p = layerNormPlan(DataType::FP32, 64, 16384, 0);  // 32 columns a thread: 512 threads
    EXPECT_EQ(p.vecs, 2U);
    EXPECT_EQ(p.chunks, 4U);
    EXPECT_EQ(p.threadsPerRow, 512U);
    EXPECT_EQ(p.strips, 1U);
    p = layerNormPlan(DataType::FP32, 64, 20000, 0);
    EXPECT_EQ(p.vecs, 1U);
    EXPECT_EQ(p.strips, 2U);
    p = layerNormPlan(DataType::BF16, 64, 16384, 0);
    EXPECT_EQ(p.chunks, 4U);
    EXPECT_EQ(p.threadsPerRow, 512U);
    EXPECT_EQ(p.strips, 1U);
    p = layerNormPlan(DataType::BF16, 64, 20000, 0);
    EXPECT_EQ(p.chunks, 2U);
    EXPECT_EQ(p.strips, 2U);
    EXPECT_EQ(p.stripColumns, 16384U);
    p = layerNormPlan(DataType::BF16, 64, 1001, 0);
    EXPECT_EQ(p.vecWidth, 1U);
    p = layerNormPlan(DataType::FP32, 64, 1000, 0);
    EXPECT_EQ(p.vecWidth, 4U);
    // Configurations that do not exist, or that cannot hold a row and may not strip.
    EXPECT_THROW((void)layerNormPlan(DataType::BF16, 64, 256, 0, {4, 1, 0}), std::invalid_argument);
    EXPECT_THROW((void)layerNormPlan(DataType::BF16, 64, 16384, 0, {1, 1, 0}), std::invalid_argument);
    EXPECT_THROW((void)layerNormPlan(DataType::BF16, 64, 256, 0, {1, 2, 0}), std::invalid_argument);  // strips only
    // Finalize: the fewest columns a block (8, 16, 32) whose blocks are at most one an SM.
    p = layerNormPlan(DataType::BF16, 64, 8, 0);
    EXPECT_EQ(p.finalizeColumns, 8U);
    const uint64_t sms = p.multiprocessors;
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 8 * sms, 0).finalizeColumns, 8U);
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 8 * sms + 8, 0).finalizeColumns, 16U);
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 16 * sms + 16, 0).finalizeColumns, 32U);
    EXPECT_THROW((void)layerNormPlan(DataType::INT32, 64, 256, 0), std::invalid_argument);
    // The grid: no more blocks than the rows' groups; an override is taken as given.
    p = layerNormPlan(DataType::BF16, 1 << 20, 256, 0);
    EXPECT_EQ(packedLayerNormBackwardGridBlocks(p, 0), 0U);
    EXPECT_EQ(packedLayerNormBackwardGridBlocks(p, 1), 1U);
    EXPECT_LE(packedLayerNormBackwardGridBlocks(p, 1000), 63U);  // 16 rows a round
    // Default: chosen a launch. Few rounds a block: one contiguous run each. From 7 rounds a block: one-round slices
    // over at most one wave, each block the same number of slices to one -- claimed from
    // kPackedLayerNormBackwardClaimFromBytes of x, dY and dX in the active rows, in a fixed order (interleaved) below.
    EXPECT_EQ(p.schedule, PackedLayerNormBackwardSchedule::Auto);
    PackedLayerNormBackwardLaunchShape shape = packedLayerNormBackwardLaunchShape(p, 1 << 20);  // 1.5 GB of them
    EXPECT_TRUE(shape.claimed);
    EXPECT_EQ(shape.sliceRounds, 1U);
    EXPECT_EQ(static_cast<uint64_t>(shape.slices), (uint64_t{1} << 20) / p.groups);
    EXPECT_LE(shape.blocks, p.residentBlocksClaimed);
    shape = packedLayerNormBackwardLaunchShape(p, 8);  // one round
    EXPECT_FALSE(shape.claimed);
    EXPECT_EQ(shape.blocks, 1U);
    for (const uint64_t rows : {uint64_t{1}, uint64_t{7}, uint64_t{1000}, uint64_t{4099}, uint64_t{99999}, uint64_t{1} << 20}) {
        shape = packedLayerNormBackwardLaunchShape(p, rows);
        const uint32_t each = (shape.slices + shape.blocks - 1) / shape.blocks;
        EXPECT_GE(static_cast<uint64_t>(shape.slices) * shape.sliceRounds * p.groups, rows);
        EXPECT_LT(static_cast<uint64_t>(shape.slices - 1) * shape.sliceRounds * p.groups, rows);
        EXPECT_LT(static_cast<uint64_t>(each - 1) * shape.blocks, shape.slices) << rows;  // no block without a slice
        EXPECT_LE(shape.blocks, p.maxPartials);
        const bool pastTheCache = rows * 256 * 2 * 3 >= kPackedLayerNormBackwardClaimFromBytes;
        if (shape.claimed) {
            EXPECT_TRUE(pastTheCache) << rows;
            EXPECT_EQ(shape.sliceRounds, 1U) << rows;
        } else if (shape.slices == shape.blocks) {  // contiguous
            EXPECT_LT(shape.sliceRounds, 7U) << rows;
        } else {  // interleaved
            EXPECT_FALSE(pastTheCache) << rows;
            EXPECT_EQ(shape.sliceRounds, 1U) << rows;
            EXPECT_GE(each, 7U) << rows;
        }
    }
    EXPECT_FALSE(packedLayerNormBackwardLaunchShape(p, 99999).claimed);  // 154 MB: long, in the cache
    EXPECT_GT(packedLayerNormBackwardLaunchShape(p, 99999).slices, packedLayerNormBackwardLaunchShape(p, 99999).blocks);
    // The second kernel: none for one block, the class form for one sample's partial rows.
    EXPECT_EQ(packedLayerNormBackwardFinalize(p, packedLayerNormBackwardLaunchShape(p, 8)), PackedLayerNormBackwardFinalize::None);
    EXPECT_EQ(packedLayerNormBackwardFinalize(p, packedLayerNormBackwardLaunchShape(p, 1 << 20)), PackedLayerNormBackwardFinalize::Classes);
    // Striped rows never claim.
    EXPECT_FALSE(packedLayerNormBackwardLaunchShape(layerNormPlan(DataType::BF16, 1 << 16, 20000, 0), 1 << 16).claimed);
    // Contiguous: one slice a block over at most one wave.
    p = layerNormPlan(DataType::BF16, 1 << 20, 256, 0, {0, 0, 0, PackedLayerNormBackwardSchedule::Contiguous});
    shape = packedLayerNormBackwardLaunchShape(p, 1 << 20);
    EXPECT_FALSE(shape.claimed);
    EXPECT_GE(static_cast<uint64_t>(shape.slices) * shape.sliceRounds * p.groups, uint64_t{1} << 20);
    EXPECT_EQ(shape.slices, shape.blocks);
    EXPECT_LE(shape.blocks, p.residentBlocks);
    p = layerNormPlan(DataType::BF16, 1 << 20, 256, 0, {0, 0, 5});
    EXPECT_EQ(packedLayerNormBackwardGridBlocks(p, 1000), 5U);
    EXPECT_EQ(packedLayerNormBackwardGridBlocks(p, 1 << 20), 5U);
    // Slices (one vector a thread: 8 rows a round): 1000 rows = 125 rounds = 42 slices of 3, over a given grid or one
    // wave (42 at most).
    p = layerNormPlan(DataType::BF16, 1 << 20, 256, 0, {1, 1, 5, PackedLayerNormBackwardSchedule::Interleaved, 3});
    PackedLayerNormBackwardLaunchShape sliced = packedLayerNormBackwardLaunchShape(p, 1000);
    EXPECT_EQ(sliced.blocks, 5U);
    EXPECT_EQ(sliced.sliceRounds, 3U);
    EXPECT_EQ(sliced.slices, 42U);
    p = layerNormPlan(DataType::BF16, 1 << 20, 256, 0, {1, 1, 0, PackedLayerNormBackwardSchedule::Claimed, 3});
    sliced = packedLayerNormBackwardLaunchShape(p, 1000);
    EXPECT_TRUE(sliced.claimed);
    EXPECT_LE(sliced.blocks, 42U);
    EXPECT_EQ(sliced.slices, 42U);
    // Claimed slices need rows that are not striped; a contiguous schedule takes no slice length.
    EXPECT_THROW((void)layerNormPlan(DataType::BF16, 64, 20000, 0, {0, 0, 0, PackedLayerNormBackwardSchedule::Claimed}),
                 std::invalid_argument);
    EXPECT_THROW((void)layerNormPlan(DataType::BF16, 64, 256, 0, {0, 0, 0, PackedLayerNormBackwardSchedule::Contiguous, 2}),
                 std::invalid_argument);
    // Launch bound: 768 for the 16-bit one-vector kernel, which also exists at 512; 512 for every other kernel.
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 64, 0).launchBound, 768U);
    EXPECT_EQ(layerNormPlan(DataType::FP16, 64, 4096, 0).launchBound, 768U);
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 1024, 0).launchBound, 512U);  // two vectors a thread
    EXPECT_EQ(layerNormPlan(DataType::FP32, 64, 256, 0).launchBound, 512U);
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 4096, 0, {0, 0, 0, PackedLayerNormBackwardSchedule::Auto, 0, 512}).launchBound, 512U);
    EXPECT_EQ(layerNormPlan(DataType::BF16, 64, 2048, 0, {1, 1, 0, PackedLayerNormBackwardSchedule::Auto, 0, 768}).launchBound, 768U);
    EXPECT_THROW((void)layerNormPlan(DataType::BF16, 64, 2048, 0, {0, 0, 0, PackedLayerNormBackwardSchedule::Auto, 0, 768}),
                 std::invalid_argument);  // the plan's two-vector kernel has no 768
    EXPECT_THROW((void)layerNormPlan(DataType::FP32, 64, 256, 0, {0, 0, 0, PackedLayerNormBackwardSchedule::Auto, 0, 768}),
                 std::invalid_argument);
    EXPECT_THROW((void)layerNormPlan(DataType::BF16, 64, 8192, 0, {0, 0, 0, PackedLayerNormBackwardSchedule::Auto, 0, 768}),
                 std::invalid_argument);
}

TEST(PackedLayerNormBackwardKernel, MatchesReferenceAcrossWidths) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    const uint64_t widths[] = {1, 3, 8, 64, 100, 128, 200, 256, 768, 1000, 1001, 2048, 4096, 5000, 8192, 8200, 16384, 20000, 20001};
    for (const DataType dtype : kDtypes) {
        for (const uint64_t hidden : widths) {
            const uint64_t capacity = hidden >= 8192 ? 19 : 37;
            const uint64_t active = hidden >= 8192 ? 13 : 29;
            check(makeCase(dtype, capacity, hidden, active), active, {}, stream);
        }
    }
}

TEST(PackedLayerNormBackwardKernel, EveryConfigurationAndGrid) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    struct Config {
        uint32_t vecs, chunks;
    };
    const Config vector16[] = {{1, 1}, {2, 1}, {1, 4}};
    const Config vector32[] = {{1, 1}, {2, 1}, {4, 1}, {2, 4}};
    const Config scalar[] = {{4, 1}, {4, 4}};
    const uint32_t grids[] = {0, 1, 3, 1000};
    for (const DataType dtype : kDtypes) {
        // Widths each configuration holds without strips, vector and scalar.
        for (const uint64_t hidden : {uint64_t{64}, uint64_t{512}, uint64_t{768}, uint64_t{2048}, uint64_t{2047}}) {
            const bool vector = (hidden * bytesOf(dtype)) % 16 == 0;
            std::vector<Config> configs;
            if (!vector) {
                configs.assign(std::begin(scalar), std::end(scalar));
            } else if (dtype == DataType::FP32) {
                configs.assign(std::begin(vector32), std::end(vector32));
            } else {
                configs.assign(std::begin(vector16), std::end(vector16));
            }
            const Case c = makeCase(dtype, 53, hidden, 47);
            for (const Config cfg : configs) {
                for (const uint32_t grid : grids) {
                    check(c, 47, {cfg.vecs, cfg.chunks, grid}, stream);
                    check(c, 47, {cfg.vecs, cfg.chunks, grid, PackedLayerNormBackwardSchedule::Contiguous}, stream);
                }
                if (cfg.vecs == 1 && cfg.chunks == 1 && vector && dtype != DataType::FP32) {
                    for (const uint32_t bound : {512u, 768u}) check(c, 47, {1, 1, 0, PackedLayerNormBackwardSchedule::Auto, 0, bound}, stream);
                }
            }
        }
    }
}

// Enough rows for slices (13 rounds a block): the plan's own launch, which at these sizes (in the cache) takes them in
// a fixed order, and each schedule asked for over the same rows.
TEST(PackedLayerNormBackwardKernel, ManyRows) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    for (const DataType dtype : kDtypes) {
        for (const uint64_t hidden : {uint64_t{64}, uint64_t{256}}) {
            const PackedLayerNormBackwardPlan p = layerNormPlan(dtype, 1, hidden, 0);
            const uint64_t rows = 12ull * p.residentBlocks * p.groups + 7;
            if (rows * hidden > (uint64_t{1} << 25)) continue;  // a GPU with very many SMs: keep the test small
            const PackedLayerNormBackwardPlan q = layerNormPlan(dtype, rows, hidden, 0);
            const PackedLayerNormBackwardLaunchShape shape = packedLayerNormBackwardLaunchShape(q, rows);
            EXPECT_FALSE(shape.claimed);
            EXPECT_GT(shape.slices, shape.blocks);
            EXPECT_EQ(shape.sliceRounds, 1U);
            const Case c = makeCase(dtype, rows, hidden, rows);
            check(c, rows, {}, stream);
            check(c, rows - 5, {}, stream);
            check(c, rows, {0, 0, 0, PackedLayerNormBackwardSchedule::Contiguous}, stream);
            check(c, rows, {0, 0, 0, PackedLayerNormBackwardSchedule::Interleaved}, stream);
            check(c, rows, {0, 0, 0, PackedLayerNormBackwardSchedule::Claimed}, stream);
            check(c, rows - 5, {0, 0, 0, PackedLayerNormBackwardSchedule::Claimed}, stream);
        }
    }
}

// The three finalize layouts (8, 16, 32 columns a block, by hidden and the SM count), each with more partial rows than
// a lane loads at once (16 x 64, 16 x 32, 16 x 16).
TEST(PackedLayerNormBackwardKernel, FinalizeLayoutsAndManyPartialRows) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    const uint64_t sms = layerNormPlan(DataType::BF16, 1, 64, 0).multiprocessors;
    for (const DataType dtype : kDtypes) {
        // Narrow rows: thousands of small blocks. Wider ones: a row a block.
        for (const uint64_t hidden : {uint64_t{64}, uint64_t{71}}) {
            check(makeCase(dtype, 40000, hidden, 39999), 39999, {0, 0, 40000}, stream);
        }
        for (const uint64_t hidden : {8 * sms + 8, 16 * sms + 16}) {
            if (hidden > 8192) continue;  // a GPU with very many SMs: keep the test small
            check(makeCase(dtype, 53, hidden, 47), 47, {}, stream);
            check(makeCase(dtype, 2000, hidden, 1999), 1999, {0, 0, 2000}, stream);
        }
    }
}

// Rows in slices: several slices a block in a fixed order, and claimed from the counter (few blocks, so every block
// claims many times; one-round slices, so a claim is handed over in the round it was made). Narrow rows hand claims
// over with a barrier of their own, wide ones with the reduction's.
TEST(PackedLayerNormBackwardKernel, SlicedRows) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    for (const DataType dtype : kDtypes) {
        for (const uint64_t hidden : {uint64_t{24}, uint64_t{71}, uint64_t{256}, uint64_t{768}, uint64_t{4096}, uint64_t{16384}}) {
            const uint64_t rows = hidden <= 256 ? 3001 : (hidden <= 768 ? 301 : 61);
            const Case c = makeCase(dtype, rows + 6, hidden, rows);
            for (const uint32_t sliceRounds : {1u, 2u, 5u}) {
                for (const uint32_t grid : {0u, 1u, 7u}) {
                    check(c, rows, {0, 0, grid, PackedLayerNormBackwardSchedule::Interleaved, sliceRounds}, stream);
                    if (hidden <= 16384) check(c, rows, {0, 0, grid, PackedLayerNormBackwardSchedule::Claimed, sliceRounds}, stream);
                }
            }
            check(c, 1, {0, 0, 0, PackedLayerNormBackwardSchedule::Claimed, 2}, stream);
            check(c, 2, {0, 0, 0, PackedLayerNormBackwardSchedule::Claimed}, stream);
        }
    }
}

TEST(PackedLayerNormBackwardKernel, ActivePrefixesAndZeroRows) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    for (const DataType dtype : kDtypes) {
        for (const uint64_t hidden : {uint64_t{128}, uint64_t{4096}, uint64_t{20000}}) {
            for (const uint64_t active : {uint64_t{0}, uint64_t{1}, uint64_t{2}, uint64_t{9}, uint64_t{24}}) {
                check(makeCase(dtype, 24, hidden, active), active, {}, stream);
            }
        }
    }
}

// The claim state: every launch that runs a finalize leaves it ready, whether it started ready, all zero (no tags: the
// first launch hands out its slices statically) or as allocated; the results are right in every case. A launch of one
// block writes dScale / dBias itself, runs no finalize and leaves the state as it found it.
TEST(PackedLayerNormBackwardKernel, ClaimStateAndFallback) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    const PackedLayerNormBackwardTuning claimed{0, 0, 0, PackedLayerNormBackwardSchedule::Claimed};
    for (const DataType dtype : kDtypes) {
        for (const uint64_t hidden : {uint64_t{64}, uint64_t{1024}}) {
            const uint64_t rows = hidden == 64 ? 20001 : 3001;
            const Case c = makeCase(dtype, rows, hidden, rows);
            for (const int start : {0, 1, 2}) {
                check(c, rows, claimed, stream, start);
                check(c, rows, {0, 0, 7, PackedLayerNormBackwardSchedule::Claimed}, stream, start);  // many claims a block
                std::vector<uint32_t> state;
                (void)run(c, rows, claimed, stream, 0.0f, start, &state);
                EXPECT_EQ(state, (std::vector<uint32_t>{0, kPackedLayerNormBackwardClaimTagA, kPackedLayerNormBackwardClaimTagB}));
                (void)run(c, rows, {0, 0, 0, PackedLayerNormBackwardSchedule::Contiguous}, stream, 0.0f, start, &state);
                EXPECT_EQ(state, (std::vector<uint32_t>{0, kPackedLayerNormBackwardClaimTagA, kPackedLayerNormBackwardClaimTagB}));
            }
            // One block (one round of rows): no finalize.
            const PackedLayerNormBackwardPlan one = layerNormPlan(dtype, rows, hidden, 0);
            ASSERT_EQ(packedLayerNormBackwardFinalize(one, packedLayerNormBackwardLaunchShape(one, 1)), PackedLayerNormBackwardFinalize::None);
            check(c, 1, {}, stream, 2);
            std::vector<uint32_t> untouched;
            (void)run(c, 1, {}, stream, 0.0f, 2, &untouched);  // a workspace of zeros
            EXPECT_EQ(untouched, (std::vector<uint32_t>{0, 0, 0}));
        }
    }
}

TEST(PackedLayerNormBackwardKernel, RepeatsAreBitwiseIdentical) {
    if (!hasCudaPlnb()) GTEST_SKIP() << "CUDA device required";
    Stream stream(0);
    for (const DataType dtype : kDtypes) {
        for (const uint64_t hidden : {uint64_t{256}, uint64_t{4096}, uint64_t{20000}}) {
            const Case c = makeCase(dtype, 300, hidden, 300);
            // dX is the same bits run to run under every schedule (a row's dX does not depend on which block computes
            // it); under claimed slices dScale / dBias may differ in their last bits.
            const Outputs a = run(c, 300, {}, stream, 0.0f);
            const Outputs b = run(c, 300, {}, stream, 1.0f);
            EXPECT_EQ(a.dx, b.dx) << "dX differs between runs at hidden " << hidden;
            if (hidden <= 16384) {
                const Outputs claimed = run(c, 300, {0, 0, 0, PackedLayerNormBackwardSchedule::Claimed}, stream, 0.0f);
                EXPECT_EQ(claimed.dx, a.dx) << "hidden " << hidden;
            }
            // Fixed schedules: everything the same bits run to run, and the same dX as the default.
            std::vector<PackedLayerNormBackwardTuning> fixedSchedules{
                PackedLayerNormBackwardTuning{0, 0, 0, PackedLayerNormBackwardSchedule::Interleaved},
                PackedLayerNormBackwardTuning{0, 0, 0, PackedLayerNormBackwardSchedule::Interleaved, 2}};
            if (hidden <= 16384) fixedSchedules.push_back({0, 0, 0, PackedLayerNormBackwardSchedule::Contiguous});
            for (const PackedLayerNormBackwardTuning t : fixedSchedules) {
                const Outputs fixedA = run(c, 300, t, stream, 0.0f);
                const Outputs fixedB = run(c, 300, t, stream, 1.0f, 0);
                EXPECT_EQ(fixedA.dx, a.dx) << "hidden " << hidden;
                EXPECT_EQ(fixedA.dgamma, fixedB.dgamma) << "dScale differs between runs at hidden " << hidden;
                EXPECT_EQ(fixedA.dbeta, fixedB.dbeta) << "dBias differs between runs at hidden " << hidden;
            }
        }
    }
}
