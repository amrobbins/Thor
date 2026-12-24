#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"

#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/PackedLayerNormBackwardText.h"

#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ThorImplementation {
namespace {

using KernelStitcher::KernelSource;
using KernelStitcher::PortAccess;

// The kernels' blocks and counts (PackedLayerNormBackwardKernels.cuh has the same).
constexpr uint32_t kGroupBlockThreads = 256;  // a block's thread target
constexpr uint32_t kRowSumsThreads = 256;
constexpr uint32_t kFinalizeThreads = 512;  // 16 warps
constexpr uint32_t kFlatFinalizeThreads = 256;
constexpr uint32_t kFlatFinalizeMaxPartials = 16;  // the most partial rows a sample the flat finalize is launched for

// The kernels' parameter, as PackedLayerNormBackwardKernels.cuh has it.
struct MainParams {
    const void* x;
    const void* dy;
    const float* gamma;
    const float* mean;
    const float* invStd;
    void* dx;
    float* partialGamma;
    float* partialBeta;
    float2* rowSums;
    uint64_t rows;
    uint64_t hidden;
    uint64_t stripColumns;
    uint32_t* sliceCounter;
    uint32_t slices;
    uint32_t sliceRounds;
    uint32_t threadsPerRow;
    uint32_t groups;
};

struct Layout {
    uint32_t vecWidth = 1;       // VW: elements a vector
    uint32_t vecs = 1;           // kVecs
    uint32_t chunks = 1;         // kChunks
    uint32_t threadsPerRow = 0;  // W
    uint32_t groups = 1;         // rows a block holds at a time
    uint32_t blockThreads = 0;   // groups x W
    uint32_t strips = 1;
    uint64_t stripColumns = 0;   // columns a strip covers (W x C), the whole row when strips == 1
    uint32_t columnsPerThread() const { return vecWidth * vecs * chunks; }
};

// The largest group (and block) of a configuration: its kernel's launch bound, set by the registers a thread needs.
// One pass: 512 threads (up to 128 registers). Chunked: the dGamma / dBeta partials take two registers a column, so 16
// columns a thread fit 64 registers (1024 threads), 32 columns need 128 (512).
constexpr uint32_t maxThreadsFor(uint32_t vecWidth, uint32_t vecs, uint32_t chunks) {
    return chunks > 1 && vecWidth * vecs * chunks <= 16 ? 1024u : 512u;
}

// The main kernel's launch bound, which is also its register cap (64K registers an SM / the bound). Chunked rows:
// their largest block. One pass: 512, except that the 16-bit one-vector kernel also exists with 768 (at most 85
// registers: three 256-thread blocks an SM). Measured on a 5090: 768 is the one for rows of several groups a block
// (bf16 512-1024 at 8192 rows +6-10% over 512); for rows of one group 512 was (hidden 2048 / 4096 at 2048
// rows: 1.49 / 1.66 TB/s against 1.41 / 1.59, the same grid) until the 2416 variants run, where 768 was 13% faster at
// 4096 in the cache and equal from DRAM: the plan takes 768 for every row of the 16-bit one-vector kernel.
constexpr uint32_t defaultBoundFor(uint32_t vecWidth, uint32_t vecs, uint32_t chunks) {
    return chunks > 1 ? maxThreadsFor(vecWidth, vecs, chunks) : 512u;
}

uint32_t pow2Ceil(uint32_t v) {
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

// Layout for a configuration (vecWidth, vecs, chunks) at hidden H. strips > 1 when one row does not fit the
// configuration's largest group; the caller decides whether that configuration may strip.
Layout layoutFor(uint64_t hidden, uint32_t vecWidth, uint32_t vecs, uint32_t chunks) {
    Layout l;
    l.vecWidth = vecWidth;
    l.vecs = vecs;
    l.chunks = chunks;
    const uint64_t vectorsPerRow = hidden / vecWidth;
    const uint64_t perThread = static_cast<uint64_t>(vecs) * chunks;
    const uint64_t need = (vectorsPerRow + perThread - 1) / perThread;
    const uint32_t limit = maxThreadsFor(vecWidth, vecs, chunks);
    if (need <= limit) {
        l.threadsPerRow = need <= 32 ? pow2Ceil(static_cast<uint32_t>(need)) : static_cast<uint32_t>((need + 31) / 32 * 32);
        l.groups = kGroupBlockThreads / l.threadsPerRow > 0 ? kGroupBlockThreads / l.threadsPerRow : 1;
        l.blockThreads = l.groups * l.threadsPerRow;
        l.stripColumns = hidden;
    } else {
        l.threadsPerRow = limit;
        l.groups = 1;
        l.blockThreads = limit;
        l.stripColumns = static_cast<uint64_t>(limit) * l.columnsPerThread();
        l.strips = static_cast<uint32_t>((hidden + l.stripColumns - 1) / l.stripColumns);
    }
    return l;
}

uint32_t elementBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        default:
            throw std::invalid_argument("Packed LayerNorm backward supports FP32, FP16 and BF16 values.");
    }
}

const char* elementType(DataType dtype) { return dtype == DataType::FP32 ? "float" : dtype == DataType::FP16 ? "__half" : "__nv_bfloat16"; }

// The configurations that are planned, (vecWidth, vecs, chunks), each either for whole rows or for strips (sums given), at
// their launch bound (defaultBoundFor; the 16-bit one-vector one also at 768; bound 0: the default). Whole rows also have a
// form that claims slices; and each of those has the norms' sampled form (launchPackedNormBackward), whose claiming form is
// launched at one sample only.
bool hasMainKernel(DataType dtype, uint32_t vecWidth, uint32_t vecs, uint32_t chunks, bool sumsGiven, uint32_t bound = 0) {
    const bool sixteenBit = elementBytes(dtype) == 2;
    const auto is = [&](uint32_t v, uint32_t c, bool sums) { return vecs == v && chunks == c && sumsGiven == sums; };
    const bool exists = vecWidth == 1 ? is(4, 1, false) || is(4, 4, false) || is(4, 4, true)
                        : sixteenBit  ? is(1, 1, false) || is(2, 1, false) || is(1, 4, false) || is(1, 2, true)
                                      : is(1, 1, false) || is(2, 1, false) || is(4, 1, false) || is(2, 4, false) || is(1, 4, true);
    return exists && (bound == 0 || bound == defaultBoundFor(vecWidth, vecs, chunks) ||
                      (bound == 768 && sixteenBit && vecWidth == 8 && vecs == 1 && chunks == 1 && !sumsGiven));
}

constexpr const char* kMainName = "packedLayerNormBackwardMain";

// The main kernel's text. Its ports are the tensors of a launch on `rows` rows a sample, whose blocks write partialRows partial
// rows in all; they are named by the kernel's parameters.
KernelSource mainSource(const PackedLayerNormBackwardPlan& plan, uint64_t rows, uint64_t partialRows, bool claim) {
    const auto flag = [](bool value) { return std::string(value ? "true" : "false"); };
    KernelSource source = annotatedKernel(thor::normbackward::kHeaderSource, kMainName,
                                          {elementType(plan.dtype), std::to_string(plan.vecWidth), std::to_string(plan.vecs), std::to_string(plan.chunks),
                                           flag(plan.strips > 1), std::to_string(plan.launchBound), flag(claim), flag(plan.sampled)});
    source.label = "row_norm_backward";
    source.channels = plan.hidden;
    source.block_threads = plan.blockThreads;
    source.elements_per_slot = plan.vecWidth;
    source.sensitive = true;  // its rows are in its registers
    const uint32_t alignment = plan.vecWidth > 1 ? 16 : 0;
    const uint64_t samples = plan.samples, elements = samples * rows * plan.hidden, partials = partialRows * plan.hidden;
    // A wide row is read twice (chunks), and by the row-sums kernel too (strips): dY is then no tensor to fuse across.
    const PortAccess gradient = plan.chunks == 1 ? PortAccess::Elementwise : PortAccess::Other;
    source.inputs = {{"x", "x", plan.dtype, PortAccess::Other, elements, alignment},
                     {"dy", "dY", plan.dtype, gradient, elements, alignment},
                     {"gamma", "scale", DataType::FP32, PortAccess::Other, samples * plan.hidden, alignment},
                     {"mean", "mean", DataType::FP32, PortAccess::Other, samples * rows, 0},
                     {"invStd", "inv_std", DataType::FP32, PortAccess::Other, samples * rows, 0}};
    source.outputs = {{"dx", "dX", plan.dtype, PortAccess::Elementwise, elements, alignment},
                      {"partialGamma", "partial_scale", DataType::FP32, PortAccess::Other, partials, alignment},
                      {"partialBeta", "partial_bias", DataType::FP32, PortAccess::Other, partials, alignment}};
    for (const char* name : {"rowSums", "rows", "hidden", "stripColumns", "sliceCounter", "slices", "sliceRounds", "threadsPerRow", "groups"})
        for (const KernelStitcher::KernelParameter& member : source.parameters.front().members)
            if (member.name == name) source.scalars.push_back({member.type, member.name});
    return source;
}

}  // namespace

// The kernels of a plan, each compiled the first time it is asked for: the plan asks for those its launches will take.
// (Equal ones are one compile in the process while one of them exists.)
class PackedLayerNormBackwardKernels {
   public:
    explicit PackedLayerNormBackwardKernels(const PackedLayerNormBackwardPlan& plan) : plan_(plan) {}

    [[nodiscard]] const DirectConv1dKernel& main(bool claim) const {
        return compiled(claim ? claiming_ : main_, [&]() {
            const KernelStitcher::StitchedKernel text = KernelStitcher::stitch({mainSource(plan_, 1, 1, claim)}, {});
            return compileDirectKernel(text.source, text.name, 5, plan_.gpuNum, plan_.blockThreads);
        });
    }
    [[nodiscard]] const DirectConv1dKernel& rowSums() const {
        return compiled(row_sums_, [&]() {
            return alone("packedLayerNormBackwardRowSums", {elementType(plan_.dtype), std::to_string(plan_.vecWidth)}, plan_.dtype, 5, kRowSumsThreads);
        });
    }
    // columns: the plan's finalizeColumns.
    [[nodiscard]] const DirectConv1dKernel& finalize(uint32_t columns) const {
        return compiled(finalize_, [&]() { return alone("packedLayerNormBackwardFinalize", {std::to_string(columns)}, DataType::FP32, 2, kFinalizeThreads); });
    }
    // columns: 4 or 1.
    [[nodiscard]] const DirectConv1dKernel& finalizeFlat(uint32_t columns) const {
        return compiled(columns == 4 ? flat_by_four_ : flat_by_one_,
                        [&]() { return alone("packedLayerNormBackwardFinalizeFlat", {std::to_string(columns)}, DataType::FP32, 2, kFlatFinalizeThreads); });
    }

   private:
    struct Slot {
        std::once_flag once;
        DirectConv1dKernel kernel;
    };
    template <typename Compile>
    static const DirectConv1dKernel& compiled(Slot& slot, const Compile& compile) {
        std::call_once(slot.once, [&]() { slot.kernel = compile(); });
        return slot.kernel;
    }
    [[nodiscard]] DirectConv1dKernel alone(const std::string& name, const std::vector<std::string>& arguments, DataType values, uint32_t inputs, uint32_t threads) const {
        const std::string label = "thor_" + name;
        return compileDirectKernel(standaloneSource(annotatedKernel(thor::normbackward::kHeaderSource, name, arguments), label, {values}), label, inputs,
                                   plan_.gpuNum, threads);
    }

    const PackedLayerNormBackwardPlan plan_;  // as it is when its first kernel is compiled: the main kernel's configuration
    mutable Slot main_, claiming_, row_sums_, finalize_, flat_by_four_, flat_by_one_;
};

namespace {

// The plan's own configuration for (dtype, hidden): one vector a thread up to 512 threads a row -- two for the middle
// widths (below) -- then more vectors a thread in one pass while 512 threads hold the row. Rows of
// 8193-16384 elements read the row twice, 32 columns a thread in 512 threads: FP32 (2,4), FP16 / BF16 (1,4) (swept;
// one pass with 32 columns a thread spills 200-500 bytes a thread and ran 0.8-1.3 TB/s). Wider:
// the strip configurations.
//
// Many samples (the sampled plan) of rows the cache can hold (under kClaimFromBytes of x, dY and dX at the plan's
// capacity): 16-bit rows of 385 to 512 vectors take two vectors a thread from kTwoVectorsFromSamples samples. One vector's blocks are 512 threads, one an SM, and a block is one sample's: 256
// samples are a wave and a half of them, where two vectors' 256-thread blocks, two an SM, are one. The 2423 variants
// run at 4096 BF16, 32 MB, two against one: 64 samples x 61 rows 42.4 against 47.4 us, 128 x 30 38.5 / 43.4, 256 x
// 15 37.1 / 51.4, 1024 x 3 60.6 / 62.5; but 8 x 488 39.0 / 36.3 (and one sample 28% slower, above). Measured at
// 4096 only. FP32 at 2048 would gain 8 to 11% from two vectors at 4 to 64 samples in the same run and lose 24% at
// 256 x 27 x 1152; left. The 2425 run, the rule against one vector on the same tensors: 16 MB 6 to 28% faster (256 x
// 7: 14.6 against 20.3 us), 32 MB 7 to 33% (256 x 15: 30.0 / 44.5). From DRAM it lost: at 256 MB the 2425 sweep's 64,
// 128 and 256 samples took 558, 564 and 560 us against 538, 542 and 554 with one vector, hence the bound on the bytes
// (the crossover between 96 and 768 MB of traffic was not measured).
constexpr uint64_t kTwoVectorsFromSamples = 64;

void defaultConfiguration(uint32_t bytes, uint32_t vecWidth, uint64_t hidden, bool manyCachedSamples, uint32_t& vecs, uint32_t& chunks) {
    if (vecWidth == 1) {
        vecs = 4;
        chunks = hidden <= 2048 ? 1 : 4;
        return;
    }
    const uint64_t vectors = hidden / vecWidth;
    chunks = 1;
    if (vectors <= 512) {
        // Two vectors a thread for 24 to 384 vectors of 16-bit values (192 to 3072) and 48 to 256 of FP32 (192 to
        // 1024): half the threads a row, so half the per-row work (the reduction, the row's addresses) an element.
        // The 2416 variants run (5090, LayerNorm and RMSNorm, the same tensors through both, us):
        //   BF16 at 32 MB: 384 31.6 -> 25.8, 1024 28.5 -> 24.2, 1536 34.9 -> 26.9, 2048 35.1 -> 26.5, 3072 36.8 ->
        //     30.3 (RMSNorm 18 to 38% from 1152); 192 and 256 3 to 7%; 640, 768 and 2560 within 4%. Under 24 vectors
        //     one is better (32: 25.9 against 32.9), and at 512 (4096) two lose 5% at 64 MB.
        //   FP32 at 32 MB: 192 22.4 -> 19.3, 640 24.8 -> 21.3, the rest of the range 4 to 8%; past 256 vectors two
        //     lose 2 to 3%.
        //   At 64 MB both are within 4% (two ahead 6 to 9% at BF16 1152 to 2048); at 128 and 256 MB within 1%, but
        //     BF16 3000 / 3072, where two lose 2% for LayerNorm and gain 3% for RMSNorm.
        // The 2417 variants run (one vector now at the 768 bound, FP16 measured too; 32 MB, two against one): 192 and
        // 256 2 to 8%, 384 and 512 19 to 23%, 640 and 768 -1 to 9%, 1000 and 1024 13 to 20%, 1152 to 2048 2 to 31%, 3000
        // and 3072 1 to 15% -- and 2560 (320 vectors: a row of 160 threads, one group a block) 20% slower for
        // LayerNorm and 8% for RMSNorm (37.2 against 29.8 us), 5% slower at 64 MB: one vector for the rows of that
        // layout, 257 to 320 vectors (measured at 320 only). The 2419 sweep with it: 4 MB 9.8 -> 8.3 us, 32 MB
        // LayerNorm 35.5 -> 32.3, RMSNorm 33.7 -> 34.8 (that sweep's 32 MB backward ran 3% slow overall).
        const bool two = bytes == 2 ? vectors >= 24 && vectors <= 384 && !(vectors > 256 && vectors <= 320) : vectors >= 48 && vectors <= 256;
        vecs = two || (bytes == 2 && vectors > 384 && manyCachedSamples) ? 2 : 1;
    } else if (vectors <= 1024) {
        vecs = 2;
    } else if (bytes == 4 && vectors <= 2048) {
        vecs = 4;
    } else if (bytes == 4 && vectors <= 4096) {
        vecs = 2;
        chunks = 4;
    } else if (bytes == 2 && vectors <= 2048) {
        vecs = 1;
        chunks = 4;
    } else {
        vecs = 1;
        chunks = bytes == 2 ? 2 : 4;
    }
}

uint64_t align256(uint64_t bytes) { return (bytes + 255) & ~uint64_t{255}; }

// A launch claims its slices when one balanced wave of blocks would give a block at least this many rounds; below, a
// block takes one contiguous run of rows (which also keeps dScale / dBias the same bits run to run). RTX 5090, 1652,
// both schedules in one build (us, contiguous / claimed): 1-4 rounds a block contiguous by 2-12% (bf16 2048 x 256, 1:
// 6.03 / 6.26; fp32 2048 x 1024, 4: 15.1 / 16.8); 5 rounds equal (bf16 8192 x 512: 16.67 / 16.67); 7 rounds claimed by
// 0-2% (bf16 2048 x 2048: 17.3 / 17.1; fp32 8192 x 512: 31.1 / 30.5); 9 by 2-6% (bf16 8192 x 1024: 30.6 / 29.9; bf16
// 32768 x 256: 33.6 / 31.6); 11 and up by 1-6%. 6 rounds were not measured; 7 is the first count where claiming won.
// Rounds a block follow the SM count, so the launch's length more than its bytes.
constexpr uint64_t kClaimFromRounds = 7;
// ... and when the launch's own traffic (x, dY and dX of the active rows) is at least this many bytes: a launch the
// cache holds runs faster with its slices fixed (Interleaved). The 2413 sweep (5090, Log 205), the same rows through
// the sampled form's fixed slices and the plain form's claimed ones: at 96 MB of traffic fixed slices were 2 to 9%
// faster for BF16 (27.1 against 27.7 us at 768, 34.3 / 36.7 at 1152, 34.4 / 37.0 at 2048) and 12 to 13% for FP32 (21.0
// against 23.8); at 768 MB claimed slices were 1 to 3% faster at every width (532.8 against 547.8 us). The crossover
// between the two was not measured; the constant is their geometric middle.
constexpr uint64_t kClaimFromBytes = uint64_t{256} << 20;
static_assert(kClaimFromBytes == kPackedLayerNormBackwardClaimFromBytes, "the header's constant is the launch rule's");

bool cacheHolds(const PackedLayerNormBackwardPlan& plan, uint64_t rows) {
    return rows * plan.hidden * plan.samples < kClaimFromBytes / (3ull * elementBytes(plan.dtype));
}

void requirePackedDense(const Tensor& t, const std::vector<uint64_t>& dims, const char* name) {
    if (!t.isInitialized() || t.getDimensions() != dims ||
        t.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::invalid_argument(std::string("Packed LayerNorm backward incompatible ") + name + " dimensions/placement.");
    }
    std::vector<uint64_t> expected_stride(dims.size(), 1);
    for (size_t i = dims.size(); i-- > 1;) {
        expected_stride[i - 1] = expected_stride[i] * dims[i];
    }
    if (t.getStridesElements() != expected_stride) {
        throw std::invalid_argument(std::string("Packed LayerNorm backward requires contiguous ") + name + ".");
    }
}

// A tensor with at least `count` elements, dense in its own dimensions, on a GPU.
void requirePackedCount(const Tensor& t, uint64_t count, const char* name) {
    if (!t.isInitialized()) throw std::invalid_argument(std::string("Packed norm backward: ") + name + " is not initialized.");
    requirePackedDense(t, t.getDimensions(), name);
    if (t.getTotalNumElements() < count)
        throw std::invalid_argument(std::string("Packed norm backward: ") + name + " is smaller than its rows need.");
}

// The grid of one sample's rows. The main kernel's grid is blocks x strips x samples, so the samples and a wide row's
// strips share the wave: a sample's resident blocks and the floor of 4 blocks an SM are the plan's divided by both
// (rounded down, so every block fits the wave; at least one), its partial rows the plan's divided by the samples. One
// sample of rows that are not striped: the rule as measured for LayerNorm. (Until 2416 the strips did not share: 163
// blocks of two strips each were two waves of the 170 resident, and twice the partial rows.)
// Slices are claimed at one sample of rows that are not striped, from kClaimFromRounds rounds a block and
// kClaimFromBytes of traffic; otherwise long launches run Interleaved.
//
// A block is one sample's work, on purpose. 2419 strode the samples' blocks over one wave (a block taking several
// samples' units in turn, and a sample more units than its share where that filled the wave) and it lost against this
// grid in the same run: 1024 samples 0 to 24% slower (BF16 x 20 x 768 40.0 against 35.4 us, FP32 x 10 x 768 31.7 /
// 25.5), more units a sample 20 to 48% slower (FP32 128 x 30 x 2048 36.7 / 24.8, BF16 128 x 61 x 2048 39.3 / 30.9),
// and the same layout through the strided kernel up to 28% slower (BF16 2 x 1953 x 4096 44.6 / 34.9). Neither the
// part-empty wave nor a block's start is what many samples cost (Log 209).
// mayClaim: false for a launch whose finalize may come later than the next launch's start, or not at all: nothing then has
// readied the claim state.
PackedLayerNormBackwardLaunchShape launchShapeImpl(const PackedLayerNormBackwardPlan& plan, uint64_t active_rows, bool mayClaim = true) {
    PackedLayerNormBackwardLaunchShape shape;
    if (active_rows == 0) return shape;
    const uint64_t samples = plan.samples;
    const uint64_t sharers = samples * plan.strips;
    const auto share = [&](uint64_t total) { return std::max<uint64_t>(1, total / sharers); };
    const uint64_t maxPartials = std::max<uint64_t>(1, plan.maxPartials / samples);
    const bool canClaim = plan.strips == 1 && samples == 1 && mayClaim;
    const uint64_t rounds = (active_rows + plan.groups - 1) / plan.groups;  // a round: one row a group of a block
    // One wave of resident blocks, unless that would make the partial rows more than 1/16 of the rows' own traffic (3
    // hidden elements a row) -- but never fewer than 4 blocks an SM's worth: few rows are latency-bound, and more
    // blocks win there (1641 grid sweep at 2048 rows).
    const uint64_t trafficBlocks = 3 * active_rows * elementBytes(plan.dtype) / 128;
    const auto wave = [&](uint64_t resident) {
        return std::min<uint64_t>({share(resident), std::max<uint64_t>(share(4ull * plan.multiprocessors), trafficBlocks), rounds, maxPartials});
    };
    const uint64_t given = std::min<uint64_t>({plan.gridBlocksOverride, rounds, maxPartials});  // 0: not given
    PackedLayerNormBackwardSchedule schedule = plan.schedule;
    if (schedule == PackedLayerNormBackwardSchedule::Claimed && !mayClaim) schedule = PackedLayerNormBackwardSchedule::Interleaved;
    if (schedule == PackedLayerNormBackwardSchedule::Auto) {
        const uint64_t blocks = given != 0 ? given : wave(plan.residentBlocks);
        if ((rounds + blocks - 1) / blocks < kClaimFromRounds) {
            schedule = PackedLayerNormBackwardSchedule::Contiguous;
        } else {
            schedule = canClaim && !cacheHolds(plan, active_rows) ? PackedLayerNormBackwardSchedule::Claimed : PackedLayerNormBackwardSchedule::Interleaved;
        }
    }
    uint64_t blocks;
    uint64_t sliceRounds;
    if (schedule == PackedLayerNormBackwardSchedule::Contiguous) {
        blocks = given != 0 ? given : wave(plan.residentBlocks);
        sliceRounds = (rounds + blocks - 1) / blocks;
    } else {
        // Slices of plan.sliceRounds rounds over one wave, each block the same number of slices (to one) unless the
        // grid is given.
        sliceRounds = plan.sliceRounds;
        const uint64_t slices = (rounds + sliceRounds - 1) / sliceRounds;
        if (given != 0) {
            blocks = std::min<uint64_t>(given, slices);
        } else {
            const bool claimed = schedule == PackedLayerNormBackwardSchedule::Claimed;
            const uint64_t target = std::min<uint64_t>(wave(claimed ? plan.residentBlocksClaimed : plan.residentBlocks), slices);
            const uint64_t perBlock = (slices + target - 1) / target;
            blocks = (slices + perBlock - 1) / perBlock;
        }
    }
    const uint64_t slices = (rounds + sliceRounds - 1) / sliceRounds;
    if (sliceRounds > UINT32_MAX || slices > UINT32_MAX - 2 * blocks) {
        throw std::invalid_argument("Packed LayerNorm backward: too many rows for its slice counters.");
    }
    shape.blocks = static_cast<uint32_t>(std::min<uint64_t>(blocks, slices));
    shape.sliceRounds = static_cast<uint32_t>(sliceRounds);
    shape.slices = static_cast<uint32_t>(slices);
    shape.claimed = schedule == PackedLayerNormBackwardSchedule::Claimed;
    return shape;
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// The kernel that sums the partial rows. A fused launch (fusableNormBackward) always has one: launched early, it may not write
// one block a sample's into dScale and dBias, whose memory may then still be another gradient's.
PackedLayerNormBackwardFinalize summingFinalizeFor(const PackedLayerNormBackwardPlan& plan, const PackedLayerNormBackwardLaunchShape& shape) {
    if (plan.samples > 1 && shape.blocks <= kFlatFinalizeMaxPartials) {
        // A thread a column at worst: the grid must hold them.
        const uint64_t flatBlocks = (plan.hidden * plan.samples + kFlatFinalizeThreads - 1) / kFlatFinalizeThreads;
        if (flatBlocks <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return PackedLayerNormBackwardFinalize::Flat;
    }
    return PackedLayerNormBackwardFinalize::Classes;
}

PackedLayerNormBackwardFinalize finalizeFor(const PackedLayerNormBackwardPlan& plan, const PackedLayerNormBackwardLaunchShape& shape) {
    return shape.blocks == 1 && !shape.claimed ? PackedLayerNormBackwardFinalize::None : summingFinalizeFor(plan, shape);
}

PackedLayerNormBackwardPlan planImpl(DataType dtype,
                                     uint64_t samples,
                                     uint64_t capacityRows,
                                     uint64_t hidden,
                                     int gpuNum,
                                     PackedLayerNormBackwardTuning tuning,
                                     bool sampled) {
    if (samples == 0 || samples > 65535) throw std::invalid_argument("Packed norm backward: 1 to 65535 samples.");
    if (samples > 1 && tuning.schedule == PackedLayerNormBackwardSchedule::Claimed)
        throw std::invalid_argument("Packed norm backward: slices are claimed at one sample only.");
    const uint32_t bytes = elementBytes(dtype);
    if (capacityRows == 0 || hidden == 0 || hidden >= (uint64_t{1} << 31) ||
        capacityRows > std::numeric_limits<uint64_t>::max() / hidden) {
        throw std::invalid_argument("Packed LayerNorm backward requires a valid [capacity, hidden] (hidden < 2^31).");
    }
    if (capacityRows > std::numeric_limits<uint64_t>::max() / hidden / samples)
        throw std::invalid_argument("Packed norm backward: samples x rows x hidden out of range.");
    PackedLayerNormBackwardPlan plan;
    plan.dtype = dtype;
    plan.samples = static_cast<uint32_t>(samples);
    plan.sampled = sampled;
    plan.capacityRows = capacityRows;
    plan.hidden = hidden;
    plan.gpuNum = gpuNum;
    // 16-byte vectors when every row starts on 16 bytes (x, dY and dX themselves are 16-byte aligned, checked at
    // launch).
    plan.vecWidth = !tuning.scalar && (hidden * bytes) % 16 == 0 ? 16 / bytes : 1;
    uint32_t vecs = 0, chunks = 0;
    // 256 MiB of x, dY and dX: the launch rule's kClaimFromBytes (defined below; the header's constant is the same).
    const bool manyCachedSamples =
        sampled && samples >= kTwoVectorsFromSamples && samples * capacityRows * hidden < kPackedLayerNormBackwardClaimFromBytes / (3 * bytes);
    defaultConfiguration(bytes, plan.vecWidth, hidden, manyCachedSamples, vecs, chunks);
    if (tuning.vecs != 0 || tuning.chunks != 0) {
        vecs = tuning.vecs != 0 ? tuning.vecs : vecs;
        chunks = tuning.chunks != 0 ? tuning.chunks : chunks;
    }
    if (!hasMainKernel(dtype, plan.vecWidth, vecs, chunks, false) && !hasMainKernel(dtype, plan.vecWidth, vecs, chunks, true)) {
        throw std::invalid_argument("Packed LayerNorm backward has no configuration (" + std::to_string(vecs) + ", " +
                                    std::to_string(chunks) + ") for this dtype and width.");
    }
    const Layout layout = layoutFor(hidden, plan.vecWidth, vecs, chunks);
    if (!hasMainKernel(dtype, plan.vecWidth, vecs, chunks, layout.strips > 1)) {
        throw std::invalid_argument("Packed LayerNorm backward configuration (" + std::to_string(vecs) + ", " +
                                    std::to_string(chunks) + (layout.strips > 1 ? ") does not hold a row of " : ") is for strips, not a row of ") +
                                    std::to_string(hidden) + " elements.");
    }
    plan.vecs = vecs;
    plan.chunks = chunks;
    plan.threadsPerRow = layout.threadsPerRow;
    plan.groups = layout.groups;
    plan.blockThreads = layout.blockThreads;
    plan.strips = layout.strips;
    plan.stripColumns = layout.stripColumns;
    // Launch bound: 768 for the 16-bit one-vector kernel (see defaultBoundFor). Until 2417 rows of one group took 512
    // (measured with the claiming kernel at 2048 rows). The 2416 variants run, BF16 at 32 MB, 768 against 512: 13% faster
    // at 4096, 9 to 16% at 1152 to 3072 (which two vectors a thread now take), equal from 64 MB up (3% slower at 3000 /
    // 3072 from 128 MB).
    plan.launchBound = defaultBoundFor(plan.vecWidth, vecs, chunks);
    if (bytes == 2 && plan.vecWidth == 8 && vecs == 1 && chunks == 1) plan.launchBound = 768;
    if (tuning.launchBound != 0) {
        if (!hasMainKernel(dtype, plan.vecWidth, vecs, chunks, plan.strips > 1, tuning.launchBound)) {
            throw std::invalid_argument("Packed LayerNorm backward: no launch bound " + std::to_string(tuning.launchBound) +
                                        " for this configuration.");
        }
        plan.launchBound = tuning.launchBound;
    }

    // The blocks an SM holds are the compiled kernel's.
    const auto kernels = std::make_shared<PackedLayerNormBackwardKernels>(plan);
    const DirectConv1dKernel& main = kernels->main(false);
    if (main.resident_blocks == 0) throw std::runtime_error("Packed LayerNorm backward kernel cannot be resident on this GPU.");
    const uint32_t multiprocessors = main.sm_count;
    plan.multiprocessors = multiprocessors;
    plan.residentBlocks = static_cast<uint32_t>(main.resident_blocks);
    plan.gridBlocksOverride = tuning.gridBlocks;
    plan.schedule = tuning.schedule;  // Auto: by the launch (packedLayerNormBackwardLaunchShape)
    if (plan.schedule == PackedLayerNormBackwardSchedule::Auto && tuning.sliceRounds != 0) {
        plan.schedule = plan.strips > 1 || samples > 1 ? PackedLayerNormBackwardSchedule::Interleaved : PackedLayerNormBackwardSchedule::Claimed;
    }
    if (plan.schedule == PackedLayerNormBackwardSchedule::Contiguous && tuning.sliceRounds != 0) {
        throw std::invalid_argument("Packed LayerNorm backward: a contiguous schedule has one slice a block (no sliceRounds).");
    }
    if (plan.schedule == PackedLayerNormBackwardSchedule::Claimed && plan.strips > 1) {
        throw std::invalid_argument("Packed LayerNorm backward: claimed slices need a row that is not striped.");
    }
    plan.sliceRounds = tuning.sliceRounds != 0 ? tuning.sliceRounds : 1;
    // The claiming form is a kernel of its own, with its own register count. It is compiled where a launch may claim: a
    // plan that chooses by the launch claims from kClaimFromBytes of traffic.
    plan.residentBlocksClaimed = plan.residentBlocks;
    if (plan.strips == 1 && samples == 1 &&
        (plan.schedule == PackedLayerNormBackwardSchedule::Claimed ||
         (plan.schedule == PackedLayerNormBackwardSchedule::Auto && !cacheHolds(plan, capacityRows)))) {
        plan.residentBlocksClaimed = static_cast<uint32_t>(kernels->main(true).resident_blocks);
    }
    // Finalize: the fewest columns a block (8, 16, 32) whose blocks (all samples') are at most one an SM.
    plan.finalizeColumns = 32;
    for (const uint32_t columns : {8u, 16u}) {
        if ((hidden + columns - 1) / columns * samples <= multiprocessors) {
            plan.finalizeColumns = columns;
            break;
        }
    }
    // Partial rows: a wave's, the given grid's (a sample's, for every sample), and at least one a sample.
    plan.maxPartials = static_cast<uint32_t>(std::max<uint64_t>(
        {plan.residentBlocks, plan.residentBlocksClaimed, static_cast<uint64_t>(tuning.gridBlocks) * samples, samples}));
    const uint64_t partialBytes = align256(static_cast<uint64_t>(plan.maxPartials) * hidden * sizeof(float));
    // [claim state: 256 bytes][partial gamma][partial beta][row sums when striping]
    plan.workspaceBytes = 256 + 2 * partialBytes + (plan.strips > 1 ? align256(samples * capacityRows * sizeof(float2)) : 0);
    // The other kernels a launch of all the rows takes. (Fewer active rows take these or none; tensors that are not 16-byte
    // aligned may take another, compiled then.)
    if (plan.strips > 1) (void)kernels->rowSums();
    const PackedLayerNormBackwardFinalize finalize = finalizeFor(plan, launchShapeImpl(plan, capacityRows));
    if (finalize == PackedLayerNormBackwardFinalize::Classes) (void)kernels->finalize(plan.finalizeColumns);
    if (finalize == PackedLayerNormBackwardFinalize::Flat) (void)kernels->finalizeFlat(hidden % 4 == 0 ? 4 : 1);
    plan.kernels = kernels;
    return plan;
}

// Queues a kernel; `arguments` point to its parameters' values, in order.
template <size_t N>
void launchKernel(const DirectConv1dKernel& kernel, std::array<uint64_t, 3> grid, uint32_t threads, const std::array<const void*, N>& arguments, cudaStream_t stream) {
    CU_CHECK(cuLaunchKernel(kernel.function, static_cast<unsigned int>(grid[0]), static_cast<unsigned int>(grid[1]), static_cast<unsigned int>(grid[2]), threads, 1, 1,
                            0, stream, const_cast<void**>(arguments.data()), nullptr));
}

// dGamma / dBeta from `partials` partial rows a sample, by the flat form (for dGamma and dBeta that are 16-byte aligned, or a
// column a thread) or the class form.
void launchFinalize(const PackedLayerNormBackwardPlan& plan,
                    PackedLayerNormBackwardFinalize form,
                    const float* partialGamma,
                    const float* partialBeta,
                    uint32_t partials,
                    float* dGamma,
                    float* dBeta,
                    uint32_t* claimState,
                    cudaStream_t stream) {
    if (form == PackedLayerNormBackwardFinalize::Flat) {
        const uint32_t samples = plan.samples;
        const uint32_t columns = plan.hidden % 4 == 0 && aligned16(dGamma) && (dBeta == nullptr || aligned16(dBeta)) ? 4 : 1;
        const uint64_t threads = (plan.hidden + columns - 1) / columns * samples;
        launchKernel<8>(plan.kernels->finalizeFlat(columns), {(threads + kFlatFinalizeThreads - 1) / kFlatFinalizeThreads, 1, 1}, kFlatFinalizeThreads,
                        {&partialGamma, &partialBeta, &dGamma, &dBeta, &partials, &plan.hidden, &samples, &claimState}, stream);
        return;
    }
    launchKernel<7>(plan.kernels->finalize(plan.finalizeColumns), {(plan.hidden + plan.finalizeColumns - 1) / plan.finalizeColumns, plan.samples, 1}, kFinalizeThreads,
                    {&partialGamma, &partialBeta, &dGamma, &dBeta, &partials, &plan.hidden, &claimState}, stream);
}

// The kernels of one launch: row sums (strips), the main kernel, the finalize; a sample a grid layer.
// The finalize is one of three:
//   none: one block a sample (and no claims), so a block's partial row is its sample's dGamma / dBeta row and the main
//     kernel writes it there (a null dBeta's stays in the workspace);
//   flat: several samples of at most kFlatFinalizeMaxPartials blocks each (packedLayerNormBackwardFinalizeFlat);
//   classes: the rest (one sample's many partial rows, as measured for LayerNorm).
void runKernels(const PackedLayerNormBackwardPlan& plan,
                MainParams params,
                const PackedLayerNormBackwardLaunchShape& shape,
                uint32_t* claimState,
                float* dGamma,
                float* dBeta,
                cudaStream_t stream) {
    const uint32_t samples = plan.samples;
    // The partial rows are stored (and the flat finalize's outputs) as float4 where the vectors are whole: 16-byte
    // aligned outputs then. A sample's row of them starts on 16 bytes with the array (hidden is a multiple of 4).
    const bool outputsAligned = aligned16(dGamma) && (dBeta == nullptr || aligned16(dBeta));
    PackedLayerNormBackwardFinalize finalize = finalizeFor(plan, shape);
    if (finalize == PackedLayerNormBackwardFinalize::None && plan.vecWidth > 1 && !outputsAligned)
        finalize = PackedLayerNormBackwardFinalize::Classes;
    const bool direct = finalize == PackedLayerNormBackwardFinalize::None;
    if (direct) {
        params.partialGamma = dGamma;
        if (dBeta != nullptr) params.partialBeta = dBeta;
    }
    ScopedGpu scopedGpu(plan.gpuNum);
    if (plan.strips > 1) {
        const uint64_t sumBlocks = std::min<uint64_t>(params.rows, std::max<uint64_t>(1, 8ull * plan.multiprocessors / samples));
        launchKernel<1>(plan.kernels->rowSums(), {sumBlocks, samples, 1}, kRowSumsThreads, {&params}, stream);
    }
    launchKernel<1>(plan.kernels->main(shape.claimed), {shape.blocks, plan.strips, samples}, plan.blockThreads, {&params}, stream);
    if (direct) return;
    launchFinalize(plan, finalize, params.partialGamma, params.partialBeta, shape.blocks, dGamma, dBeta, claimState, stream);
}

}  // namespace

PackedLayerNormBackwardPlan planPackedLayerNormBackward(DataType dtype,
                                                        uint64_t capacityRows,
                                                        uint64_t hidden,
                                                        int gpuNum,
                                                        PackedLayerNormBackwardTuning tuning) {
    return planImpl(dtype, 1, capacityRows, hidden, gpuNum, tuning, false);
}

PackedLayerNormBackwardPlan planPackedNormBackward(DataType dtype,
                                                   uint64_t samples,
                                                   uint64_t rowsPerSample,
                                                   uint64_t hidden,
                                                   int gpuNum,
                                                   PackedLayerNormBackwardTuning tuning) {
    return planImpl(dtype, samples, rowsPerSample, hidden, gpuNum, tuning, true);
}

PackedLayerNormBackwardLaunchShape packedLayerNormBackwardLaunchShape(const PackedLayerNormBackwardPlan& plan, uint64_t active_rows) {
    return launchShapeImpl(plan, active_rows);
}

uint32_t packedLayerNormBackwardGridBlocks(const PackedLayerNormBackwardPlan& plan, uint64_t active_rows) {
    return packedLayerNormBackwardLaunchShape(plan, active_rows).blocks;
}

PackedLayerNormBackwardFinalize packedLayerNormBackwardFinalize(const PackedLayerNormBackwardPlan& plan,
                                                                const PackedLayerNormBackwardLaunchShape& shape) {
    return finalizeFor(plan, shape);
}

void launchPackedLayerNormBackwardActivePrefix(const PackedLayerNormBackwardPlan& plan,
                                               const Tensor& x,
                                               const Tensor& scale,
                                               const Tensor& dY,
                                               const Tensor& mean,
                                               const Tensor& inv_variance,
                                               Tensor dX,
                                               Tensor dScale,
                                               Tensor dBias,
                                               const Tensor& workspace,
                                               uint64_t active_rows,
                                               cudaStream_t stream) {
    const std::vector<uint64_t> dims = x.getDimensions();
    if (dims.size() != 2 || dims[0] == 0 || dims[1] == 0 || active_rows > dims[0] ||
        dims[0] > std::numeric_limits<uint64_t>::max() / dims[1]) {
        throw std::invalid_argument("Packed LayerNorm backward requires valid [capacity,hidden] and active prefix.");
    }
    const std::vector<uint64_t> affine_dims{dims[1]};
    const std::vector<uint64_t> stats_dims{dims[0]};
    requirePackedDense(x, dims, "x");
    requirePackedDense(dY, dims, "dY");
    requirePackedDense(dX, dims, "dX");
    requirePackedDense(scale, affine_dims, "scale");
    requirePackedDense(dScale, affine_dims, "dScale");
    requirePackedDense(dBias, affine_dims, "dBias");
    requirePackedDense(mean, stats_dims, "mean");
    requirePackedDense(inv_variance, stats_dims, "inv_variance");
    const auto place = x.getPlacement();
    const Tensor* placement_tensors[] = {&dY, &dX, &scale, &dScale, &dBias, &mean, &inv_variance, &workspace};
    for (const Tensor* t : placement_tensors) {
        if (!t->isInitialized() || t->getPlacement() != place) {
            throw std::invalid_argument("Packed LayerNorm backward tensors must reside on one GPU.");
        }
    }
    if (scale.getDataType() != DataType::FP32 || dScale.getDataType() != DataType::FP32 ||
        dBias.getDataType() != DataType::FP32 || mean.getDataType() != DataType::FP32 ||
        inv_variance.getDataType() != DataType::FP32 || x.getDataType() != dY.getDataType() ||
        x.getDataType() != dX.getDataType()) {
        throw std::invalid_argument("Packed LayerNorm backward requires matching x/dY/dX and FP32 affine/statistics.");
    }
    if (plan.dtype != x.getDataType() || plan.hidden != dims[1] || plan.capacityRows < dims[0] || plan.samples != 1 || plan.sampled ||
        plan.gpuNum != static_cast<int>(place.getDeviceNum())) {
        throw std::invalid_argument("Packed LayerNorm backward plan does not match its tensors.");
    }
    if (workspace.getArraySizeInBytes() < plan.workspaceBytes || !workspace.isAligned(256)) {
        throw std::invalid_argument("Packed LayerNorm backward workspace is smaller than its plan's or misaligned.");
    }
    if (plan.vecWidth > 1 && !(x.isAligned(16) && dY.isAligned(16) && dX.isAligned(16) && scale.isAligned(16))) {
        throw std::invalid_argument("Packed LayerNorm backward requires 16-byte aligned x, dY, dX and scale.");
    }

    const uint64_t hidden = dims[1];
    if (active_rows == 0) {
        CUDA_CHECK(cudaMemsetAsync(dScale.getMemPtr(), 0, hidden * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(dBias.getMemPtr(), 0, hidden * sizeof(float), stream));
        return;
    }

    const PackedLayerNormBackwardLaunchShape shape = packedLayerNormBackwardLaunchShape(plan, active_rows);
    const uint64_t partialBytes = align256(static_cast<uint64_t>(plan.maxPartials) * hidden * sizeof(float));
    uint8_t* base = static_cast<uint8_t*>(const_cast<Tensor&>(workspace).getMemPtr());
    MainParams params{};
    params.x = x.getMemPtr();
    params.dy = dY.getMemPtr();
    params.gamma = static_cast<const float*>(scale.getMemPtr());
    params.mean = static_cast<const float*>(mean.getMemPtr());
    params.invStd = static_cast<const float*>(inv_variance.getMemPtr());
    params.dx = dX.getMemPtr();
    uint32_t* const claimState = reinterpret_cast<uint32_t*>(base);
    params.partialGamma = reinterpret_cast<float*>(base + 256);
    params.partialBeta = reinterpret_cast<float*>(base + 256 + partialBytes);
    params.rowSums = plan.strips > 1 ? reinterpret_cast<float2*>(base + 256 + 2 * partialBytes) : nullptr;
    params.rows = active_rows;
    params.hidden = hidden;
    const bool claimed = shape.claimed;
    params.sliceCounter = claimed ? claimState : nullptr;
    params.slices = shape.slices;
    params.sliceRounds = shape.sliceRounds;
    params.stripColumns = plan.stripColumns;
    params.threadsPerRow = plan.threadsPerRow;
    params.groups = plan.groups;

    runKernels(plan, params, shape, claimState, static_cast<float*>(dScale.getMemPtr()), static_cast<float*>(dBias.getMemPtr()), stream);
}

void launchPackedNormBackward(const PackedLayerNormBackwardPlan& plan,
                              const Tensor& x,
                              const Tensor& scale,
                              const Tensor& dY,
                              const std::optional<Tensor>& mean,
                              const Tensor& invStd,
                              Tensor dX,
                              Tensor dScale,
                              const std::optional<Tensor>& dBias,
                              const Tensor& workspace,
                              cudaStream_t stream,
                              std::optional<uint64_t> activeRows) {
    if (!plan.sampled) throw std::invalid_argument("Packed norm backward: the plan is not planPackedNormBackward's.");
    const uint64_t samples = plan.samples;
    if (activeRows.has_value() && (samples != 1 || activeRows.value() > plan.capacityRows))
        throw std::invalid_argument("Packed norm backward: active rows are for one sample, at most the plan's rows.");
    const uint64_t rows = activeRows.value_or(plan.capacityRows);  // a sample's
    const uint64_t hidden = plan.hidden;
    requirePackedCount(x, samples * rows * hidden, "x");
    requirePackedCount(dY, samples * rows * hidden, "dY");
    requirePackedCount(dX, samples * rows * hidden, "dX");
    requirePackedCount(scale, samples * hidden, "scale");
    requirePackedCount(dScale, samples * hidden, "dScale");
    requirePackedCount(invStd, samples * rows, "invStd");
    if (mean.has_value()) requirePackedCount(*mean, samples * rows, "mean");
    if (dBias.has_value()) requirePackedCount(*dBias, samples * hidden, "dBias");
    const auto place = x.getPlacement();
    if (place.getMemDevice() != TensorPlacement::MemDevices::GPU || plan.gpuNum != static_cast<int>(place.getDeviceNum()))
        throw std::invalid_argument("Packed norm backward: x is not on the plan's GPU.");
    std::vector<const Tensor*> same{&dY, &dX, &scale, &dScale, &invStd, &workspace};
    if (mean.has_value()) same.push_back(&*mean);
    if (dBias.has_value()) same.push_back(&*dBias);
    for (const Tensor* t : same) {
        if (!t->isInitialized() || t->getPlacement() != place) throw std::invalid_argument("Packed norm backward tensors must reside on one GPU.");
    }
    if (x.getDataType() != plan.dtype || dY.getDataType() != plan.dtype || dX.getDataType() != plan.dtype ||
        scale.getDataType() != DataType::FP32 || dScale.getDataType() != DataType::FP32 || invStd.getDataType() != DataType::FP32 ||
        (mean.has_value() && mean->getDataType() != DataType::FP32) || (dBias.has_value() && dBias->getDataType() != DataType::FP32)) {
        throw std::invalid_argument("Packed norm backward requires the plan's x / dY / dX type and FP32 affine and statistics.");
    }
    if (workspace.getArraySizeInBytes() < plan.workspaceBytes || !workspace.isAligned(256)) {
        throw std::invalid_argument("Packed norm backward workspace is smaller than its plan's or misaligned.");
    }
    if (plan.vecWidth > 1 && !(x.isAligned(16) && dY.isAligned(16) && dX.isAligned(16) && scale.isAligned(16))) {
        throw std::invalid_argument("Packed norm backward requires 16-byte aligned x, dY, dX and scale.");
    }

    if (rows == 0) {  // no active rows: zero parameter gradients, dX untouched
        CUDA_CHECK(cudaMemsetAsync(dScale.getMemPtr(), 0, hidden * sizeof(float), stream));
        if (dBias.has_value())
            CUDA_CHECK(cudaMemsetAsync(const_cast<Tensor&>(*dBias).getMemPtr(), 0, hidden * sizeof(float), stream));
        return;
    }
    const PackedLayerNormBackwardLaunchShape shape = launchShapeImpl(plan, rows);
    const uint64_t partialBytes = align256(static_cast<uint64_t>(plan.maxPartials) * hidden * sizeof(float));
    uint8_t* base = static_cast<uint8_t*>(const_cast<Tensor&>(workspace).getMemPtr());
    MainParams params{};
    params.x = x.getMemPtr();
    params.dy = dY.getMemPtr();
    params.gamma = static_cast<const float*>(scale.getMemPtr());
    params.mean = mean.has_value() ? static_cast<const float*>(mean->getMemPtr()) : nullptr;
    params.invStd = static_cast<const float*>(invStd.getMemPtr());
    params.dx = dX.getMemPtr();
    uint32_t* const claimState = reinterpret_cast<uint32_t*>(base);
    params.partialGamma = reinterpret_cast<float*>(base + 256);
    params.partialBeta = reinterpret_cast<float*>(base + 256 + partialBytes);
    params.rowSums = plan.strips > 1 ? reinterpret_cast<float2*>(base + 256 + 2 * partialBytes) : nullptr;
    params.rows = rows;
    params.hidden = hidden;
    params.sliceCounter = shape.claimed ? claimState : nullptr;
    params.slices = shape.slices;
    params.sliceRounds = shape.sliceRounds;
    params.stripColumns = plan.stripColumns;
    params.threadsPerRow = plan.threadsPerRow;
    params.groups = plan.groups;
    runKernels(plan, params, shape, claimState, static_cast<float*>(dScale.getMemPtr()),
               dBias.has_value() ? static_cast<float*>(const_cast<Tensor&>(*dBias).getMemPtr()) : nullptr, stream);
}

void initializePackedLayerNormBackwardWorkspace(const Tensor& workspace, cudaStream_t stream) {
    if (workspace.getArraySizeInBytes() < 256 || !workspace.isAligned(256)) {
        throw std::invalid_argument("Packed LayerNorm backward workspace is smaller than its claim state or misaligned.");
    }
    ScopedGpu scopedGpu(workspace.getPlacement().getDeviceNum());
    static constexpr std::array<uint32_t, 3> kReady = {0, kPackedLayerNormBackwardClaimTagA, kPackedLayerNormBackwardClaimTagB};
    CUDA_CHECK(cudaMemcpyAsync(const_cast<Tensor&>(workspace).getMemPtr<void>(), kReady.data(), sizeof(kReady), cudaMemcpyHostToDevice, stream));
}

FusedNormBackwardTensors fusedNormBackwardTensors(const PackedLayerNormBackwardPlan& plan) {
    const PackedLayerNormBackwardLaunchShape shape = launchShapeImpl(plan, plan.capacityRows, false);
    // Compiled now where the plan had no need of it, not in a batch.
    if (summingFinalizeFor(plan, shape) == PackedLayerNormBackwardFinalize::Flat) {
        (void)plan.kernels->finalizeFlat(plan.hidden % 4 == 0 ? 4 : 1);
    } else {
        (void)plan.kernels->finalize(plan.finalizeColumns);
    }
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, plan.gpuNum);
    const TensorDescriptor partials(DataType::FP32, {static_cast<uint64_t>(plan.samples) * shape.blocks, plan.hidden});
    return {Tensor(gpu, partials), Tensor(gpu, partials)};
}

FusableKernel fusableNormBackward(const PackedLayerNormBackwardPlan& plan, const NormBackwardFusion& norm) {
    if (plan.strips != 1) throw std::invalid_argument("A norm backward to fuse has each of its rows in one block.");
    const uint64_t rows = plan.capacityRows;  // a sample's
    const PackedLayerNormBackwardLaunchShape shape = launchShapeImpl(plan, rows, false);
    FusableKernel fusable;
    KernelSource& source = fusable.source;
    source = mainSource(plan, rows, static_cast<uint64_t>(plan.samples) * shape.blocks, false);
    source.inputs[0].tensor = norm.x;
    source.inputs[1].tensor = norm.dY;
    source.inputs[2].tensor = norm.scale;
    source.inputs[4].tensor = norm.inv_std;
    source.outputs[0].tensor = norm.dX;
    source.outputs[1].tensor = norm.partial_scale;
    source.outputs[2].tensor = norm.partial_bias;
    if (norm.mean.has_value()) {
        source.inputs[3].tensor = *norm.mean;
    } else {
        if (!plan.sampled) throw std::invalid_argument("A LayerNorm backward to fuse has its rows' means.");
        source.scalars.insert(source.scalars.begin(), {"const float*", source.inputs[3].name});
        source.inputs.erase(source.inputs.begin() + 3);
    }
    fusable.launch = [plan, shape, rows, centered = norm.mean.has_value()](const DirectConv1dKernel&) {
        // The plan's own grid, whatever the fused kernel's registers: the finalize counts on its partial rows.
        const void* const none = nullptr;
        FusableLaunch launch;
        launch.blocks = shape.blocks;
        launch.layers = plan.samples;
        launch.scalars = {none, static_cast<unsigned long long>(rows), static_cast<unsigned long long>(plan.hidden),
                          static_cast<unsigned long long>(plan.stripColumns), none, shape.slices, shape.sliceRounds, plan.threadsPerRow, plan.groups};
        if (!centered) launch.scalars.insert(launch.scalars.begin(), none);
        return launch;
    };
    return fusable;
}

void finalizeFusedNormBackward(const PackedLayerNormBackwardPlan& plan,
                               const FusedNormBackwardTensors& partials,
                               Tensor dScale,
                               const std::optional<Tensor>& dBias,
                               const Tensor& workspace,
                               cudaStream_t stream) {
    const PackedLayerNormBackwardLaunchShape shape = launchShapeImpl(plan, plan.capacityRows, false);
    ScopedGpu scopedGpu(plan.gpuNum);
    launchFinalize(plan, summingFinalizeFor(plan, shape), partials.scale.getMemPtr<float>(), partials.bias.getMemPtr<float>(), shape.blocks, dScale.getMemPtr<float>(),
                   dBias.has_value() ? const_cast<Tensor&>(*dBias).getMemPtr<float>() : nullptr, static_cast<uint32_t*>(const_cast<Tensor&>(workspace).getMemPtr<void>()),
                   stream);
}

}  // namespace ThorImplementation
