// Host checks of the ragged reductions' host / device helpers (RaggedMergePath.h, RaggedKRWalk.h, RaggedRKWalk.h,
// RaggedArg.h): the warp and half-warp cost searches against searchPath / searchPathCost, the lane run / emit folds,
// the piece-major chunk slots, the store pass's end facts and ranked slots, the weighted CTA split, the components
// and RK geometry, and the ARG lean keys and folds. Host only. The kernels themselves are tested on the GPU against
// exact references (RaggedKRTest.cpp).
#include "Utilities/TensorOperations/Reduction/Arg/F16ArgKey.h"
#include "Utilities/TensorOperations/Reduction/Ragged/RaggedArg.h"
#include "Utilities/TensorOperations/Reduction/Ragged/RaggedKRWalk.h"
#include "Utilities/TensorOperations/Reduction/Ragged/RaggedRKWalk.h"
#include "benchmarks/RaggedReductionAuditCells.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

using namespace ThorImplementation::ReductionInternal::RaggedMergePath;
namespace A = ThorImplementation::RaggedReductionAudit;

namespace {

struct SumOp {
    int64_t identity() const { return 0; }
    int64_t operator()(int64_t a, int64_t b) const { return a + b; }
};
struct MinOp {
    int64_t identity() const { return std::numeric_limits<int64_t>::max(); }
    int64_t operator()(int64_t a, int64_t b) const { return std::min(a, b); }
};

// raggedWarpSearchCost (probes = 32) and raggedHalfWarpSearchCost (probes = 16), lane by lane: rounds of parallel
// probes and ballots.
Coordinate warpSearchEmulated(const Problem& problem, const PathWeights& w, uint64_t cost, uint32_t probes = 32) {
    const CostSearchRange range = raggedCostSearchRange(problem, w, cost);
    uint64_t lo = range.lo, hi = range.hi;
    const auto consumed = [&](uint64_t x) { return w.end * x + w.row * problem.end(x) < cost; };
    while (hi - lo > probes) {
        const uint64_t step = (hi - lo + probes) / (probes + 1);
        std::vector<uint64_t> probe(probes);
        uint32_t count = 0;
        bool prefix = true;
        for (uint32_t lane = 0; lane < probes; ++lane) {
            probe[lane] = std::min(lo + step * (lane + 1), hi - 1);
            const bool c = consumed(probe[lane]);
            if (c && !prefix) ADD_FAILURE() << "consumed probes are not a prefix";
            if (c) ++count;
            else prefix = false;
        }
        const uint64_t first_false = probe[count < probes ? count : probes - 1];
        const uint64_t last_true = probe[count > 0 ? count - 1 : 0];
        if (count > 0) lo = last_true + 1;
        if (count < probes) hi = first_false;
    }
    uint64_t below = 0;
    for (uint32_t lane = 0; lane < probes; ++lane)
        if (lo + lane < hi && consumed(lo + lane)) ++below;
    return Coordinate{lo + below, raggedRowsAtCost(problem, w, cost, lo + below)};
}

// raggedHalfWarpSearchCost, one half: rounds of 16 probes down to 15 candidates, then one round reading every
// candidate's begin and end; the coordinate's rows and its segment's bounds come from the found candidate's lane.
// From [0, segments), the first round's offsets read raw before the row count (raggedSearchRound0Probe) and clamped
// after; with at most 15 segments that round is the last.
SearchedCoordinate halfWarpSearchEmulated(const Problem& problem, const PathWeights& w, uint64_t cost) {
    const uint64_t segments = problem.segments;
    uint64_t raw_begin[16] = {}, raw_end[16] = {};
    for (uint32_t slot = 0; slot < 16; ++slot) {
        const uint64_t x = raggedSearchRound0Probe(segments, slot);
        if (x <= segments) raw_begin[slot] = loadOffset(problem.offsets, x);
        if (x < segments) raw_end[slot] = loadOffset(problem.offsets, x + 1);
    }
    uint64_t lo = 0, hi = segments;
    const auto below = [&](uint64_t x, uint64_t end_x) { return w.end * x + w.row * end_x < cost; };
    const auto narrow = [&](const uint64_t (&probe)[16], const bool (&consumed)[16]) {
        uint32_t count = 0;
        bool prefix = true;
        for (uint32_t slot = 0; slot < 16; ++slot) {
            if (consumed[slot] && !prefix) ADD_FAILURE() << "consumed probes are not a prefix";
            if (consumed[slot]) ++count;
            else prefix = false;
        }
        const uint64_t first_false = probe[count < 16 ? count : 15];
        const uint64_t last_true = probe[count > 0 ? count - 1 : 0];
        if (count > 0) lo = last_true + 1;
        if (count < 16) hi = first_false;
    };
    if (segments > 15) {
        uint64_t probe[16];
        bool consumed[16];
        for (uint32_t slot = 0; slot < 16; ++slot) {
            probe[slot] = raggedSearchRound0Probe(segments, slot);
            consumed[slot] = below(probe[slot], clampRows(raw_end[slot], problem.rows));
        }
        narrow(probe, consumed);
    }
    while (hi - lo > 15) {
        const uint64_t step = (hi - lo + 16) / 17;
        uint64_t probe[16];
        bool consumed[16];
        for (uint32_t slot = 0; slot < 16; ++slot) {
            probe[slot] = std::min(lo + step * (slot + 1), hi - 1);
            consumed[slot] = below(probe[slot], problem.end(probe[slot]));
        }
        narrow(probe, consumed);
    }
    uint64_t lane_begin[16], lane_end[16];
    uint32_t count = 0;
    for (uint32_t slot = 0; slot < 16; ++slot) {
        const uint64_t x = lo + slot;
        if (segments <= 15) {
            if (raggedSearchRound0Probe(segments, slot) != x) ADD_FAILURE() << "the first round is not the last's slots";
            lane_begin[slot] = x <= segments ? clampRows(raw_begin[slot], problem.rows) : problem.rows;
            lane_end[slot] = x < segments ? clampRows(raw_end[slot], problem.rows) : problem.rows;
        } else {
            lane_begin[slot] = x <= segments ? problem.begin(x) : problem.rows;
            lane_end[slot] = x < segments ? problem.end(x) : problem.rows;
        }
        if (x < hi && below(x, lane_end[slot])) ++count;
    }
    if (count > 15) ADD_FAILURE() << "the last round's answer is past its lanes";
    const uint64_t segment = lo + count;
    const uint64_t begin = lane_begin[count], end = lane_end[count];
    return SearchedCoordinate{Coordinate{segment, raggedRowsAtCostBounded(w, cost, segment, segment > 0 ? begin : 0, end)},
                              begin, end};
}

struct Stored {
    std::vector<uint8_t> bytes;
    explicit Stored(const std::vector<uint64_t>& v, uint32_t width) : bytes(v.size() * width) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (width == 8) std::memcpy(bytes.data() + 8 * i, &v[i], 8);
            else {
                const uint32_t x = static_cast<uint32_t>(v[i]);
                std::memcpy(bytes.data() + 4 * i, &x, 4);
            }
        }
    }
};

}  // namespace

TEST(RaggedKRWalk, WarpSearchesMatchSearchPathAndTheWeightedSearch) {
    for (uint64_t trial = 0; trial < 60; ++trial) {
        const uint64_t seed = A::mix(0x5EA4 + trial);
        const uint64_t rows = seed % 20000, segments = 1 + A::mix(seed) % (trial % 2 ? 5000 : 40);
        const std::vector<uint64_t> values = A::makeOffsets(rows, segments, A::DISTRIBUTIONS[trial % 5], seed);
        const Stored stored(values, 4);
        const Problem p = makeProblem(Offsets{stored.bytes.data(), 4}, segments, rows);
        const PathWeights weighted{1 + A::mix(seed + 1) % 3, 1 + A::mix(seed + 2) % 12};
        for (uint64_t k = 0; k < 64; ++k) {
            const uint64_t diag = k == 0 ? 0 : (k == 1 ? p.pathLength() : A::mix(seed + k) % (p.pathLength() + 1));
            const Coordinate b = searchPath(p, diag);
            for (uint32_t probes : {32U, 16U}) {
                const Coordinate a = warpSearchEmulated(p, PathWeights{}, diag, probes);
                ASSERT_EQ(a.segment, b.segment) << "seed " << seed << " diagonal " << diag << " probes " << probes;
                ASSERT_EQ(a.row, b.row) << "seed " << seed << " diagonal " << diag << " probes " << probes;
            }
            const SearchedCoordinate h = halfWarpSearchEmulated(p, PathWeights{}, diag);
            const SearchedCoordinate r = raggedSearched(p, b);
            ASSERT_EQ(h.at.segment, b.segment) << "seed " << seed << " diagonal " << diag << " half warp";
            ASSERT_EQ(h.at.row, b.row) << "seed " << seed << " diagonal " << diag << " half warp";
            ASSERT_EQ(h.begin, r.begin) << "seed " << seed << " diagonal " << diag << " half warp";
            ASSERT_EQ(h.end, r.end) << "seed " << seed << " diagonal " << diag << " half warp";
            const uint64_t total = pathCost(p, weighted);
            const uint64_t c = k == 0 ? 0 : (k == 1 ? total : A::mix(seed + 99 * k) % (total + 1));
            const Coordinate y = searchPathCost(p, weighted, c);
            for (uint32_t probes : {32U, 16U}) {
                const Coordinate x = warpSearchEmulated(p, weighted, c, probes);
                ASSERT_EQ(x.segment, y.segment) << "seed " << seed << " cost " << c << " probes " << probes;
                ASSERT_EQ(x.row, y.row) << "seed " << seed << " cost " << c << " probes " << probes;
            }
            const SearchedCoordinate hw = halfWarpSearchEmulated(p, weighted, c);
            const SearchedCoordinate rw = raggedSearched(p, y);
            ASSERT_EQ(hw.at.segment, y.segment) << "seed " << seed << " cost " << c << " half warp";
            ASSERT_EQ(hw.at.row, y.row) << "seed " << seed << " cost " << c << " half warp";
            ASSERT_EQ(hw.begin, rw.begin) << "seed " << seed << " cost " << c << " half warp";
            ASSERT_EQ(hw.end, rw.end) << "seed " << seed << " cost " << c << " half warp";
        }
    }
}

static int64_t none_sum() { return 10 + 11 + 12 + 13 + 14 + 15 + 16 + 17; }

TEST(RaggedKRWalk, LaneRunAndEmitFoldEachSegmentInOrder) {
    // Bits 2 and 5: rows 0-2 end a segment (with the carry), 3-5 another, 6-7 run on.
    const auto value = [](uint32_t k) { return static_cast<int64_t>(10 + k); };
    const Carry<int64_t> run = raggedLaneRun<8>(0b100100U, int64_t{0}, SumOp{}, value);
    EXPECT_TRUE(run.reset);
    EXPECT_EQ(run.value, 16 + 17);
    std::vector<std::pair<uint32_t, int64_t>> emitted;
    const int64_t open = raggedLaneEmit<8>(0b100100U, int64_t{100}, int64_t{0}, SumOp{}, value,
                                           [&](uint32_t k, int64_t v) { emitted.emplace_back(k, v); });
    ASSERT_EQ(emitted.size(), 2U);
    EXPECT_EQ(emitted[0], std::make_pair(2U, int64_t{100 + 10 + 11 + 12}));
    EXPECT_EQ(emitted[1], std::make_pair(5U, int64_t{13 + 14 + 15}));
    EXPECT_EQ(open, run.value);  // the run after the last end
    EXPECT_EQ((raggedLaneEmit<8>(0U, int64_t{100}, int64_t{0}, SumOp{}, value, [](uint32_t, int64_t) {})),
              100 + none_sum());
    EXPECT_EQ(raggedLaneFirstValue(int64_t{7}, int64_t{30}, SumOp{}), 37);
    EXPECT_EQ(raggedLaneFirstValue(int64_t{7}, int64_t{30}, MinOp{}), 7);
    const Carry<int64_t> none = raggedLaneRun<8>(0U, int64_t{0}, SumOp{}, value);
    EXPECT_FALSE(none.reset);
    EXPECT_EQ(none.value, none_sum());
    EXPECT_EQ((raggedTreeFold<8, int64_t>(SumOp{}, value)), none.value);
    EXPECT_EQ((raggedTreeFold<8, int64_t>(MinOp{}, value)), 10);
    EXPECT_EQ(raggedBitsBelow(0b1011U, 3), 2U);
    EXPECT_EQ(raggedBitsBelow(0xffffffffU, 32), 32U);
    // The tile end: at the span's last row, or at the last loaded end when an unloaded end could come first.
    EXPECT_EQ(raggedTileEnd(5, 3, false, 40, 30, 2).segment, 7U);
    EXPECT_EQ(raggedTileEnd(5, 3, false, 20, 30, 3).row, 20U);
    EXPECT_EQ(raggedTileEnd(5, 3, false, 20, 30, 3).segment, 8U);
    EXPECT_EQ(raggedTileEnd(5, 3, true, 20, 30, 3).row, 30U);
}

// The span's 16-byte chunks fill shared memory piece-major: a bijection onto the span's slots, chunk c holding lane
// c / P's piece c % P, so copy q (chunks 32q .. 32q + 31) reads consecutive bytes and each piece's 32 reads are
// consecutive 16-byte slots.
TEST(RaggedKRWalk, ChunkSlotsArePieceMajor) {
    const auto check = [](auto rows_constant) {
        constexpr uint32_t Rows = decltype(rows_constant)::value, Lanes = 32, Pieces = Rows / 16;
        std::vector<int> used(Lanes * Pieces, 0);
        for (uint32_t chunk = 0; chunk < Lanes * Pieces; ++chunk) {
            const uint32_t slot = raggedChunkSlot<Rows, Lanes>(chunk);
            ASSERT_EQ(slot % 16, 0U);
            ASSERT_LT(slot / 16, Lanes * Pieces);
            ++used[slot / 16];
            ASSERT_EQ(slot, (raggedPieceSlot<Rows, Lanes>(chunk / Pieces, chunk % Pieces)));
        }
        for (int u : used) ASSERT_EQ(u, 1);
        for (uint32_t piece = 0; piece < Pieces; ++piece)
            for (uint32_t lane = 1; lane < Lanes; ++lane)
                ASSERT_EQ((raggedPieceSlot<Rows, Lanes>(lane, piece)), (raggedPieceSlot<Rows, Lanes>(lane - 1, piece)) + 16);
    };
    check(std::integral_constant<uint32_t, 16>{});
    check(std::integral_constant<uint32_t, 32>{});
    EXPECT_EQ((raggedChunkSlot<16, 32>(5)), 80U);  // one piece: the identity
    EXPECT_EQ((raggedChunkSlot<32, 32>(3)), 16U * (32 + 1));  // lane 1's second piece
}

// The store pass's slot and kind rules.
TEST(RaggedKRWalk, EndFactsAndRankedSlots) {
    // Ranked ends at lanes 1, 2 and 5 of a round, after 7 in the rounds before.
    const uint32_t ballot = (1U << 1) | (1U << 2) | (1U << 5);
    EXPECT_EQ(raggedRankedSlot(7, ballot, 0), 7U);
    EXPECT_EQ(raggedRankedSlot(7, ballot, 1), 7U);
    EXPECT_EQ(raggedRankedSlot(7, ballot, 2), 8U);
    EXPECT_EQ(raggedRankedSlot(7, ballot, 5), 9U);
    EXPECT_EQ(raggedRankedSlot(0, 0xffffffffU, 31), 31U);
    // An end's kind from the end before it; the CTA's first end from its segment's bounds.
    EXPECT_EQ(raggedEndKindAfter(false, false, 10, 10, 4), RaggedEndKind::Empty);
    EXPECT_EQ(raggedEndKindAfter(false, false, 10, 9, 4), RaggedEndKind::Ranked);
    EXPECT_EQ(raggedEndKindAfter(false, false, 4, 3, 4), RaggedEndKind::CarryIn);
    EXPECT_EQ(raggedEndKindAfter(true, true, 0, 0, 0), RaggedEndKind::CarryIn);
    EXPECT_EQ(raggedEndKindAfter(true, false, 6, 0, 0), RaggedEndKind::Empty);
    EXPECT_EQ(raggedEndKindAfter(true, true, 6, 0, 0), RaggedEndKind::Ranked);
    for (const RaggedEndKind kind : {RaggedEndKind::Empty, RaggedEndKind::CarryIn, RaggedEndKind::Ranked})
        for (const uint32_t slot : {0U, 1U, 127U, 0xffffU}) {
            const uint32_t packed = raggedPackEndFacts(kind, slot);
            EXPECT_EQ(raggedPackedKind(packed), kind);
            EXPECT_EQ(raggedPackedSlot(packed), slot);
        }
}

TEST(RaggedKRWalk, WeightedSplitsBalanceCostAndFallBackForTinyProblems) {
    // One giant segment then a long run of empty ones: unweighted, the CTAs on the empty run hold as many events as
    // the others but move end-weight times the bytes; weighted, every CTA's cost is within one event of its share.
    std::vector<uint64_t> values(4001, 0);
    for (size_t i = 1; i < values.size(); ++i) values[i] = 40000;
    const Stored stored(values, 4);
    const Problem p = makeProblem(Offsets{stored.bytes.data(), 4}, 4000, 40000);
    const PathWeights w{1, 8};
    const uint64_t grid = 50, cost = pathCost(p, w);
    ASSERT_EQ(raggedEffectiveWeights(p, w, grid).end, 8U);
    for (uint64_t cta = 0; cta < grid; ++cta) {
        const Coordinate a = raggedCtaCoordinate(p, w, grid, cta), b = raggedCtaCoordinate(p, w, grid, cta + 1);
        const uint64_t cta_cost = w.end * (b.segment - a.segment) + w.row * (b.row - a.row);
        EXPECT_LE(cta_cost, cost / grid + 2 * w.end) << "CTA " << cta;
        EXPECT_GE(cta_cost + 2 * w.end, cost / grid) << "CTA " << cta;
    }
    // A share below the costlier event: unit weights, so no CTA in the middle is empty.
    const Stored few(std::vector<uint64_t>{0, 1, 1, 1, 2}, 4);
    const Problem tiny = makeProblem(Offsets{few.bytes.data(), 4}, 4, 2);
    EXPECT_EQ(raggedEffectiveWeights(tiny, w, 5).end, 1U);  // cost 34 / 5 < 8
    EXPECT_EQ(raggedEffectiveWeights(tiny, w, 1).end, 8U);
}

// The components kernel's geometry, its tile cap, its 16-bit facts and the record arrays.
TEST(RaggedKRWalk, ComponentGeometryCapAndRecordLayout) {
    for (uint32_t D = 2; D <= RAGGED_KR_MAX_COMPONENTS; ++D) {
        const uint32_t workers = raggedComponentWorkers(D);
        EXPECT_LE(workers * D, 32U) << D;
        EXPECT_GT((workers + 1) * D, 32U) << D;
        EXPECT_LE(raggedComponentTileRows(D) * D, 512U) << D;  // the span buffer: 512 bytes and the misalignment
        const uint32_t cap = raggedComponentEndsCap(D, 128);
        EXPECT_LE(cap * D, RAGGED_KR_COMPONENT_VALUE_SLOTS) << D;
        EXPECT_LE(cap, 128U) << D;
        EXPECT_GE(cap, 1U) << D;
    }
    // Every dtype: 16 bytes of rows per lane or worker, rows under 16 bytes, tiles of at most 512 bytes.
    EXPECT_EQ(raggedKRRowsPerLane(1), 16U);
    EXPECT_EQ(raggedKRRowsPerLane(2), 8U);
    EXPECT_EQ(raggedKRRowsPerLane(4), 4U);
    EXPECT_EQ(raggedKRMaxComponents(1), 15U);
    EXPECT_EQ(raggedKRMaxComponents(2), 7U);
    EXPECT_EQ(raggedKRMaxComponents(4), 3U);
    for (uint32_t bytes : {1U, 2U, 4U}) {
        for (uint32_t D = 2; D <= raggedKRMaxComponents(bytes); ++D) {
            EXPECT_EQ(raggedComponentTileRows(D, bytes), raggedKRRowsPerLane(bytes) * raggedComponentWorkers(D));
            EXPECT_LE(raggedComponentTileRows(D, bytes) * D * bytes, 512U) << D << " x " << bytes;
            EXPECT_LE(raggedComponentTileRows(D, bytes), 256U) << D << " x " << bytes;
        }
        EXPECT_LE(raggedKRMaxComponents(bytes) * bytes, 15U);
    }
    EXPECT_EQ(raggedComponentEndsCap(2, 128), 128U);
    EXPECT_EQ(raggedComponentEndsCap(15, 128), 17U);
    EXPECT_EQ(raggedComponentEndsCap(3, 64), 64U);
    // The cap: more ends held than the cap treat only the first `cap` as loaded.
    const RaggedTileEnds below = raggedCapTileEnds(10, true, 7, 17);
    EXPECT_EQ(below.held, 10U);
    EXPECT_TRUE(below.all_loaded);
    EXPECT_EQ(below.ends_within, 7U);
    const RaggedTileEnds above = raggedCapTileEnds(40, true, 30, 17);
    EXPECT_EQ(above.held, 17U);
    EXPECT_FALSE(above.all_loaded);
    EXPECT_EQ(above.ends_within, 17U);
    for (const RaggedEndKind kind : {RaggedEndKind::Empty, RaggedEndKind::CarryIn, RaggedEndKind::Ranked})
        for (const uint32_t slot : {0U, 1U, 127U, 255U}) {
            const uint32_t packed = raggedPackEndFacts16(kind, slot);
            EXPECT_LT(packed, 1U << 16);
            EXPECT_EQ(raggedPacked16Kind(packed), kind);
            EXPECT_EQ(raggedPacked16Slot(packed), slot);
        }
    // The records: keys, heads, tails, each 16-byte aligned and disjoint; 16 bytes per CTA at D = 1.
    for (uint32_t grid : {1U, 3U, 170U, 4080U, 4096U}) {
        EXPECT_EQ(raggedRecordLayout(grid, 1).bytes, raggedRoundUp16(8ULL * grid) + 2 * raggedRoundUp16(4ULL * grid));
        if (grid % 4 == 0) {
            EXPECT_EQ(raggedRecordLayout(grid, 1).bytes, 16ULL * grid);
        }
        for (uint32_t D : {1U, 2U, 7U, 15U}) {
            const RaggedRecordLayout l = raggedRecordLayout(grid, D);
            EXPECT_EQ(l.keys, 0U);
            EXPECT_GE(l.heads, 8ULL * grid);
            EXPECT_GE(l.tails, l.heads + 4ULL * grid * D);
            EXPECT_GE(l.bytes, l.tails + 4ULL * grid * D);
            EXPECT_EQ(l.heads % 16, 0U);
            EXPECT_EQ(l.tails % 16, 0U);
            EXPECT_EQ(raggedRecordValueIndex(grid, grid - 1, D - 1), uint64_t{D} * grid - 1);
        }
    }
}

// The RK geometry: K tiles cover the row, no K tile is empty, a K-tiled row has at most 16 workers, every staged tile
// fits the lanes' copies and the buffer; the auto tile cap and the ranges. 4 rows per worker exactly on narrow rows
// (one K tile, W >= 16), within the narrow buffer; 2 elsewhere, within RAGGED_RK_STAGED_CHUNKS.
TEST(RaggedKRWalk, RKGeometryCoversRowsAndFitsTheBuffers) {
    for (uint32_t cap : {32U, 64U, 128U, 256U, 512U}) {
        for (uint64_t R = 16; R <= 5000; R += (R < 600 ? 1 : 37)) {
            const RaggedRKGeometry g = raggedRKGeometry(R, cap);
            ASSERT_GE(g.chunks, 1U);
            ASSERT_LE(g.chunks, 32U);
            ASSERT_EQ(g.workers, 32U / g.chunks);
            ASSERT_EQ(g.contiguous, g.ktiles == 1);
            uint64_t covered = 0;
            for (uint32_t k = 0; k < g.ktiles; ++k) {
                const uint32_t t = raggedRKTileBytesOf(g, R, k);
                ASSERT_GE(t, 1U) << R << " cap " << cap << " tile " << k;
                ASSERT_LE(t, g.tile_bytes);
                covered += t;
            }
            ASSERT_EQ(covered, R) << R << " cap " << cap;
            if (g.contiguous) {
                ASSERT_LE(R, cap);
                ASSERT_EQ(raggedRKRowsPerWorker(g), g.workers >= 16 ? 4U : 2U) << R;  // narrow rows
                ASSERT_LE(15 + raggedRKTileRows(g) * R, 16U * raggedRKStagedChunksFor(raggedRKRowsPerWorker(g))) << R;
            } else {
                ASSERT_LE(g.tile_bytes, cap);
                ASSERT_EQ(g.tile_bytes % 16, 0U);
                ASSERT_LE(g.workers, 16U) << R << " cap " << cap;
                ASSERT_EQ(raggedRKRowsPerWorker(g), 2U) << R;
                ASSERT_LE(raggedRKTileRows(g) * (g.chunks + 1), 3U * 32U) << R << " cap " << cap;
            }
            ASSERT_LE(raggedRKTileRows(g) * (g.contiguous ? 0U : g.chunks + 1), RAGGED_RK_STAGED_CHUNKS);
            for (uint32_t shift = 0; shift < 16; ++shift)
                for (uint32_t j = 0; j < raggedRKTileRows(g); ++j)
                    ASSERT_LE(raggedRKStagedOffset(g, R, shift, j, g.chunks - 1) + 20,
                              raggedRKSpanBytesFor(raggedRKRowsPerWorker(g)))
                        << R << " cap " << cap << " shift " << shift << " row " << j;
        }
    }
    EXPECT_EQ(raggedRKGeometry(16, 512).workers, 32U);
    EXPECT_EQ(raggedRKRowsPerWorker(raggedRKGeometry(16, 512)), 4U);
    EXPECT_EQ(raggedRKRowsPerWorker(raggedRKGeometry(17, 512)), 4U);
    EXPECT_EQ(raggedRKRowsPerWorker(raggedRKGeometry(32, 32)), 4U);
    EXPECT_EQ(raggedRKRowsPerWorker(raggedRKGeometry(33, 512)), 2U);
    EXPECT_EQ(raggedRKRowsPerWorker(raggedRKGeometry(40, 32)), 2U);  // K-tiled
    EXPECT_EQ(raggedRKGeometry(512, 512).workers, 1U);
    EXPECT_EQ(raggedRKGeometry(513, 512).ktiles, 2U);
    EXPECT_EQ(raggedRKGeometry(513, 512).tile_bytes, 272U);
    EXPECT_EQ(raggedRKGeometry(5000, 128).ktiles, 40U);
    EXPECT_EQ(raggedRKAutoTileCap(16ULL << 20, 2720, 1), 32U);
    EXPECT_EQ(raggedRKAutoTileCap(64ULL << 20, 2720, 1), 128U);
    EXPECT_EQ(raggedRKAutoTileCap(256ULL << 20, 2720, 1), 512U);
    EXPECT_EQ(raggedRKAutoTileCap(1ULL << 20, 2720, 1), 32U);
    EXPECT_EQ(raggedRKRanges(2720, 40, 4096), 68U);
    EXPECT_EQ(raggedRKRanges(2720, 4000, 4096), 1U);
    EXPECT_EQ(raggedRKRanges(20000, 1, 4096), 4096U);
}

// raggedFp8ArgKeys orders every pair of bytes as fp8ArgKeys4 does (both operations, both formats), puts -0 on +0's key
// and NaN at 0, never produces the 0xFF marker, and keys each byte of a word independently; raggedFp8ArgFold16 is the
// smallest (key, row) of its 16 rows in the tile frame, the lowest row winning ties, with marked rows losing.
TEST(RaggedKRWalk, ArgFp8LeanKeysAndSixteenRowFold) {
    using namespace ThorImplementation::ReductionInternal;
    for (int maximum = 0; maximum < 2; ++maximum) {
        for (int e5m2 = 0; e5m2 < 2; ++e5m2) {
            const Fp8ArgFold fold = fp8ArgFold(maximum != 0, e5m2 != 0);
            for (uint32_t a = 0; a < 256; ++a) {
                const uint32_t ka = RaggedMergePath::raggedFp8ArgKeys(a, fold) & 0xFFU;
                const uint32_t ra = fp8ArgKeys4(a, fold).keys & 0xFFU;
                ASSERT_NE(ka, 0xFFU) << a;
                ASSERT_EQ(ka == 0, ra == 0) << "NaN " << a;
                for (uint32_t b = 0; b < 256; ++b) {
                    const uint32_t kb = RaggedMergePath::raggedFp8ArgKeys(b, fold) & 0xFFU;
                    const uint32_t rb = fp8ArgKeys4(b, fold).keys & 0xFFU;
                    ASSERT_EQ(ka < kb, ra < rb) << a << " " << b << " max " << maximum << " e5m2 " << e5m2;
                    ASSERT_EQ(ka == kb, ra == rb) << a << " " << b << " max " << maximum << " e5m2 " << e5m2;
                }
            }
            EXPECT_EQ(RaggedMergePath::raggedFp8ArgKeys(0x80U, fold) & 0xFFU,
                      RaggedMergePath::raggedFp8ArgKeys(0x00U, fold) & 0xFFU);
        }
    }
    uint64_t h = 1301;
    for (int trial = 0; trial < 20000; ++trial) {
        h = ThorImplementation::RaggedReductionAudit::mix(h);
        const Fp8ArgFold fold = fp8ArgFold((h >> 40) & 1U, (h >> 41) & 1U);
        uint32_t keys[4];
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t packed = static_cast<uint32_t>(ThorImplementation::RaggedReductionAudit::mix(h + w));
            keys[w] = RaggedMergePath::raggedFp8ArgKeys(packed, fold);
            for (uint32_t b = 0; b < 4; ++b) {
                ASSERT_EQ((keys[w] >> (8 * b)) & 0xFFU,
                          RaggedMergePath::raggedFp8ArgKeys((packed >> (8 * b)) & 0xFFU, fold) & 0xFFU);
            }
        }
        // Mark a random prefix and suffix of the rows (a tile's edge lanes), sometimes all of them.
        const uint32_t lo = static_cast<uint32_t>(h % 17), hi = lo + static_cast<uint32_t>((h >> 8) % (17 - lo));
        for (uint32_t k = 0; k < 16; ++k)
            if (k < lo || k >= hi) keys[k >> 2] |= 0xFFU << (8 * (k & 3U));
        const uint32_t first_field = 1 + static_cast<uint32_t>((h >> 16) % 497);
        uint32_t expected = 0xFFFFFFFFU;
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t c = (((keys[k >> 2] >> (8 * (k & 3U))) & 0xFFU) << 24) | ((first_field + k) << 1);
            expected = c < expected ? c : expected;
        }
        ASSERT_EQ(RaggedMergePath::raggedFp8ArgFold16(keys, first_field), expected) << "trial " << trial;
    }
}

// raggedF16ArgKeys orders every 16-bit pattern as f16ArgKeys2 does (both operations, FP16 and BF16): sorted by the
// reference key, the lean keys rise exactly where the reference keys rise. NaN at 0, -0 on +0, never 0xFFFF, each half
// keyed independently; raggedF16ArgFold8 is the smallest (key, row) of its 8 rows, marked rows losing.
TEST(RaggedKRWalk, ArgF16LeanKeysAndEightRowFold) {
    using namespace ThorImplementation::ReductionInternal;
    for (int maximum = 0; maximum < 2; ++maximum) {
        for (int bf16 = 0; bf16 < 2; ++bf16) {
            const F16ArgFold reference_fold = f16ArgFold(maximum != 0, bf16 != 0);
            const Fp8ArgFold fold{reference_fold.xor_mask, reference_fold.nan_bias};
            std::vector<std::pair<uint32_t, uint32_t>> keys;  // (reference, lean)
            for (uint32_t x = 0; x < 65536; ++x) {
                const uint32_t reference = f16ArgKeys2(x, reference_fold).keys & 0xFFFFU;
                const uint32_t lean = RaggedMergePath::raggedF16ArgKeys(x, fold) & 0xFFFFU;
                ASSERT_NE(lean, 0xFFFFU) << x;
                ASSERT_EQ(lean == 0, reference == 0) << "NaN " << x;
                ASSERT_EQ(RaggedMergePath::raggedF16ArgKeys(x << 16, fold) >> 16, lean) << x;  // the high half alike
                keys.emplace_back(reference, lean);
            }
            std::sort(keys.begin(), keys.end());
            for (size_t i = 1; i < keys.size(); ++i) {
                ASSERT_EQ(keys[i].first > keys[i - 1].first, keys[i].second > keys[i - 1].second)
                    << "max " << maximum << " bf16 " << bf16 << " reference " << keys[i].first;
                ASSERT_GE(keys[i].second, keys[i - 1].second);
            }
            EXPECT_EQ(RaggedMergePath::raggedF16ArgKeys(0x8000U, fold) & 0xFFFFU,
                      RaggedMergePath::raggedF16ArgKeys(0x0000U, fold) & 0xFFFFU);
        }
    }
    uint64_t h = 1311;
    for (int trial = 0; trial < 20000; ++trial) {
        h = ThorImplementation::RaggedReductionAudit::mix(h);
        const F16ArgFold reference_fold = f16ArgFold((h >> 40) & 1U, (h >> 41) & 1U);
        const Fp8ArgFold fold{reference_fold.xor_mask, reference_fold.nan_bias};
        uint32_t keys[4];
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t packed = static_cast<uint32_t>(ThorImplementation::RaggedReductionAudit::mix(h + w));
            keys[w] = RaggedMergePath::raggedF16ArgKeys(packed, fold);
            ASSERT_EQ(keys[w] & 0xFFFFU, RaggedMergePath::raggedF16ArgKeys(packed & 0xFFFFU, fold) & 0xFFFFU);
            ASSERT_EQ(keys[w] >> 16, RaggedMergePath::raggedF16ArgKeys(packed >> 16, fold) & 0xFFFFU);
        }
        const uint32_t lo = static_cast<uint32_t>(h % 9), hi = lo + static_cast<uint32_t>((h >> 8) % (9 - lo));
        for (uint32_t k = 0; k < 8; ++k)
            if (k < lo || k >= hi) keys[k >> 1] |= 0xFFFFU << (16 * (k & 1U));
        const uint32_t first_field = 1 + static_cast<uint32_t>((h >> 16) % 249);
        uint32_t expected = 0xFFFFFFFFU;
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t c = (((keys[k >> 1] >> (16 * (k & 1U))) & 0xFFFFU) << 16) | ((first_field + k) << 1);
            expected = c < expected ? c : expected;
        }
        ASSERT_EQ(RaggedMergePath::raggedF16ArgFold8(keys, first_field), expected) << "trial " << trial;
    }
}

// raggedFp32ArgKey orders FP32 patterns as Thor's ARG contract does (both operations): NaN first (key 0, every NaN
// equal), then by value, -0 equal to +0; never 0xFFFFFFFF. Checked on pairs drawn from specials, the neighbours of
// powers of two, random patterns and random patterns sharing high bits; the order is the one fp32ArgKey gives
// (Fp32ArgKey.cuh), whose keys differ only by one on negatives. raggedFp32ArgFold4 is the smallest (key, row) of its 4
// rows, marked rows losing; the pair records' layout.
TEST(RaggedKRWalk, ArgFp32LeanKeysFourRowFoldAndPairRecords) {
    using namespace ThorImplementation::ReductionInternal;
    const auto value_of = [](uint32_t bits) {
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    // -1: a before b; 0: tie; 1: b before a (argmin; argmax on the negated values).
    const auto order = [&](uint32_t a, uint32_t b, bool maximum) {
        const float x = value_of(a), y = value_of(b);
        if (std::isnan(x) || std::isnan(y)) return std::isnan(x) && std::isnan(y) ? 0 : (std::isnan(x) ? -1 : 1);
        const float u = maximum ? -x : x, v = maximum ? -y : y;
        return u < v ? -1 : (u > v ? 1 : 0);
    };
    std::vector<uint32_t> patterns = {0x00000000U, 0x80000000U, 0x00000001U, 0x80000001U, 0x007FFFFFU, 0x807FFFFFU,
                                      0x00800000U, 0x80800000U, 0x3F800000U, 0xBF800000U, 0x7F7FFFFFU, 0xFF7FFFFFU,
                                      0x7F800000U, 0xFF800000U, 0x7F800001U, 0xFF800001U, 0x7FC00000U, 0xFFC00000U,
                                      0x7FFFFFFFU, 0xFFFFFFFFU};
    for (uint32_t e = 0; e < 256; ++e) {
        for (uint32_t sign : {0U, 0x80000000U}) {
            patterns.push_back(sign | (e << 23));
            patterns.push_back(sign | (e << 23) | 1U);
            patterns.push_back(sign | (e << 23) | 0x7FFFFFU);
        }
    }
    const size_t structured = patterns.size();  // every pair of these is compared, the random ones' pairs sampled
    uint64_t h = 1313;
    for (int i = 0; i < 4000; ++i) {
        h = ThorImplementation::RaggedReductionAudit::mix(h);
        patterns.push_back(static_cast<uint32_t>(h));
        patterns.push_back((static_cast<uint32_t>(h >> 32) & 0xFFFF0000U) | (static_cast<uint32_t>(h) & 0xFFU));
    }
    for (int maximum = 0; maximum < 2; ++maximum) {
        const uint32_t xor_mask = maximum ? 0x80000000U : 0U;
        for (uint32_t a : patterns) {
            const uint32_t ka = RaggedMergePath::raggedFp32ArgKey(a, xor_mask);
            ASSERT_NE(ka, 0xFFFFFFFFU) << a;
            ASSERT_EQ(ka == 0, std::isnan(value_of(a))) << "NaN " << a;
        }
        for (size_t i = 0; i < patterns.size(); ++i) {
            // Every structured pair; each pattern against a seventh of the others.
            const bool all = i < structured;
            for (size_t j = all ? 0 : i % 7; j < patterns.size(); j += (all && j < structured) ? 1 : 7) {
                const uint32_t a = patterns[i], b = patterns[j];
                const uint32_t ka = RaggedMergePath::raggedFp32ArgKey(a, xor_mask);
                const uint32_t kb = RaggedMergePath::raggedFp32ArgKey(b, xor_mask);
                const int expected = order(a, b, maximum != 0);
                ASSERT_EQ(ka < kb ? -1 : (ka > kb ? 1 : 0), expected)
                    << "max " << maximum << " a " << std::hex << a << " b " << b;
            }
        }
    }
    for (int trial = 0; trial < 20000; ++trial) {
        h = ThorImplementation::RaggedReductionAudit::mix(h);
        uint32_t keys[4];
        for (uint32_t k = 0; k < 4; ++k) {
            const uint64_t x = ThorImplementation::RaggedReductionAudit::mix(h + k);
            // Ties are common: a few keys, or any key.
            keys[k] = (h >> 50) & 1U ? static_cast<uint32_t>(x % 3) * 0x40000000U : static_cast<uint32_t>(x);
            if (keys[k] == 0xFFFFFFFFU) keys[k] = 0;
        }
        const uint32_t lo = static_cast<uint32_t>(h % 5), hi = lo + static_cast<uint32_t>((h >> 8) % (5 - lo));
        for (uint32_t k = 0; k < 4; ++k)
            if (k < lo || k >= hi) keys[k] = 0xFFFFFFFFU;
        const uint32_t first_field = 1 + static_cast<uint32_t>((h >> 16) % 1000000);
        uint64_t expected = ~uint64_t{0};
        for (uint32_t k = 0; k < 4; ++k) {
            const uint64_t c = (uint64_t{keys[k]} << 32) | ((first_field + k) << 1);
            expected = c < expected ? c : expected;
        }
        ASSERT_EQ(RaggedMergePath::raggedFp32ArgFold4(keys, first_field), expected) << "trial " << trial;
    }
    // The pair records: 16-byte aligned arrays, CTA c of component k at k * stride + c, stride the grid rounded to 4.
    for (uint32_t grid : {1U, 3U, 4U, 5U, 170U, 4095U, 4096U}) {
        for (uint32_t D : {1U, 2U, 3U, 15U}) {
            const RaggedMergePath::RaggedArgPairRecordLayout layout = RaggedMergePath::raggedArgPairRecordLayout(grid, D);
            const uint64_t stride = (grid + 3U) / 4U * 4U;
            ASSERT_EQ(layout.stride, stride);
            ASSERT_EQ(layout.keys, 0U);
            ASSERT_EQ(layout.head_keys, 8U * stride);
            ASSERT_EQ(layout.head_rows, layout.head_keys + 4U * stride * D);
            ASSERT_EQ(layout.tail_keys, layout.head_rows + 8U * stride * D);
            ASSERT_EQ(layout.tail_rows, layout.tail_keys + 4U * stride * D);
            ASSERT_EQ(layout.bytes, layout.tail_rows + 8U * stride * D);
            for (uint64_t at : {layout.head_keys, layout.head_rows, layout.tail_keys, layout.tail_rows, layout.bytes})
                ASSERT_EQ(at % 16U, 0U) << grid << " " << D;
        }
    }
    // The local words' stores: the CTA's first row added, the identity the sentinel / the pair identity.
    const uint64_t word = (uint64_t{0x80001234U} << 32) | (uint64_t{77} << 1);
    EXPECT_EQ(RaggedMergePath::raggedArgLocalOutputIndex(word, 1000, 3, 2, 8), (1000U + 77U) * 3U + 2U);
    EXPECT_EQ(RaggedMergePath::raggedArgLocalOutputIndex(~uint64_t{0}, 1000, 3, 2, 4), 0xFFFFFFFFU);
    EXPECT_EQ(RaggedMergePath::raggedArgLocalWordGlobalRow(word, uint64_t{1} << 40), (uint64_t{1} << 40) + 77U);
    EXPECT_EQ(RaggedMergePath::raggedArgLocalWordKey(word), 0x80001234U);
    EXPECT_EQ(RaggedMergePath::raggedArgLocalWordGlobalRow(~uint64_t{0}, 5), ~uint64_t{0});
    EXPECT_EQ(RaggedMergePath::raggedArgLocalWordKey(~uint64_t{0}), 0xFFFFFFFFU);
    EXPECT_EQ(RaggedMergePath::raggedArgPairOutputIndex(~uint64_t{0}, 3, 1, 8), ~uint64_t{0});
    EXPECT_EQ(RaggedMergePath::raggedArgPairOutputIndex(9, 3, 1, 4), 28U);
}
