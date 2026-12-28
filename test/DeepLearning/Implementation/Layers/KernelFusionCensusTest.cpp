// What KernelFusionCensus makes of a pass's launches: which tensor goes from which launch to which, how much one kernel in
// place of two would save, and what a backward says of the forward before it. Addresses only: no GPU.

#include "DeepLearning/Implementation/Layers/KernelFusionCensus.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ThorImplementation {
namespace {

using Reach = KernelFusionCensus::Reach;
using Launch = KernelFusionCensus::Launch;
using Verdict = KernelFusionCensus::Verdict;

constexpr uint64_t kBytes = 1000;

Launch launch(const std::string& name, const std::vector<uintptr_t>& reads, const std::vector<uintptr_t>& writes) {
    Launch made{name, {}, {}};
    for (const uintptr_t address : reads) made.reads.push_back({address, kBytes});
    for (const uintptr_t address : writes) made.writes.push_back({address, kBytes});
    return made;
}

Verdict refused(size_t, size_t, size_t) { return {Reach::Refused, "so"}; }

TEST(KernelFusionCensus, ATensorCountsOnceWithTheReaderThatCouldJoinItsWriter) {
    KernelFusionCensus census;
    // One writes 0x1000, which two and three read; two's 0x2000 goes to three alone; three's goes nowhere.
    const std::vector<Launch> launches = {launch("one", {0x9000}, {0x1000}), launch("two", {0x1000}, {0x2000}), launch("three", {0x1000, 0x2000}, {0x3000})};
    const auto between = [](size_t writer, size_t reader, size_t readers) -> Verdict {
        EXPECT_EQ(readers, writer == 0 ? 2u : 1u);
        if (writer == 1) return {Reach::Fused, {}};
        return reader == 1 ? Verdict{Reach::NotOffered, "far"} : Verdict{Reach::SeveralReaders, "near"};
    };
    census.add(LayerPass::Evaluation, launches, between);
    census.add(LayerPass::Backward, launches, between);
    ASSERT_EQ(census.passes().size(), 2u);
    // What a forward's writer runs into is the first to read the tensor.
    EXPECT_EQ(census.passes().front().passages.at(0).read_by, "two");
    EXPECT_EQ(census.passes().front().passages.at(0).verdict.why, "far");
    const KernelFusionCensus::Pass& pass = census.passes().back();
    EXPECT_EQ(pass.launches, 3u);
    EXPECT_EQ(pass.bytes, 7 * kBytes);
    ASSERT_EQ(pass.passages.size(), 2u);
    EXPECT_EQ(pass.passages[0].written_by, "one");
    EXPECT_EQ(pass.passages[0].read_by, "three");
    EXPECT_EQ(pass.passages[0].verdict.why, "near");
    EXPECT_EQ(pass.passages[0].readers, 2u);
    EXPECT_EQ(pass.passages[0].saves(), kBytes);  // the other reader still needs it written
    EXPECT_EQ(pass.passages[1].read_by, "three");
    EXPECT_EQ(pass.passages[1].saves(), 2 * kBytes);
    EXPECT_EQ(pass.moves(), 5 * kBytes);  // one fused passage: its write and its read are gone
}

// Of a read, what a cache holds since the write is not the memory's; of a write, all is.
TEST(KernelFusionCensus, WhatTheCacheServesIsNotTheMemorys) {
    KernelFusionCensus census;
    // One's tensor is read by two, after another launch; two's by three at once.
    census.add(LayerPass::Evaluation, {launch("one", {}, {0x1000}), launch("other", {0x7000}, {0x8000}), launch("two", {0x1000}, {0x2000}), launch("three", {0x2000}, {0x3000})}, refused);
    const std::vector<KernelFusionCensus::Passage>& passages = census.passes().front().passages;
    ASSERT_EQ(passages.size(), 2u);
    EXPECT_EQ(passages[0].since, 2 * kBytes);  // the other launch's two
    EXPECT_EQ(passages[0].savesOfMemory(3 * kBytes), kBytes);
    EXPECT_EQ(passages[0].savesOfMemory(3 * kBytes - 1), 2 * kBytes);
    EXPECT_EQ(passages[1].since, kBytes / 2);  // on the average half of what two reads comes between
    EXPECT_EQ(passages[1].savesOfMemory(2 * kBytes), kBytes);
    EXPECT_EQ(passages[1].savesOfMemory(kBytes), 2 * kBytes);
}

TEST(KernelFusionCensus, WhatABackwardReadsOfItsForwardIsKept) {
    KernelFusionCensus census;
    census.add(LayerPass::Training, {launch("one", {}, {0x1000}), launch("two", {0x1000}, {0x2000}), launch("three", {0x2000}, {0x3000})}, refused);
    EXPECT_FALSE(census.passes()[0].passages[0].kept);
    census.add(LayerPass::Backward, {launch("three'", {0x2000}, {0x5000}), launch("two'", {0x5000}, {0x6000})}, refused);
    const std::vector<KernelFusionCensus::Passage>& forward = census.passes()[0].passages;
    ASSERT_EQ(forward.size(), 2u);
    EXPECT_FALSE(forward[0].kept);
    EXPECT_TRUE(forward[1].kept);
    EXPECT_EQ(forward[1].readers, 1u);  // of its own pass
    EXPECT_EQ(forward[1].saves(), kBytes);
    ASSERT_EQ(census.passes()[1].passages.size(), 1u);  // what comes from the forward is none of the backward's
    // The next forward starts afresh.
    census.add(LayerPass::Evaluation, {launch("four", {0x2000}, {0x4000})}, refused);
    EXPECT_TRUE(census.passes()[2].passages.empty());
}

TEST(KernelFusionCensus, AMemoryIsTheLastTensorWrittenThere) {
    KernelFusionCensus census;
    // Gradients take turns in 0x1000; the last launch reads a part of the second, and one that writes where it reads.
    census.add(LayerPass::Backward,
               {launch("one", {}, {0x1000}), launch("two", {0x1000}, {0x2000}), launch("three", {0x2000}, {0x1000}), launch("four", {0x1000}, {0x1000}), launch("five", {0x1100}, {})}, refused);
    const std::vector<KernelFusionCensus::Passage>& passages = census.passes().front().passages;
    ASSERT_EQ(passages.size(), 4u);
    const std::vector<std::pair<std::string, std::string>> want = {{"one", "two"}, {"two", "three"}, {"three", "four"}, {"four", "five"}};
    for (size_t p = 0; p < want.size(); ++p) {
        EXPECT_EQ(passages[p].written_by, want[p].first);
        EXPECT_EQ(passages[p].read_by, want[p].second);
        EXPECT_EQ(passages[p].readers, 1u);
    }
}

// A concatenation's inputs each go to a part of its tensor, and in the backward each comes from its part.
TEST(KernelFusionCensus, TheLaunchesOfATensorsPartsAreEachOneOfThem) {
    KernelFusionCensus census;
    const std::vector<Launch> forward = {{"left", {}, {{0x1000, 300}}}, {"right", {}, {{0x1000 + 300, 700}}}, launch("after", {0x1000}, {})};
    census.add(LayerPass::Evaluation, forward, refused);
    const std::vector<KernelFusionCensus::Passage>& joined = census.passes().front().passages;
    ASSERT_EQ(joined.size(), 2u);
    EXPECT_EQ(joined[0].written_by, "left");
    EXPECT_EQ(joined[0].saves(), 600u);
    EXPECT_EQ(joined[1].written_by, "right");
    EXPECT_EQ(joined[1].saves(), 1400u);
    const std::vector<Launch> backward = {launch("after'", {}, {0x5000}), {"left'", {{0x5000, 300}}, {}}, {"right'", {{0x5000 + 300, 700}}, {}}};
    census.add(LayerPass::Backward, backward, refused);
    const std::vector<KernelFusionCensus::Passage>& split = census.passes().back().passages;
    ASSERT_EQ(split.size(), 1u);
    EXPECT_EQ(split[0].readers, 2u);
    EXPECT_EQ(split[0].saves(), 2 * kBytes);
}

TEST(KernelFusionCensus, IsKeptWhileAScopeIsAlive) {
    EXPECT_FALSE(ScopedKernelFusionCensus::active());
    {
        const ScopedKernelFusionCensus outer;
        { const ScopedKernelFusionCensus inner; }
        EXPECT_TRUE(ScopedKernelFusionCensus::active());
    }
    EXPECT_FALSE(ScopedKernelFusionCensus::active());
}

}  // namespace
}  // namespace ThorImplementation
