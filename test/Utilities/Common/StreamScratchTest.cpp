#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"

#include "cuda_runtime.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

using namespace ThorImplementation;

namespace {

bool gpuAvailable() { return MachineEvaluator::instance().getNumGpus() > 0; }

constexpr uint64_t KiB = 1ULL << 10;
constexpr uint64_t MiB = 1ULL << 20;

}  // namespace

TEST(StreamScratch, ZeroByteLeaseAllocatesNothing) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    Stream stream(0);

    Stream::ScratchLease lease = stream.leaseScratch(0, "test");
    EXPECT_FALSE(lease.active());
    EXPECT_EQ(lease.pointer(), nullptr);
    EXPECT_EQ(stream.scratchCapacityBytes(), 0u);
    EXPECT_EQ(stream.scratchPointer(), nullptr);
    EXPECT_EQ(stream.scratchLeaseCount(), 0u);
    EXPECT_EQ(stream.scratchAllocationCount(), 0u);
}

TEST(StreamScratch, LeasesShareOneBufferSizedForTheLargestAndFreeItWithTheLast) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    Stream stream(0);

    std::optional<Stream::ScratchLease> small = stream.leaseScratch(4096, "test", "small");
    ASSERT_TRUE(small->active());
    EXPECT_TRUE(small->belongsTo(stream));
    EXPECT_EQ(small->bytes(), 4096u);
    EXPECT_EQ(stream.scratchCapacityBytes(), 64 * KiB) << "below 16 MiB, capacity rounds up to 64 KiB";
    EXPECT_NE(stream.scratchPointer(), nullptr);
    EXPECT_EQ(small->pointer(), stream.scratchPointer());
    EXPECT_EQ(stream.scratchAllocationCount(), 1u);

    std::optional<Stream::ScratchLease> large = stream.leaseScratch(3 * MiB + 1, "test", "large");
    EXPECT_EQ(stream.scratchCapacityBytes(), 3 * MiB + 64 * KiB);
    EXPECT_EQ(stream.scratchAllocationCount(), 2u);
    EXPECT_EQ(large->pointer(), stream.scratchPointer());
    EXPECT_EQ(small->pointer(), stream.scratchPointer()) << "an earlier lease follows the buffer when it grows";
    EXPECT_EQ(stream.scratchRequiredBytes(), 3 * MiB + 1);
    EXPECT_EQ(stream.scratchLeaseCount(), 2u);

    std::optional<Stream::ScratchLease> middle = stream.leaseScratch(2 * MiB, "test", "fits");
    EXPECT_EQ(stream.scratchAllocationCount(), 2u) << "a lease that fits must not reallocate";
    EXPECT_EQ(stream.scratchLeaseCount(), 3u);

    large.reset();
    EXPECT_EQ(stream.scratchCapacityBytes(), 3 * MiB + 64 * KiB) << "the buffer does not shrink while leases remain";
    EXPECT_EQ(stream.scratchRequiredBytes(), 2 * MiB);
    EXPECT_EQ(stream.scratchLeaseCount(), 2u);

    small.reset();
    middle.reset();
    EXPECT_EQ(stream.scratchLeaseCount(), 0u);
    EXPECT_EQ(stream.scratchCapacityBytes(), 0u);
    EXPECT_EQ(stream.scratchPointer(), nullptr);
    EXPECT_EQ(stream.scratchRequiredBytes(), 0u);
}

TEST(StreamScratch, CapacityRoundsTo64KiBBelow16MiBAnd1MiBAbove) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    Stream stream(0);
    std::optional<Stream::ScratchLease> lease = stream.leaseScratch(16640, "test");
    EXPECT_EQ(stream.scratchCapacityBytes(), 64 * KiB);
    lease = stream.leaseScratch(20 * MiB + 1, "test");
    EXPECT_EQ(stream.scratchCapacityBytes(), 21 * MiB);
}

TEST(StreamScratch, MovingALeaseKeepsOneClaim) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    Stream stream(0);

    Stream::ScratchLease first = stream.leaseScratch(MiB, "test");
    Stream::ScratchLease second = std::move(first);
    EXPECT_FALSE(first.active());
    EXPECT_TRUE(second.active());
    EXPECT_EQ(stream.scratchLeaseCount(), 1u);

    Stream::ScratchLease third = stream.leaseScratch(MiB, "test");
    EXPECT_EQ(stream.scratchLeaseCount(), 2u);
    third = std::move(second);
    EXPECT_EQ(stream.scratchLeaseCount(), 1u) << "move assignment releases the overwritten lease";

    third.release();
    EXPECT_FALSE(third.active());
    EXPECT_EQ(stream.scratchCapacityBytes(), 0u);
}

TEST(StreamScratch, GrowthWaitsForWorkQueuedOnTheOldBuffer) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    Stream stream(0);

    Stream::ScratchLease small = stream.leaseScratch(8 * MiB, "test");
    for (int i = 0; i < 16; ++i) {
        ASSERT_EQ(cudaMemsetAsync(small.pointer(), i, small.bytes(), stream.getStream()), cudaSuccess);
    }
    // The memsets above are still queued; growth must let them finish before freeing their buffer.
    Stream::ScratchLease large = stream.leaseScratch(64 * MiB, "test");
    ASSERT_EQ(cudaMemsetAsync(large.pointer(), 0x5a, large.bytes(), stream.getStream()), cudaSuccess);
    stream.synchronize();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    unsigned char last = 0;
    ASSERT_EQ(cudaMemcpyAsync(&last,
                              static_cast<unsigned char*>(large.pointer()) + large.bytes() - 1,
                              1,
                              cudaMemcpyDeviceToHost,
                              stream.getStream()),
              cudaSuccess);
    stream.synchronize();
    EXPECT_EQ(last, 0x5a);
}

TEST(StreamScratch, StreamsDoNotShareScratch) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    Stream streamA(0);
    Stream streamB(0);

    Stream::ScratchLease a = streamA.leaseScratch(MiB, "test");
    Stream::ScratchLease b = streamB.leaseScratch(MiB, "test");
    EXPECT_NE(a.pointer(), b.pointer());
    EXPECT_TRUE(a.belongsTo(streamA));
    EXPECT_FALSE(a.belongsTo(streamB));
    EXPECT_EQ(streamA.scratchLeaseCount(), 1u);
    EXPECT_EQ(streamB.scratchLeaseCount(), 1u);
}

TEST(StreamScratch, ALeaseOutlivesTheStreamHandleItCameFrom) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    std::optional<Stream> stream(Stream(0));
    const uint64_t id = stream->getId();
    Stream::ScratchLease lease = stream->leaseScratch(MiB, "test");
    stream.reset();

    EXPECT_EQ(lease.streamId(), id);
    EXPECT_NE(lease.pointer(), nullptr);
    lease.release();
    EXPECT_FALSE(lease.active());
}

TEST(StageScratch, EmptyBindingHasNoBuffer) {
    StageScratch scratch;
    EXPECT_TRUE(scratch.empty());
    EXPECT_FALSE(scratch.isLeased());
    EXPECT_EQ(scratch.identity(), 0u);
    EXPECT_EQ(scratch.leaseStreamId(), 0u);
    if (gpuAvailable()) {
        Stream stream(0);
        EXPECT_EQ(scratch.pointerFor(stream, "test"), nullptr);
        EXPECT_TRUE(StageScratch::leased(stream, 0, "test").empty());
        EXPECT_EQ(stream.scratchLeaseCount(), 0u);
    }
}

TEST(StageScratch, LeasedBindingRunsOnlyOnItsStreamAndFollowsGrowth) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stage scratch test requires a GPU";
    Stream stream(0);
    Stream other(0);

    StageScratch first = StageScratch::leased(stream, 2 * MiB, "test", "first stage");
    StageScratch second = StageScratch::leased(stream, 6 * MiB, "test", "second stage");
    EXPECT_TRUE(first.isLeased());
    EXPECT_EQ(first.leaseStreamId(), stream.getId());
    EXPECT_EQ(stream.scratchLeaseCount(), 2u);
    EXPECT_EQ(first.pointerFor(stream, "first"), stream.scratchPointer());
    EXPECT_EQ(second.pointerFor(stream, "second"), stream.scratchPointer());
    EXPECT_EQ(first.identity(), reinterpret_cast<uintptr_t>(stream.scratchPointer()));
    EXPECT_THROW((void)first.pointerFor(other, "first"), std::runtime_error);

    StageScratch copy = first;
    EXPECT_EQ(stream.scratchLeaseCount(), 2u) << "copies share one binding and one lease";
}

TEST(StageScratch, LeasedBindingRefusesStreamCapture) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stage scratch test requires a GPU";
    Stream stream(0);
    StageScratch scratch = StageScratch::leased(stream, MiB, "test");

    ASSERT_EQ(cudaStreamBeginCapture(stream.getStream(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    bool threw = false;
    try {
        (void)scratch.pointerFor(stream, "captured stage");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream.getStream(), &graph), cudaSuccess);
    if (graph != nullptr) {
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
    EXPECT_TRUE(threw) << "a graph would keep a leased address that later leases may move";
}

TEST(StageScratch, PrivatizeReplacesTheLeaseInEveryCopy) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stage scratch test requires a GPU";
    Stream stream(0);
    Stream other(0);
    StageScratch stays = StageScratch::leased(stream, MiB, "test", "stays leased");
    StageScratch scratch = StageScratch::leased(stream, 3 * MiB, "test", "will be captured");
    StageScratch copy = scratch;
    EXPECT_EQ(stream.scratchLeaseCount(), 2u);

    copy.privatize("test_graph_capture");
    EXPECT_FALSE(scratch.isLeased());
    EXPECT_EQ(scratch.bytes(), 3 * MiB);
    EXPECT_EQ(stream.scratchLeaseCount(), 1u);
    void* private_buffer = scratch.pointerFor(stream, "privatized");
    EXPECT_NE(private_buffer, nullptr);
    EXPECT_NE(private_buffer, stream.scratchPointer());
    EXPECT_EQ(copy.pointerFor(other, "privatized"), private_buffer) << "a private buffer may run on any stream";
    EXPECT_EQ(scratch.identity(), reinterpret_cast<uintptr_t>(private_buffer));

    ASSERT_EQ(cudaStreamBeginCapture(stream.getStream(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
    void* captured = nullptr;
    EXPECT_NO_THROW(captured = scratch.pointerFor(stream, "privatized"));
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream.getStream(), &graph), cudaSuccess);
    if (graph != nullptr) {
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
    EXPECT_EQ(captured, private_buffer);

    EXPECT_TRUE(stays.isLeased());
    EXPECT_EQ(stays.pointerFor(stream, "stays"), stream.scratchPointer());
}

TEST(StreamScratch, LeaseTensorCoversTheWholeBufferAndNamesItsStream) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stream scratch test requires a GPU";
    Stream stream(0);
    Stream::ScratchLease lease = stream.leaseScratch(3 * MiB + 5, "test");
    const Tensor tensor = lease.tensor();
    EXPECT_EQ(tensor.getDataType(), DataType::UINT8);
    EXPECT_EQ(tensor.getArraySizeInBytes(), stream.scratchCapacityBytes());
    EXPECT_EQ(tensor.getMemPtr<void>(), stream.scratchPointer());
    EXPECT_EQ(lease.stream(), stream);
}

TEST(StageScratch, BindToStreamSwapsAPrivateBufferForALease) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stage scratch test requires a GPU";
    Stream stream(0);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);
    StageScratch scratch = StageScratch::privateBuffer(gpu, 2 * MiB, "test", "stage");
    EXPECT_FALSE(scratch.isLeased());
    const std::optional<Tensor> before = scratch.tensorFor(stream, "stage");
    ASSERT_TRUE(before.has_value());
    EXPECT_GE(before->getArraySizeInBytes(), 2 * MiB);

    scratch.bindToStream(stream);
    EXPECT_TRUE(scratch.isLeased());
    EXPECT_EQ(scratch.leaseStreamId(), stream.getId());
    EXPECT_EQ(stream.scratchLeaseCount(), 1u);
    const std::optional<Tensor> after = scratch.tensorFor(stream, "stage");
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(after->getMemPtr<void>(), stream.scratchPointer());

    scratch.bindToStream(stream);
    EXPECT_EQ(stream.scratchLeaseCount(), 1u) << "binding twice keeps one lease";
}

TEST(StageScratch, ALeasedStageRunOnAnotherStreamUsesAPrivateBufferMadeOnFirstUse) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stage scratch test requires a GPU";
    Stream stream(0);
    Stream other(0);
    StageScratch scratch = StageScratch::leased(stream, 2 * MiB, "test");

    const std::optional<Tensor> elsewhere = scratch.tensorFor(other, "stage");
    ASSERT_TRUE(elsewhere.has_value());
    EXPECT_GE(elsewhere->getArraySizeInBytes(), 2 * MiB);
    EXPECT_NE(elsewhere->getMemPtr<void>(), stream.scratchPointer());
    EXPECT_EQ(other.scratchLeaseCount(), 0u) << "it never leases the other stream's scratch";
    EXPECT_EQ(scratch.tensorFor(other, "stage")->getMemPtr<void>(), elsewhere->getMemPtr<void>()) << "made once";

    EXPECT_TRUE(scratch.isLeased());
    EXPECT_EQ(scratch.tensorFor(stream, "stage")->getMemPtr<void>(), stream.scratchPointer());
    EXPECT_THROW((void)scratch.pointerFor(other, "pinned stage"), std::runtime_error)
        << "pointerFor is for pinned stages and still refuses another stream";
}

TEST(StageScratch, EnsureBytesGrowsALeaseOrAPrivateBuffer) {
    if (!gpuAvailable())
        GTEST_SKIP() << "Stage scratch test requires a GPU";
    Stream stream(0);
    const TensorPlacement gpu(TensorPlacement::MemDevices::GPU, 0);

    StageScratch fresh;
    fresh.ensureBytes(gpu, MiB, "test");
    EXPECT_EQ(fresh.bytes(), MiB);
    EXPECT_FALSE(fresh.isLeased());
    fresh.ensureBytes(gpu, MiB / 2, "test");
    EXPECT_EQ(fresh.bytes(), MiB) << "never shrinks";

    StageScratch leased = StageScratch::leased(stream, MiB, "test");
    leased.ensureBytes(gpu, 5 * MiB, "test");
    EXPECT_TRUE(leased.isLeased());
    EXPECT_EQ(leased.bytes(), 5 * MiB);
    EXPECT_EQ(stream.scratchLeaseCount(), 1u) << "the larger lease replaces the smaller";
    EXPECT_GE(stream.scratchCapacityBytes(), 5 * MiB);
    EXPECT_EQ(leased.tensorFor(stream, "stage")->getMemPtr<void>(), stream.scratchPointer());
}
