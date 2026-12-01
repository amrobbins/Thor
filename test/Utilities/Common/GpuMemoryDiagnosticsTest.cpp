#include "Utilities/Common/GpuMemoryDiagnostics.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <sstream>
#include <string>

using namespace ThorImplementation;

TEST(GpuMemoryDiagnostics, FormatsByteCountsForPlacementLogs) {
    EXPECT_EQ(formatGpuMemoryBytes(0), "0 B (0.00 B)");
    EXPECT_EQ(formatGpuMemoryBytes(1024), "1024 B (1.00 KiB)");
    EXPECT_EQ(formatGpuMemoryBytes(3ULL * 1024ULL * 1024ULL), "3145728 B (3.00 MiB)");
    EXPECT_EQ(formatGpuMemoryBytes(2ULL * 1024ULL * 1024ULL * 1024ULL), "2147483648 B (2.00 GiB)");
}

TEST(GpuMemoryDiagnostics, AllocationContextNestsAndRestoresWithoutSentinelState) {
    EXPECT_TRUE(currentGpuAllocationContext().empty());
    {
        ScopedGpuAllocationContext outer("attention backward workspace");
        EXPECT_EQ(currentGpuAllocationContext(), "attention backward workspace");
        {
            ScopedGpuAllocationContext inner("nested allocation");
            EXPECT_EQ(currentGpuAllocationContext(), "nested allocation");
        }
        EXPECT_EQ(currentGpuAllocationContext(), "attention backward workspace");
    }
    EXPECT_TRUE(currentGpuAllocationContext().empty());
}

TEST(GpuMemoryDiagnostics, PlacementSummaryLeavesReleasedWorkspaceOutOfTheHeldTotal) {
    const char* previous = std::getenv("THOR_MEMORY_DIAGNOSTICS");
    const std::string saved = previous == nullptr ? std::string() : std::string(previous);
    setenv("THOR_MEMORY_DIAGNOSTICS", "1", 1);

    testing::internal::CaptureStdout();
    {
        // No GPUs: only the workspace lines print, so the test needs no device.
        GpuMemoryDiagnosticsPlacementSession session("release_accounting_test", {});
        reportGpuWorkspaceAllocationRequest("release_test_category", 0, 10ULL << 20, "a private stage buffer");
        reportGpuWorkspaceRelease("release_test_category", 0, 4ULL << 20);
        reportGpuWorkspaceRelease("release_test_category", 0, 0);
    }
    const std::string output = testing::internal::GetCapturedStdout();

    if (previous == nullptr) {
        unsetenv("THOR_MEMORY_DIAGNOSTICS");
    } else {
        setenv("THOR_MEMORY_DIAGNOSTICS", saved.c_str(), 1);
    }

    EXPECT_NE(output.find("category=release_test_category count=1"), std::string::npos) << output;
    EXPECT_NE(output.find("released=" + formatGpuMemoryBytes(4ULL << 20)), std::string::npos) << output;
    EXPECT_NE(output.find("held=" + formatGpuMemoryBytes(6ULL << 20)), std::string::npos) << output;
}

TEST(GpuMemoryDiagnostics, ReleaseOutsideAPlacementSessionIsIgnored) {
    EXPECT_NO_THROW(reportGpuWorkspaceRelease("no_session", 0, 1ULL << 20));
}

TEST(GpuMemoryDiagnostics, CensusGroupsHeldTensorsByContextAndShape) {
    const char* previous = std::getenv("THOR_MEMORY_DIAGNOSTICS");
    const std::string saved = previous == nullptr ? std::string() : std::string(previous);
    setenv("THOR_MEMORY_DIAGNOSTICS", "1", 1);

    int first = 0;
    int second = 0;
    int third = 0;
    testing::internal::CaptureStdout();
    {
        GpuMemoryDiagnosticsPlacementSession session("census_test_placement", {});
        {
            ScopedGpuAllocationContext context("census_test_category: one\nline two");
            reportGpuTensorAllocation(0, &first, 1ULL << 20, "fp32", {512, 512});
            reportGpuTensorAllocation(0, &second, 1ULL << 20, "fp32", {512, 512});
        }
        reportGpuTensorAllocation(0, &third, 4096, "bf16", {2048});
        reportGpuTensorFree(&second);
        reportGpuTensorFree(&second);  // already freed: ignored
    }
    const std::string output = testing::internal::GetCapturedStdout();

    if (previous == nullptr) {
        unsetenv("THOR_MEMORY_DIAGNOSTICS");
    } else {
        setenv("THOR_MEMORY_DIAGNOSTICS", saved.c_str(), 1);
    }

    EXPECT_NE(output.find("group=\"census_test_category | fp32 [512,512]\" count=2 held_count=1"), std::string::npos)
        << output;
    EXPECT_NE(output.find("held=" + formatGpuMemoryBytes(1ULL << 20)), std::string::npos) << output;
    EXPECT_NE(output.find("group=\"census_test_placement | bf16 [2048]\" count=1 held_count=1"), std::string::npos)
        << output;
}

TEST(GpuMemoryDiagnostics, CensusOutsideAPlacementSessionIsIgnored) {
    int address = 0;
    EXPECT_NO_THROW(reportGpuTensorAllocation(0, &address, 64, "fp32", {16}));
    EXPECT_NO_THROW(reportGpuTensorFree(&address));
}

namespace {

// Runs `body` inside a placement session with THOR_MEMORY_DIAGNOSTICS=`mode` and returns what the session printed.
template <typename Body>
std::string censusOutput(const char* mode, const char* context, Body body) {
    const char* previous = std::getenv("THOR_MEMORY_DIAGNOSTICS");
    const std::string saved = previous == nullptr ? std::string() : std::string(previous);
    setenv("THOR_MEMORY_DIAGNOSTICS", mode, 1);
    testing::internal::CaptureStdout();
    {
        GpuMemoryDiagnosticsPlacementSession session(context, {});
        body();
    }
    std::string output = testing::internal::GetCapturedStdout();
    if (previous == nullptr) {
        unsetenv("THOR_MEMORY_DIAGNOSTICS");
    } else {
        setenv("THOR_MEMORY_DIAGNOSTICS", saved.c_str(), 1);
    }
    return output;
}

}  // namespace

TEST(GpuMemoryDiagnostics, CensusTotalsHeldBytesByLabelAndFollowsARelabel) {
    int a = 0;
    int b = 0;
    int c = 0;
    int notHeld = 0;
    const std::string output = censusOutput("1", "census_label_test", [&]() {
        {
            ScopedGpuAllocationContext label("forward_plan: CustomLayer<FullyConnected>");
            reportGpuTensorAllocation(0, &a, 1ULL << 20, "fp32", {512, 512});
            reportGpuTensorAllocation(0, &b, 1ULL << 20, "fp32", {512, 512});
            reportGpuTensorAllocation(0, &c, 1ULL << 20, "fp32", {512, 512});
        }
        relabelGpuTensor(&a, "retained_forward");
        relabelGpuTensor(&notHeld, "retained_forward");  // not held: ignored
        reportGpuTensorFree(&c);
        reportGpuModuleLoad(2LL << 20);
        reportGpuModuleLoad(0);
    });

    EXPECT_NE(output.find("label=\"forward_plan\" held_count=1 held=" + formatGpuMemoryBytes(1ULL << 20)),
              std::string::npos)
        << output;
    EXPECT_NE(output.find("label=\"retained_forward\" held_count=1 held=" + formatGpuMemoryBytes(1ULL << 20)),
              std::string::npos)
        << output;
    EXPECT_NE(output.find("group=\"retained_forward | fp32 [512,512]\" count=1 held_count=1"), std::string::npos)
        << output;
    EXPECT_NE(output.find("group=\"forward_plan | fp32 [512,512]\" count=2 held_count=1"), std::string::npos) << output;
    EXPECT_NE(output.find("thor_module_loads=2 thor_module_bytes=" + std::to_string(2LL << 20)), std::string::npos)
        << output;
}

namespace {

// Distinct call sites for the trace test. noinline and the empty asm after each call keep every frame (no inlining,
// no tail call); the nop in B keeps the compiler from folding the two sites into one function.
__attribute__((noinline)) void censusLeafAllocation(int* address, uint64_t elements) {
    reportGpuTensorAllocation(0, address, 4 * elements, "fp32", {elements});
    asm volatile("");
}
__attribute__((noinline)) void censusSiteA(int* address) {
    censusLeafAllocation(address, 1024);
    asm volatile("");
}
__attribute__((noinline)) void censusSiteB(int* address) {
    asm volatile("nop");
    censusLeafAllocation(address, 1024);
    asm volatile("");
}

}  // namespace

TEST(GpuMemoryDiagnostics, CensusTraceSplitsAShapeByCallSite) {
    int first = 0;
    int second = 0;
    int third = 0;
    const std::string output = censusOutput("trace", "census_site_test", [&]() {
        // One call instruction per site: a site is the whole call path, as a layer loop's is. The asm hides the count
        // from the compiler, so the loop is not unrolled into two call instructions.
        int* const addresses[] = {&first, &second};
        for (int i = 0; i < 2; ++i) {
            asm volatile("" : "+r"(i));
            censusSiteA(addresses[i]);
        }
        censusSiteB(&third);
    });

    // Two call sites: one group of two allocations and one of one, each with its own site= suffix.
    int groupsOfTwo = 0;
    int groupsOfOne = 0;
    std::istringstream lines(output);
    for (std::string line; std::getline(lines, line);) {
        if (line.find("census: context=") == std::string::npos ||
            line.find("group=\"census_site_test | fp32 [1024] site=") == std::string::npos)
            continue;
        groupsOfTwo += line.find("count=2 held_count=2") != std::string::npos;
        groupsOfOne += line.find("count=1 held_count=1") != std::string::npos;
    }
    EXPECT_EQ(groupsOfTwo, 1) << output;
    EXPECT_EQ(groupsOfOne, 1) << output;
    EXPECT_NE(output.find("census frame: group=\"census_site_test | fp32 [1024] site="), std::string::npos) << output;
    EXPECT_NE(output.find("label=\"census_site_test\" held_count=3"), std::string::npos) << output;
}

TEST(GpuMemoryDiagnostics, RelabelAndModuleLoadOutsideAPlacementSessionAreIgnored) {
    int address = 0;
    EXPECT_NO_THROW(relabelGpuTensor(&address, "retained_forward"));
    EXPECT_NO_THROW(reportGpuModuleLoad(1LL << 20));
    ScopedGpuModuleLoadMeasurement measurement;
}
