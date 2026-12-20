#include "Utilities/Expression/PlanAudit.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using namespace ThorImplementation;

// The plan audit (PlanAudit.h) on plans written out by hand: each check finds the pattern it is for, and does not
// fire on the plan without it.

namespace {

StageTensorDiagnostic tensor(uintptr_t address, std::vector<uint64_t> dims = {64, 48}) {
    StageTensorDiagnostic t;
    t.role = "t";
    uint64_t elements = 1;
    for (uint64_t d : dims)
        elements *= d;
    t.dims = std::move(dims);
    t.dtype = DataType::BF16;
    t.address = address;
    t.bytes = elements * 2;
    return t;
}

StageIoDiagnostic stage(std::string detail, uintptr_t executable, std::vector<StageTensorDiagnostic> reads,
                        std::vector<StageTensorDiagnostic> writes) {
    StageIoDiagnostic io;
    io.detail = std::move(detail);
    io.executable = executable;
    io.reads = std::move(reads);
    io.writes = std::move(writes);
    return io;
}

size_t countOf(const std::vector<std::string>& findings, const std::string& check) {
    return static_cast<size_t>(std::count_if(findings.begin(), findings.end(), [&](const std::string& line) {
        return line.rfind("THOR_PLAN_AUDIT " + check + " ", 0) == 0;
    }));
}

}  // namespace

// The backward 2252 found: the activation gradient written twice, once for the GEMMs and once for the bias reduction.
TEST(PlanAudit, FindsAStageThatRepeatsAnother) {
    PlanAuditInput plan;
    plan.stage_kinds = {"FusedKernel", "Matmul", "Matmul", "FusedKernel", "Reduction"};
    plan.stages = {
        stage("kernel", 7, {tensor(100), tensor(200)}, {tensor(300)}),
        stage("MATMUL m 64 n 32 k 48 rhs^T", 0, {tensor(300), tensor(400, {32, 48})}, {tensor(500, {64, 32})}),
        stage("MATMUL m 32 n 48 k 64 lhs^T", 0, {tensor(600, {64, 32}), tensor(300)}, {tensor(700, {32, 48})}),
        stage("kernel", 7, {tensor(100), tensor(200)}, {tensor(800)}),
        stage("reduction, layout 2, axes 0", 0, {tensor(800)}, {tensor(900, {48})}),
    };
    plan.output_names = {{500, "x_grad"}, {700, "w_grad"}, {900, "b_grad"}};
    const std::vector<std::string> findings = auditPlan(plan);
    EXPECT_EQ(countOf(findings, "duplicate"), 1u);

    // Once the reduction reads what the GEMMs read, there is nothing to report.
    plan.stage_kinds.erase(plan.stage_kinds.begin() + 3);
    plan.stages.erase(plan.stages.begin() + 3);
    plan.stages[3].reads = {tensor(300)};
    EXPECT_TRUE(auditPlan(plan).empty());
}

// The same kernel on the same buffer is not a repeat when the buffer was written again in between.
TEST(PlanAudit, AReusedBufferIsANewValue) {
    PlanAuditInput plan;
    plan.stage_kinds = {"FusedKernel", "FusedKernel", "FusedKernel", "FusedKernel"};
    plan.stages = {
        stage("a", 1, {tensor(100)}, {tensor(200)}),
        stage("b", 2, {tensor(200)}, {tensor(300)}),
        stage("c", 3, {tensor(100)}, {tensor(200)}),
        stage("b", 2, {tensor(200)}, {tensor(400)}),
    };
    plan.output_names = {{300, "y"}, {400, "z"}};
    EXPECT_EQ(countOf(auditPlan(plan), "duplicate"), 0u);
}

TEST(PlanAudit, FindsAFusedKernelHandingItsOutputToAnother) {
    PlanAuditInput plan;
    plan.stage_kinds = {"FusedKernel", "FusedKernel"};
    // The second kernel reads a view into the first one's output: the read is still of that write.
    plan.stages = {
        stage("a", 1, {tensor(100)}, {tensor(200)}),
        stage("b", 2, {tensor(264, {32, 48})}, {tensor(300, {32, 48})}),
    };
    plan.output_names = {{300, "y"}};
    const std::vector<std::string> findings = auditPlan(plan);
    EXPECT_EQ(countOf(findings, "fused-handoff"), 1u);
    EXPECT_EQ(countOf(findings, "unread-output"), 0u);
}

TEST(PlanAudit, FindsAnOutputNothingReads) {
    PlanAuditInput plan;
    plan.stage_kinds = {"FusedKernel"};
    plan.stages = {stage("a", 1, {tensor(100)}, {tensor(200), tensor(300)})};
    plan.output_names = {{300, "y"}};
    EXPECT_EQ(countOf(auditPlan(plan), "unread-output"), 1u);

    // A retained forward value is read by the backward: not unread.
    plan.retained = {200};
    EXPECT_EQ(countOf(auditPlan(plan), "unread-output"), 0u);
}

TEST(PlanAudit, SaysNothingItCannotSeeBehindAnUndescribedStage) {
    PlanAuditInput plan;
    plan.stage_kinds = {"FusedKernel", "Convolution"};
    plan.stages = {stage("a", 1, {tensor(100)}, {tensor(200)}), StageIoDiagnostic{}};
    EXPECT_TRUE(auditPlan(plan).empty()) << "the convolution may read the kernel's output";
}

TEST(PlanAudit, ReportsCopies) {
    PlanAuditInput plan;
    plan.stage_kinds = {"DenseCopy"};
    plan.stages = {stage("dense copy", 0, {tensor(100)}, {tensor(200)})};
    plan.output_names = {{200, "y"}};
    StageIoDiagnostic copy = stage("output copy", 0, {tensor(200)}, {tensor(300)});
    plan.output_copies = {copy};
    EXPECT_EQ(countOf(auditPlan(plan), "copy"), 2u);
}

// The backward 2252 found for an internal hidden value: h recomputed from the forward's retained matmul output.
TEST(PlanAudit, FindsBackwardWorkTheForwardDid) {
    PlanAuditInput forward;
    forward.stage_kinds = {"Matmul", "FusedKernel"};
    forward.stages = {
        stage("MATMUL", 0, {tensor(100, {64, 32}), tensor(110, {32, 48})}, {tensor(120)}),
        stage("gelu", 5, {tensor(120)}, {tensor(130)}),
    };
    forward.output_names = {{130, "h"}};
    forward.retained = {120};

    PlanAuditInput backward;
    backward.stage_kinds = {"FusedKernel", "Matmul"};
    backward.stages = {
        stage("gelu", 5, {tensor(120)}, {tensor(200)}),
        stage("MATMUL lhs^T", 0, {tensor(200), tensor(300, {64, 16})}, {tensor(310, {48, 16})}),
    };
    backward.output_names = {{310, "w2_grad"}};
    const std::vector<std::string> findings = auditBackwardAgainstForward(forward, backward);
    EXPECT_EQ(countOf(findings, "repeats-forward"), 1u);
    EXPECT_EQ(countOf(findings, "forward-only"), 1u);

    // Reading the forward's tensor instead: nothing to report.
    backward.stage_kinds = {"Matmul"};
    backward.stages = {stage("MATMUL lhs^T", 0, {tensor(130), tensor(300, {64, 16})}, {tensor(310, {48, 16})})};
    EXPECT_TRUE(auditBackwardAgainstForward(forward, backward).empty());
}

// A grouped matmul writes each group into its output at an offset: a write inside an output is kept.
TEST(PlanAudit, AWriteInsideAnOutputIsKept) {
    PlanAuditInput plan;
    plan.stage_kinds = {"Matmul", "Matmul"};
    plan.stages = {
        stage("MATMUL group 0", 0, {tensor(100000, {16, 16}), tensor(200000, {16, 16})}, {tensor(300000, {16, 16})}),
        stage("MATMUL group 1", 0, {tensor(110000, {16, 16}), tensor(200000, {16, 16})}, {tensor(300512, {16, 16})}),
    };
    plan.output_names = {{300000, "y"}};
    plan.kept_ranges = {{300000, 1024}};
    EXPECT_EQ(countOf(auditPlan(plan), "unread-output"), 0u);

    // Past the output's end: a temporary nothing reads.
    plan.stages[1].writes = {tensor(301024, {16, 16})};
    EXPECT_EQ(countOf(auditPlan(plan), "unread-output"), 1u);
}

// The plan temporaries arena hands the backward the forward's addresses again: a backward stage that reads what the
// backward itself wrote there is not repeating the forward.
TEST(PlanAudit, AReusedAddressInTheBackwardIsNotTheForwardsValue) {
    PlanAuditInput forward;
    forward.stage_kinds = {"Matmul", "FusedKernel"};
    forward.stages = {
        stage("MATMUL", 0, {tensor(100000, {64, 32}), tensor(110000, {32, 48})}, {tensor(120000)}),
        stage("gelu", 5, {tensor(120000)}, {tensor(130000)}),
    };
    forward.output_names = {{130000, "h"}};

    PlanAuditInput backward;
    backward.stage_kinds = {"FusedKernel", "FusedKernel"};
    backward.stages = {
        stage("scale", 9, {tensor(140000)}, {tensor(120000)}),
        stage("gelu", 5, {tensor(120000)}, {tensor(150000)}),
    };
    backward.output_names = {{150000, "g"}};
    EXPECT_EQ(countOf(auditBackwardAgainstForward(forward, backward), "repeats-forward"), 0u);
}

// A forward temporary's address is not a forward value in the backward (the arena hands it out again): a backward
// stage reading it, in place or not, repeats nothing.
TEST(PlanAudit, AForwardTemporaryAddressIsNotAForwardValue) {
    PlanAuditInput forward;
    forward.stage_kinds = {"FusedKernel", "SanitizePackedTail", "Matmul"};
    forward.stages = {
        stage("scale", 3, {tensor(100000)}, {tensor(120000)}),
        stage("sanitize packed tail", 0, {tensor(120000)}, {tensor(120000)}),
        stage("MATMUL", 0, {tensor(120000), tensor(110000, {48, 16})}, {tensor(130000, {64, 16})}),
    };
    forward.output_names = {{130000, "y"}};

    PlanAuditInput backward;
    backward.stage_kinds = {"SanitizePackedTail", "Matmul"};
    backward.stages = {
        stage("sanitize packed tail", 0, {tensor(120000)}, {tensor(120000)}),
        stage("MATMUL rhs^T", 0, {tensor(120000), tensor(110000, {48, 16})}, {tensor(140000, {64, 16})}),
    };
    backward.output_names = {{140000, "g"}};
    EXPECT_EQ(countOf(auditBackwardAgainstForward(forward, backward), "repeats-forward"), 0u);

    // Kept by the forward: the backward's sanitize of it is the forward's again.
    forward.retained = {120000};
    EXPECT_EQ(countOf(auditBackwardAgainstForward(forward, backward), "repeats-forward"), 1u);
}
