#pragma once

// Plan audit (diagnostics): work a stamped Expression plan does that a better plan would not, found from what each
// stage reads and writes (StampedStage::ioDiagnostic), not from how the plan was built. Its findings are leads to
// look at, not errors: some have reasons (a broadcast that is cheaper materialized than recomputed per element).
//
//   duplicate          two stages run the same thing on the same values (the same kind, executable, detail, inputs
//                      as written by the same stage, and output shapes)
//   fused-handoff      a fused kernel's output is read only by fused kernels: one kernel writes a temporary that
//                      another reads back, where one kernel might have done both
//   unread-output      a stage writes a temporary no later stage reads (and that is not a plan output or retained)
//   copy               a DenseCopy stage, or an output copy run after the stages
//   repeats-forward    (backward against its forward) a backward stage runs what a forward stage ran, on the same
//                      tensors
//   forward-only       (backward against its forward) a backward fused kernel reads only forward tensors (inputs,
//                      retained values, the forward's outputs and temporaries): forward work redone in backward
//
// A stage that does not describe itself (an empty ioDiagnostic: convolutions, attention, scans, ...) hides what it
// reads and writes, so the checks are conservative around it: nothing is called a duplicate across it, and no output
// a later undescribed stage might read is called unread or a hand-off.
//
// THOR_EXPRESSION_PLAN_AUDIT turns on auditing every plan as it is stamped (and every backward against its forward
// where both are stamped together: stampForwardBackwardPair, CustomLayer's training stamps): "1" or "stderr" writes
// findings to stderr, any other value is a file the findings are appended to. Each finding is one line,
// "THOR_PLAN_AUDIT <check> | <what> | plan <stage kinds>", prefixed with PYTEST_CURRENT_TEST when that is set, else with
// THOR_CURRENT_TEST (the C++ tests set it to the running gtest); a line already written by the process is not written
// again. A relative file name is relative to the process's working directory: check-python runs pytest from
// bindings/python in the source tree, so pass an absolute path. Buffers are named within the plan: out:<name> (a plan output),
// ret (a retained forward value), in<N> (read, never written by the plan), t<N> (written by the plan).

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Utilities/Expression/ExecutionDiagnostics.h"

namespace ThorImplementation {

class StampedExecutionPlan;

// What the audit reads of a plan: its stages in order, its outputs by address, its retained forward values and its
// output copies.
struct PlanAuditInput {
    std::vector<std::string> stage_kinds;
    std::vector<StageIoDiagnostic> stages;
    std::unordered_map<uintptr_t, std::string> output_names;
    std::vector<uintptr_t> retained;
    // The bytes the plan hands out or keeps (its outputs and retained values), start and size: a write inside one is
    // not a temporary (a grouped matmul's group writes into its output at an offset).
    std::vector<std::pair<uintptr_t, uint64_t>> kept_ranges;
    std::vector<StageIoDiagnostic> output_copies;
};

[[nodiscard]] PlanAuditInput planAuditInput(const StampedExecutionPlan& plan);
[[nodiscard]] std::vector<std::string> auditPlan(const PlanAuditInput& plan);
[[nodiscard]] std::vector<std::string> auditBackwardAgainstForward(const PlanAuditInput& forward, const PlanAuditInput& backward);
[[nodiscard]] std::vector<std::string> auditStampedPlan(const StampedExecutionPlan& plan);
[[nodiscard]] std::vector<std::string> auditBackwardAgainstForward(const StampedExecutionPlan& forward,
                                                                   const StampedExecutionPlan& backward);

namespace detail {
[[nodiscard]] bool planAuditEnabled();
void auditStampedPlanIfEnabled(const StampedExecutionPlan& plan);
void auditBackwardAgainstForwardIfEnabled(const StampedExecutionPlan& forward, const StampedExecutionPlan& backward);
// A note from outside the plan checks, written as "THOR_PLAN_AUDIT <check> | <what>" where findings go (CustomLayer's
// identity-gradient sharing reports each port pair it considers).
void emitPlanAuditNote(const std::string& check, const std::string& what);
}  // namespace detail

}  // namespace ThorImplementation
