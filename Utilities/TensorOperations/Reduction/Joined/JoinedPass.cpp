#include "Utilities/TensorOperations/Reduction/Joined/JoinedPass.h"

#include "DeepLearning/Implementation/Tensor/TensorDescriptor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ThorImplementation::ReductionInternal::Joined {
namespace {

constexpr uint64_t kIndexLimit = uint64_t{1} << 32;  // of an element of the output, and of an extent

// What its kernel reads and writes.
bool isOfTheKernels(DataType dtype) {
    return dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2;
}

}  // namespace

std::string whyNotJoined(const DenseReductionProblem& problem) {
    if (problem.aggregate_kind != DenseReductionAggregateKind::Value) return "it is an argmin or argmax";
    size_t runs = 0;
    uint64_t factor = 1, inputs = 1;
    for (const DenseReductionRun& run : problem.runs) {
        if (run.extent == 0 || run.extent >= kIndexLimit || inputs > std::numeric_limits<uint64_t>::max() / run.extent) return "an extent of it is out of range";
        inputs *= run.extent;
        if (!isDenseReductionRunReduced(run.kind)) continue;
        ++runs;
        if (run.extent > kMostFactor || factor * run.extent > kMostFactor) return "its factors' product is over " + std::to_string(kMostFactor);
        factor *= run.extent;
    }
    if (runs == 0) return "it reduces nothing";
    if (runs > kMostRuns) return "it reduces more than " + std::to_string(kMostRuns) + " separate runs of axes";
    if (isDenseReductionRunReduced(problem.runs.back().kind)) return "its last axis is reduced";
    if (inputs / factor >= kIndexLimit) return "its output has 2^32 elements or more";
    return {};
}

JoinedShape joinedShapeOf(const DenseReductionProblem& problem) {
    if (const std::string why = whyNotJoined(problem); !why.empty()) throw std::invalid_argument("Joined reduction: " + why + ".");
    const std::vector<DenseReductionRun>& runs = problem.runs;
    JoinedShape shape;
    shape.inner = runs.back().extent;
    // From the last run back: the runs a reduction does not have are the first ones.
    size_t at = kMostRuns;
    for (size_t r = runs.size() - 1; r-- > 0;) {
        if (isDenseReductionRunReduced(runs[r].kind)) {
            shape.reduced[--at] = static_cast<uint32_t>(runs[r].extent);
        } else {
            shape.kept[at] = runs[r].extent;
        }
    }
    return shape;
}

std::optional<RowsInShards> rowsInShards(uint64_t outer, uint64_t rows, uint64_t inner, DataType input_dtype, uint32_t slot, uint32_t multiprocessors) {
    constexpr uint64_t kBlockThreads = 256;
    if (outer == 0 || inner == 0 || slot == 0 || outer * inner >= kIndexLimit || rows >= kIndexLimit || !isOfTheKernels(input_dtype)) return std::nullopt;
    const uint64_t moved_bytes = TensorDescriptor(input_dtype, {outer, rows, inner}).getArraySizeInBytes();
    for (uint64_t at_once = std::min(kMostFactor, rows / 2); at_once >= kLeastRowsAtOnce; --at_once) {
        if (rows % at_once != 0) continue;
        const uint64_t shards = rows / at_once, steps = (at_once + kMostAhead - 1) / kMostAhead;
        if (outer * shards >= kIndexLimit / inner) return std::nullopt;  // and so for all that follow
        if (outer * shards * (inner / slot) < uint64_t{multiprocessors} * kBlockThreads || moved_bytes < steps * kLeastStepBytes) continue;
        RowsInShards out{.outer = outer, .shards = shards};
        out.pass.kept[kMostRuns - 1] = outer * shards;
        out.pass.reduced[kMostRuns - 1] = static_cast<uint32_t>(at_once);
        out.pass.inner = inner;
        return out;
    }
    return std::nullopt;
}

std::string JoinedPhysicalPlan::name() const {
    std::string text;
    for (const uint32_t axis : reduction_axes) text += (text.empty() ? "" : "x") + std::to_string(input_dimensions.at(axis));
    return "joined:" + text;
}

std::optional<DenseReductionCandidate> proposeJoinedPass(const DenseReductionProblem& problem, DataType input_dtype, uint64_t intermediate_bytes) {
    const std::vector<DenseReductionSite> sites = enumerateDenseReductionSites(problem);
    if (sites.size() < 2 || !whyNotJoined(problem).empty() || !isOfTheKernels(input_dtype) || !isOfTheKernels(problem.final_output.value_dtype)) return std::nullopt;

    auto plan = std::make_shared<JoinedPhysicalPlan>();
    plan->shape = joinedShapeOf(problem);
    plan->input_dtype = input_dtype;
    plan->output_dtype = problem.final_output.value_dtype;  // it leaves nothing to reduce
    for (const DenseReductionRun& run : problem.runs) plan->input_dimensions.push_back(run.extent);
    for (const DenseReductionSite& site : sites) plan->reduction_axes.push_back(site.run_index);

    DenseReductionCandidate candidate;
    candidate.family = DenseReducerFamily::Joined;
    candidate.site = sites.front();
    candidate.next_problem = problem;
    while (hasDenseReductionSites(candidate.next_problem))
        candidate.next_problem = advanceDenseReductionProblem(candidate.next_problem, enumerateDenseReductionSites(candidate.next_problem).front(), 1);
    candidate.next_bytes = denseReductionProblemBytes(candidate.next_problem);
    const uint64_t moved_bytes = TensorDescriptor(input_dtype, {plan->shape.inputElements()}).getArraySizeInBytes() + candidate.next_bytes;
    if (!joinedIsFaster(plan->shape.factor(), moved_bytes, intermediate_bytes)) return std::nullopt;
    candidate.physical_plan = std::move(plan);
    return candidate;
}

}  // namespace ThorImplementation::ReductionInternal::Joined
