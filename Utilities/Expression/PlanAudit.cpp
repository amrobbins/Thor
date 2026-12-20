#include "Utilities/Expression/PlanAudit.h"

#include "Utilities/Expression/StampedEquation.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <stdexcept>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ThorImplementation {

namespace {

// One stage as the audit sees it: what it reads, as the write each read reads (0: a value from before the plan), and
// what it writes, each write numbered.
struct AuditedStage {
    size_t index = 0;
    std::string kind;
    StageIoDiagnostic io;
    bool described = false;  // reports what it reads and writes (a DependencyBarrier does nothing and counts as one)
    std::vector<uint64_t> read_write_ids;
    std::vector<uint64_t> write_ids;
    uint64_t undescribed_before = 0;  // undescribed stages before this one
};

struct PlanTrace {
    std::vector<AuditedStage> stages;
    std::unordered_map<uint64_t, std::vector<size_t>> readers_of_write;
    std::unordered_map<uintptr_t, std::string> output_names;  // plan outputs by address
    std::unordered_set<uintptr_t> retained;
    std::unordered_set<uintptr_t> kept;  // plan outputs, retained values, output-copy sources
    std::vector<std::pair<uintptr_t, uint64_t>> kept_ranges;
    std::vector<StageIoDiagnostic> copies;
    std::string kinds;
    size_t last_undescribed = SIZE_MAX;  // index of the last undescribed stage, SIZE_MAX when none
};

// The live writes by address range, for resolving a read (a view may start inside what a stage wrote).
class LiveWrites {
   public:
    // Every live write the range [start, start + bytes) touches.
    std::vector<uint64_t> overlapping(uintptr_t start, uint64_t bytes) const {
        std::vector<uint64_t> ids;
        const uintptr_t end = start + std::max<uint64_t>(bytes, 1);
        auto it = writes_.upper_bound(start);
        if (it != writes_.begin())
            --it;
        for (; it != writes_.end() && it->first < end; ++it)
            if (it->second.first > start)
                ids.push_back(it->second.second);
        return ids;
    }
    uint64_t find(uintptr_t address) const {
        auto it = writes_.upper_bound(address);
        if (it == writes_.begin())
            return 0;
        --it;
        return address < it->second.first ? it->second.second : 0;
    }
    void write(uintptr_t start, uint64_t bytes, uint64_t id) {
        const uintptr_t end = start + std::max<uint64_t>(bytes, 1);
        auto it = writes_.lower_bound(start);
        if (it != writes_.begin()) {
            auto before = std::prev(it);
            if (before->second.first > start)
                it = before;
        }
        while (it != writes_.end() && it->first < end)
            it = writes_.erase(it);
        writes_[start] = {end, id};
    }

   private:
    std::map<uintptr_t, std::pair<uintptr_t, uint64_t>> writes_;  // start -> (end, write id)
};

// The bytes a tensor's elements span: its logical bytes when dense, else from its strides.
uint64_t extentBytes(const StageTensorDiagnostic& tensor) {
    if (tensor.strides_elements.empty() || tensor.dims.size() != tensor.strides_elements.size())
        return tensor.bytes;
    uint64_t elements = 1;
    uint64_t last = 0;
    for (size_t i = 0; i < tensor.dims.size(); ++i) {
        elements *= tensor.dims[i];
        if (tensor.dims[i] > 0)
            last += (tensor.dims[i] - 1) * tensor.strides_elements[i];
    }
    if (elements == 0)
        return 0;
    return (last + 1) * (tensor.bytes / elements);
}

bool inKeptRange(const PlanTrace& trace, uintptr_t address) {
    if (trace.kept.contains(address))
        return true;
    for (const auto& [start, bytes] : trace.kept_ranges)
        if (address >= start && address < start + std::max<uint64_t>(bytes, 1))
            return true;
    return false;
}

PlanTrace tracePlan(const PlanAuditInput& plan) {
    PlanTrace trace;
    const std::vector<std::string>& kinds = plan.stage_kinds;
    const std::vector<StageIoDiagnostic>& io = plan.stages;
    if (kinds.size() != io.size())
        throw std::invalid_argument("Plan audit: stage kinds and stage diagnostics differ in count.");
    for (const auto& [address, name] : plan.output_names) {
        trace.output_names.emplace(address, name);
        trace.kept.insert(address);
    }
    for (uintptr_t address : plan.retained) {
        trace.retained.insert(address);
        trace.kept.insert(address);
    }
    trace.kept_ranges = plan.kept_ranges;
    trace.copies = plan.output_copies;
    for (const StageIoDiagnostic& copy : trace.copies)
        for (const StageTensorDiagnostic& read : copy.reads) {
            trace.kept.insert(read.address);
            trace.kept_ranges.emplace_back(read.address, extentBytes(read));
        }

    LiveWrites live;
    uint64_t next_write_id = 1;
    uint64_t undescribed = 0;
    for (size_t s = 0; s < kinds.size(); ++s) {
        AuditedStage stage;
        stage.index = s;
        stage.kind = kinds[s];
        stage.io = io[s];
        stage.described = !io[s].reads.empty() || !io[s].writes.empty() || kinds[s] == "DependencyBarrier";
        stage.undescribed_before = undescribed;
        trace.kinds += (s == 0 ? "" : ",") + kinds[s];
        if (!stage.described) {
            ++undescribed;
            trace.last_undescribed = s;
            trace.stages.push_back(std::move(stage));
            continue;
        }
        for (const StageTensorDiagnostic& read : stage.io.reads) {
            stage.read_write_ids.push_back(read.address != 0 ? live.find(read.address) : 0);
            if (read.address == 0)
                continue;
            // A read reads every write its extent touches (a copy of a whole buffer that groups wrote in parts).
            for (uint64_t id : live.overlapping(read.address, extentBytes(read))) {
                std::vector<size_t>& readers = trace.readers_of_write[id];
                if (readers.empty() || readers.back() != s)
                    readers.push_back(s);
            }
        }
        for (const StageTensorDiagnostic& write : stage.io.writes) {
            const uint64_t id = next_write_id++;
            stage.write_ids.push_back(id);
            if (write.address != 0)
                live.write(write.address, write.bytes, id);
        }
        trace.stages.push_back(std::move(stage));
    }
    return trace;
}

// Names buffers within one plan (see PlanAudit.h); `outside` names buffers of another plan (a backward's forward).
class Labels {
   public:
    Labels(const PlanTrace& trace, const std::unordered_map<uintptr_t, std::string>* outside = nullptr) : trace_(trace), outside_(outside) {
        for (const AuditedStage& stage : trace.stages)
            for (const StageTensorDiagnostic& write : stage.io.writes)
                if (write.address != 0 && !written_.contains(write.address))
                    written_.emplace(write.address, "t" + std::to_string(written_.size()));
    }

    std::string operator()(uintptr_t address) {
        if (address == 0)
            return "-";
        if (auto it = trace_.output_names.find(address); it != trace_.output_names.end())
            return "out:" + it->second;
        if (trace_.retained.contains(address))
            return "ret";
        if (auto it = written_.find(address); it != written_.end())
            return it->second;
        if (outside_ != nullptr)
            if (auto it = outside_->find(address); it != outside_->end())
                return it->second;
        auto [it, inserted] = inputs_.emplace(address, "in" + std::to_string(inputs_.size()));
        (void)inserted;
        return it->second;
    }

   private:
    const PlanTrace& trace_;
    const std::unordered_map<uintptr_t, std::string>* outside_;
    std::unordered_map<uintptr_t, std::string> written_;
    std::unordered_map<uintptr_t, std::string> inputs_;
};

std::string dimsText(const std::vector<uint64_t>& dims) {
    std::string text = "[";
    for (size_t i = 0; i < dims.size(); ++i)
        text += (i ? "," : "") + std::to_string(dims[i]);
    return text + "]";
}

std::string tensorsText(const std::vector<StageTensorDiagnostic>& tensors, Labels& labels) {
    std::string text;
    for (const StageTensorDiagnostic& tensor : tensors) {
        if (!text.empty())
            text += ", ";
        text += labels(tensor.address) + dimsText(tensor.dims) + TensorDescriptor::getElementTypeName(tensor.dtype);
        if (!tensor.strides_elements.empty())
            text += " strides" + dimsText(tensor.strides_elements);
    }
    return text;
}

std::string stageText(const AuditedStage& stage, Labels& labels) {
    return "#" + std::to_string(stage.index) + " " + stage.kind + " (" + stage.io.detail + ") reads {" +
           tensorsText(stage.io.reads, labels) + "} writes {" + tensorsText(stage.io.writes, labels) + "}";
}

bool sameShapes(const std::vector<StageTensorDiagnostic>& a, const std::vector<StageTensorDiagnostic>& b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].dims != b[i].dims || a[i].strides_elements != b[i].strides_elements || a[i].dtype != b[i].dtype)
            return false;
    return true;
}

bool sameReadAddresses(const std::vector<StageTensorDiagnostic>& a, const std::vector<StageTensorDiagnostic>& b) {
    if (!sameShapes(a, b))
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].address != b[i].address)
            return false;
    return true;
}

// The same work: kind, executable, detail, input shapes and addresses, output shapes.
bool sameWork(const AuditedStage& a, const AuditedStage& b) {
    return a.kind == b.kind && a.io.executable == b.io.executable && a.io.detail == b.io.detail && !a.io.writes.empty() &&
           sameReadAddresses(a.io.reads, b.io.reads) && sameShapes(a.io.writes, b.io.writes);
}

std::string finding(const std::string& check, const std::string& what, const PlanTrace& trace) {
    return "THOR_PLAN_AUDIT " + check + " | " + what + " | plan " + trace.kinds;
}

// THOR_EXPRESSION_PLAN_AUDIT_PLANS set: a plan with findings is listed in full after them, every stage and output
// copy with what it reads and writes, so a finding can be read in its plan.
void appendPlanListing(std::vector<std::string>& findings, const PlanTrace& trace, Labels& labels) {
    const char* listing = std::getenv("THOR_EXPRESSION_PLAN_AUDIT_PLANS");
    if (findings.empty() || listing == nullptr || listing[0] == '\0' || std::string(listing) == "0")
        return;
    for (const AuditedStage& stage : trace.stages)
        findings.push_back(finding("plan-stage", stage.described ? stageText(stage, labels) : "#" + std::to_string(stage.index) + " " + stage.kind + " (undescribed)", trace));
    for (const StageIoDiagnostic& copy : trace.copies)
        findings.push_back(finding("plan-stage",
                                   (copy.detail.empty() ? std::string("output copy") : copy.detail) + " reads {" + tensorsText(copy.reads, labels) + "} writes {" + tensorsText(copy.writes, labels) + "}",
                                   trace));
}

void emit(const std::vector<std::string>& findings) {
    if (findings.empty())
        return;
    static std::mutex mutex;
    static std::unordered_set<std::string> written;
    const char* destination = std::getenv("THOR_EXPRESSION_PLAN_AUDIT");
    if (destination == nullptr || destination[0] == '\0')
        return;
    const char* test = std::getenv("PYTEST_CURRENT_TEST");
    if (test == nullptr || test[0] == '\0')
        test = std::getenv("THOR_CURRENT_TEST");
    const std::string prefix = test != nullptr && test[0] != '\0' ? std::string(test) + " " : std::string();
    const std::string where(destination);
    std::lock_guard<std::mutex> lock(mutex);
    FILE* out = where == "1" || where == "stderr" ? stderr : std::fopen(destination, "a");
    if (out == nullptr)
        return;
    for (const std::string& line : findings)
        if (written.insert(prefix + line).second)
            std::fprintf(out, "%s%s\n", prefix.c_str(), line.c_str());
    if (out == stderr)
        std::fflush(stderr);
    else
        std::fclose(out);
}

}  // namespace

PlanAuditInput planAuditInput(const StampedExecutionPlan& plan) {
    PlanAuditInput input;
    input.stage_kinds = plan.stageKindNames();
    input.stages = plan.stageIoDiagnostics();
    for (const auto& [name, tensor] : plan.getFinalOutputs())
        if (tensor.isInitialized()) {
            input.output_names.emplace(reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>()), name);
            input.kept_ranges.emplace_back(reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>()), tensor.getArraySizeInBytes());
        }
    for (const auto& [node, tensor] : plan.retainedForwardValues()) {
        (void)node;
        if (tensor.isInitialized()) {
            input.retained.push_back(reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>()));
            input.kept_ranges.emplace_back(reinterpret_cast<uintptr_t>(tensor.getMemPtr<void>()), tensor.getArraySizeInBytes());
        }
    }
    input.output_copies = plan.outputCopyIoDiagnostics();
    return input;
}

std::vector<std::string> auditStampedPlan(const StampedExecutionPlan& plan) { return auditPlan(planAuditInput(plan)); }

std::vector<std::string> auditBackwardAgainstForward(const StampedExecutionPlan& forward, const StampedExecutionPlan& backward) {
    return auditBackwardAgainstForward(planAuditInput(forward), planAuditInput(backward));
}

std::vector<std::string> auditPlan(const PlanAuditInput& plan) {
    const PlanTrace trace = tracePlan(plan);
    Labels labels(trace);
    std::vector<std::string> findings;
    const std::vector<AuditedStage>& stages = trace.stages;

    for (size_t j = 0; j < stages.size(); ++j) {
        if (!stages[j].described || stages[j].io.writes.empty())
            continue;
        for (size_t i = 0; i < j; ++i) {
            if (!stages[i].described || stages[i].undescribed_before != stages[j].undescribed_before ||
                stages[i].read_write_ids != stages[j].read_write_ids || !sameWork(stages[i], stages[j]))
                continue;
            findings.push_back(finding("duplicate", "#" + std::to_string(j) + " repeats " + stageText(stages[i], labels), trace));
            break;
        }
    }

    for (const AuditedStage& stage : stages) {
        if (!stage.described || (trace.last_undescribed != SIZE_MAX && trace.last_undescribed > stage.index))
            continue;
        const bool checks_unread = stage.kind == "FusedKernel" || stage.kind == "Matmul" || stage.kind == "DenseCopy";
        for (size_t k = 0; k < stage.io.writes.size(); ++k) {
            const StageTensorDiagnostic& write = stage.io.writes[k];
            if (write.address == 0 || inKeptRange(trace, write.address))
                continue;
            auto readers_it = trace.readers_of_write.find(stage.write_ids[k]);
            if (readers_it == trace.readers_of_write.end() || readers_it->second.empty()) {
                if (checks_unread)
                    findings.push_back(finding("unread-output", stageText(stage, labels) + " output " + std::to_string(k), trace));
                continue;
            }
            if (stage.kind != "FusedKernel")
                continue;
            const std::vector<size_t>& readers = readers_it->second;
            const bool only_fused = std::all_of(readers.begin(), readers.end(), [&](size_t r) { return stages[r].kind == "FusedKernel"; });
            if (!only_fused)
                continue;
            std::string what = stageText(stage, labels) + " output " + std::to_string(k) + " read only by";
            for (size_t r : readers)
                what += " " + stageText(stages[r], labels) + ";";
            findings.push_back(finding("fused-handoff", what, trace));
        }
    }

    for (const AuditedStage& stage : stages)
        if (stage.kind == "DenseCopy")
            findings.push_back(finding("copy", stageText(stage, labels), trace));
    for (const StageIoDiagnostic& copy : trace.copies)
        findings.push_back(finding("copy", (copy.detail.empty() ? std::string("output copy") : copy.detail) + " reads {" + tensorsText(copy.reads, labels) + "} writes {" +
                                               tensorsText(copy.writes, labels) + "}",
                                   trace));
    appendPlanListing(findings, trace, labels);
    return findings;
}

std::vector<std::string> auditBackwardAgainstForward(const PlanAuditInput& forward, const PlanAuditInput& backward) {
    const PlanTrace forward_trace = tracePlan(forward);
    const PlanTrace backward_trace = tracePlan(backward);

    // The forward's tensors, named for the backward's findings.
    std::unordered_map<uintptr_t, std::string> forward_names;
    Labels forward_labels(forward_trace);
    for (const AuditedStage& stage : forward_trace.stages) {
        for (const StageTensorDiagnostic& read : stage.io.reads)
            if (read.address != 0)
                forward_names.emplace(read.address, "fwd:" + forward_labels(read.address));
        for (const StageTensorDiagnostic& write : stage.io.writes)
            if (write.address != 0)
                forward_names.emplace(write.address, "fwd:" + forward_labels(write.address));
    }
    for (const auto& [address, name] : forward_trace.output_names)
        forward_names[address] = "fwd:out:" + name;
    for (uintptr_t address : forward_trace.retained)
        forward_names[address] = "fwd:ret";
    Labels labels(backward_trace, &forward_names);
    // The forward's values still there when the backward runs: its inputs (read, never written by it), its outputs and
    // the values it retains. Its temporaries are not (the plan temporaries arena hands the backward the same addresses).
    std::unordered_set<uintptr_t> forward_written;
    for (const AuditedStage& stage : forward_trace.stages)
        for (const StageTensorDiagnostic& write : stage.io.writes)
            forward_written.insert(write.address);
    std::unordered_set<uintptr_t> forward_live(forward_trace.retained.begin(), forward_trace.retained.end());
    for (const auto& [address, name] : forward_trace.output_names)
        forward_live.insert(address);
    for (const AuditedStage& stage : forward_trace.stages)
        for (const StageTensorDiagnostic& read : stage.io.reads)
            if (read.address != 0 && !forward_written.contains(read.address))
                forward_live.insert(read.address);

    std::vector<std::string> findings;
    for (const AuditedStage& stage : backward_trace.stages) {
        if (!stage.described || stage.io.writes.empty())
            continue;
        // Every read is a forward value still live (not something the backward wrote, nor a reused address).
        bool reads_only_outside_values = true;
        for (size_t r = 0; r < stage.io.reads.size(); ++r)
            reads_only_outside_values = reads_only_outside_values && stage.read_write_ids[r] == 0 &&
                                        forward_live.contains(stage.io.reads[r].address);
        for (const AuditedStage& forward_stage : forward_trace.stages) {
            if (!reads_only_outside_values || !forward_stage.described || !sameWork(forward_stage, stage))
                continue;
            findings.push_back(finding("repeats-forward",
                                       stageText(stage, labels) + " repeats forward #" + std::to_string(forward_stage.index), backward_trace));
            break;
        }
        if (stage.kind != "FusedKernel" || stage.io.reads.empty())
            continue;
        bool only_forward = true;
        for (size_t r = 0; r < stage.io.reads.size() && only_forward; ++r)
            only_forward = stage.read_write_ids[r] == 0 && forward_live.contains(stage.io.reads[r].address);
        if (only_forward)
            findings.push_back(finding("forward-only", stageText(stage, labels), backward_trace));
    }
    appendPlanListing(findings, backward_trace, labels);
    return findings;
}

namespace detail {

bool planAuditEnabled() {
    const char* destination = std::getenv("THOR_EXPRESSION_PLAN_AUDIT");
    return destination != nullptr && destination[0] != '\0';
}

void emitPlanAuditNote(const std::string& check, const std::string& what) {
    if (planAuditEnabled())
        emit({"THOR_PLAN_AUDIT " + check + " | " + what});
}

void auditStampedPlanIfEnabled(const StampedExecutionPlan& plan) {
    if (planAuditEnabled())
        emit(auditStampedPlan(plan));
}

void auditBackwardAgainstForwardIfEnabled(const StampedExecutionPlan& forward, const StampedExecutionPlan& backward) {
    if (planAuditEnabled())
        emit(auditBackwardAgainstForward(forward, backward));
}

}  // namespace detail

}  // namespace ThorImplementation
