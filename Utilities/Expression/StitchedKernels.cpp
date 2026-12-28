#include "Utilities/Expression/StitchedKernels.h"

#include "Utilities/Common/ContestColdStart.h"
#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/PlanAudit.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ThorImplementation {

using KernelStitcher::Grouping;
using KernelStitcher::Groups;
using KernelStitcher::KernelPort;
using KernelStitcher::KernelSource;
using KernelStitcher::StitchedKernel;

namespace {

using Kernel = StitchedKernels::Kernel;
using TensorNeed = StitchedKernels::TensorNeed;
using Tensors = std::unordered_map<std::string, Tensor>;
using LastUses = StitchedKernels::LastUses;

// The contest's operand slots, as ConvNdLayerContest's: about this many bytes of them, at most so many.
constexpr uint64_t kSlotBytesTarget = 16ULL * 1024ULL * 1024ULL;
constexpr int kMaxSlots = 8;
constexpr double kOperandValue = 0.25;  // a kernel's time does not depend on the values
constexpr int8_t kOperandByte = 0x3E;  // 0.19 in BF16 and FP32
constexpr uint64_t kPartsTogether = 16;  // of tensors one launch goes through
constexpr uint64_t kMaxBlocks = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
constexpr uint64_t kMaxLayers = 65535;

uint64_t ceilDiv(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

std::vector<KernelSource> sourcesOf(const std::vector<FusableKernel>& sequence) {
    std::vector<KernelSource> sources;
    for (const FusableKernel& kernel : sequence) {
        if (kernel.source.ownsLoop() != static_cast<bool>(kernel.launch))
            throw std::invalid_argument("Stitched kernels: " + kernel.source.label + ": a kernel with its own loop, and only it, has a launch rule.");
        sources.push_back(kernel.source);
    }
    return sources;
}

// The standard loop's launch.
FusableLaunch standardLaunch(const StitchedKernel& text) {
    FusableLaunch launch;
    const unsigned long long packets = text.elements / text.elements_per_slot;
    launch.blocks = ceilDiv(packets, uint64_t{KernelStitcher::kStandardLoopThreads} * text.slots_per_thread);
    launch.scalars = {packets};
    return launch;
}

uint32_t inputTensors(const StitchedKernel& text) {
    return static_cast<uint32_t>(std::count_if(text.arguments.begin(), text.arguments.end(), [](const StitchedKernel::Argument& argument) { return !argument.is_scalar && !argument.absent && !argument.written; }));
}

DirectConv1dKernel compile(const StitchedKernel& text, int device_num, uint32_t max_registers) {
    return compileDirectKernel(text.source, text.name, inputTensors(text), device_num, text.block_threads, /*register_trim=*/false, max_registers);
}

// The most registers that keep the blocks an SM `sensitive` has compiled alone. 0 where the register model does not know
// the kernel: no limit. Kept by the kernel's text: equal ones are compiled for it once in the process.
uint32_t registerLimit(const KernelSource& sensitive, int device_num) {
    static std::mutex mutex;
    static std::map<std::pair<int, std::string>, uint32_t> known;
    const StitchedKernel text = KernelStitcher::stitch({sensitive}, {});
    const std::lock_guard<std::mutex> lock(mutex);
    if (const auto found = known.find({device_num, text.source}); found != known.end()) return found->second;
    const DirectConv1dKernel alone = compile(text, device_num, 0);
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device_num) != cudaSuccess) throw std::runtime_error("Stitched kernels: no properties for the device.");
    const uint32_t warp = static_cast<uint32_t>(std::max(properties.warpSize, 1));
    const uint32_t block_threads = static_cast<uint32_t>(ceilDiv(alone.threads_per_block, warp)) * warp;
    const uint32_t block_limit = std::min(static_cast<uint32_t>(properties.maxThreadsPerMultiProcessor) / block_threads,
                                          static_cast<uint32_t>(properties.maxBlocksPerMultiProcessor));
    const DirectConvRegisterFile file{static_cast<uint32_t>(properties.regsPerMultiprocessor), warp};
    const uint32_t limit = directConvRegistersOfSameBlocks(file, alone.registers_per_thread, alone.threads_per_block, alone.blocks_per_sm, block_limit);
    known.emplace(std::make_pair(device_num, text.source), limit);
    return limit;
}

// The sequence in one grouping, its kernels' texts and register limits, uncompiled. at_limit: its fused kernels held to
// their sensitive ones' limits (StitchedKernels.h), which compiles those alone; a limit a kernel states is kept either way.
std::vector<Kernel> plan(const std::vector<KernelSource>& sources, const std::set<std::string>& stored, const Groups& groups, bool at_limit, int device_num) {
    std::vector<Kernel> kernels;
    for (const std::vector<size_t>& group : groups) {
        std::vector<KernelSource> members;
        // What it makes that something else reads: outside the sequence, or a kernel of another group.
        std::set<std::string> read_elsewhere = stored;
        for (size_t k = 0; k < sources.size(); ++k) {
            if (std::find(group.begin(), group.end(), k) != group.end()) {
                members.push_back(sources[k]);
            } else {
                for (const KernelPort& port : sources[k].inputs) read_elsewhere.insert(port.tensor);
            }
        }
        Kernel kernel;
        kernel.text = KernelStitcher::stitch(members, read_elsewhere);
        for (const KernelSource& member : members) {
            uint32_t limit = member.register_limit;
            if (limit == 0 && at_limit && member.sensitive && members.size() > 1) limit = registerLimit(member, device_num);
            if (limit != 0) kernel.register_limit = kernel.register_limit == 0 ? limit : std::min(kernel.register_limit, limit);
        }
        kernels.push_back(std::move(kernel));
    }
    return kernels;
}

DirectKernelsCompiledAhead::Request requestOf(const StitchedKernel& text, int device_num, uint32_t register_limit) {
    return {text.source, text.name, inputTensors(text), device_num, text.block_threads, register_limit};
}

void addRequests(std::vector<DirectKernelsCompiledAhead::Request>& requests, const std::vector<Kernel>& planned, int device_num) {
    for (const Kernel& kernel : planned) requests.push_back(requestOf(kernel.text, device_num, kernel.register_limit));
}

// The sequence in one grouping, compiled, with its launches (plan's kernels).
std::vector<Kernel> build(const std::vector<FusableKernel>& sequence,
                          const std::vector<KernelSource>& sources,
                          const std::set<std::string>& stored,
                          const Groups& groups,
                          bool at_limit,
                          int device_num) {
    std::vector<Kernel> kernels = plan(sources, stored, groups, at_limit, device_num);
    for (size_t g = 0; g < kernels.size(); ++g) {
        Kernel& kernel = kernels[g];
        const std::vector<size_t>& group = groups[g];
        kernel.compiled = compile(kernel.text, device_num, kernel.register_limit);
        kernel.launch = kernel.text.owner < 0 ? standardLaunch(kernel.text)
                                              : sequence[group[static_cast<size_t>(kernel.text.owner)]].launch(kernel.compiled);
        const size_t scalars = static_cast<size_t>(std::count_if(kernel.text.arguments.begin(), kernel.text.arguments.end(), [](const auto& argument) { return argument.is_scalar; }));
        if (kernel.launch.scalars.size() != scalars) throw std::invalid_argument("Stitched kernels: " + kernel.text.name + "'s launch has other scalars than its source.");
        if (kernel.launch.blocks == 0 || kernel.launch.blocks > kMaxBlocks) throw std::invalid_argument("Stitched kernels: " + kernel.text.name + " has no launch of 1 to 2^31 blocks.");
        for (const uint64_t extent : {kernel.launch.lines, kernel.launch.layers})
            if (extent == 0 || extent > kMaxLayers) throw std::invalid_argument("Stitched kernels: " + kernel.text.name + " has no launch of 1 to 65535 lines and layers.");
    }
    return kernels;
}

void addNeeds(const std::vector<Kernel>& kernels, std::unordered_map<std::string, TensorNeed>& needs) {
    for (const Kernel& kernel : kernels) {
        for (const StitchedKernel::Argument& argument : kernel.text.arguments) {
            if (argument.is_scalar || argument.absent) continue;
            const auto found = needs.try_emplace(argument.name).first;
            TensorNeed& need = found->second;
            need.dtype = argument.dtype;
            need.elements = std::max(need.elements, argument.elements);
            need.alignment_bytes = std::max(need.alignment_bytes, argument.alignment_bytes);
            need.written = need.written || argument.written;
        }
    }
}

// One way to run a unit, in its contest.
struct Way {
    Grouping grouping = Grouping::Fused;
    bool at_limit = false;
    std::vector<Kernel> kernels;
    CudnnFrontendContestCandidate candidate;
};

// As a contest tells them apart (StitchedKernels::LastUses): to an eighth of the L2, and none that is out of the cache.
LastUses toAnEighthOfTheCache(const LastUses& last_uses, uint64_t cache) {
    const uint64_t step = cache / 8;
    if (step == 0) return last_uses;
    LastUses rounded;
    for (const auto& [name, bytes] : last_uses)
        if (bytes < 2 * cache) rounded.emplace(name, (bytes + step / 2) / step * step);
    return rounded;
}

// What puts the operands where the network has them, in order. Those as far back as each other were last used by one launch,
// which went through them together, and are written so. Then other memory is used, and what is written after them is part of
// what the network has used since.
struct Placed {
    std::vector<std::string> names;
    uint64_t other_memory = 0;  // after them
};
std::vector<Placed> placements(const LastUses& last_uses, const std::function<uint64_t(const std::string&)>& bytesOf) {
    std::map<uint64_t, std::vector<std::string>> by_distance;  // nearest first
    for (const auto& [name, bytes] : last_uses)
        if (bytesOf(name) != 0) by_distance[bytes].push_back(name);  // 0: no kernel of the contest takes it
    std::vector<Placed> placed;
    uint64_t since = 0;
    for (const auto& [bytes, names] : by_distance) {
        uint64_t own = 0;
        for (const std::string& name : names) own += bytesOf(name);
        // An element of one has half of each of the others after it, on the average.
        const uint64_t already = since + (own - own / names.size()) / 2;
        const uint64_t other = bytes > already ? bytes - already : 0;
        placed.push_back({names, other});
        since += other + own;
    }
    std::reverse(placed.begin(), placed.end());
    return placed;
}

// Writes the tensors, a part of each in turn. (Any bytes: a kernel's time does not depend on the values.)
void writeTogether(const std::vector<Tensor*>& tensors, uint64_t parts, Stream& stream) {
    for (uint64_t part = 0; part < parts; ++part) {
        for (Tensor* const tensor : tensors) {
            const uint64_t elements = tensor->getTotalNumElements(), first = elements * part / parts, end = elements * (part + 1) / parts;
            if (end > first) tensor->memsetElementsAsync(stream, kOperandByte, first, end - first);
        }
    }
}

// A way in a contest: what it needs to run on one of the contest's operand slots, and how it did.
struct Contestant {
    std::function<std::function<void(Stream&)>(const Tensors& slot)> on;
    CudnnFrontendContestCandidate* candidate = nullptr;
    std::vector<std::function<void(Stream&)>> slots;
};

// Times the ways: every run finds the operands of `last_uses` that far back in the cache, and nothing else in it.
void timeContestants(std::vector<Contestant>& ways, const std::unordered_map<std::string, TensorNeed>& needs, const LastUses& last_uses, Stream& stream) {
    const TensorPlacement placement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    uint64_t slot_bytes = 1;
    for (const auto& [name, need] : needs) slot_bytes += TensorDescriptor(need.dtype, {need.elements}).getArraySizeInBytes();
    const int wanted = static_cast<int>(std::clamp<uint64_t>(ceilDiv(kSlotBytesTarget, slot_bytes), 1, kMaxSlots));
    const int slot_count = std::max(1, std::min(wanted, cudnnFrontendContestRotationSlots(slot_bytes, placement, 2 * ContestColdStart::bytes(stream.getGpuNum()), ways.size())));
    ContestColdStart cold(placement, stream);
    std::vector<Tensors> slots(static_cast<size_t>(slot_count));
    for (Tensors& slot : slots) {
        for (const auto& [name, need] : needs) {
            Tensor tensor(placement, TensorDescriptor(need.dtype, {need.elements}));
            tensor.fill(kOperandValue, stream);
            slot.emplace(name, std::move(tensor));
        }
    }
    std::vector<CudnnFrontendContestCandidate*> candidates;
    for (size_t w = 0; w < ways.size(); ++w) {
        ways[w].candidate->plan_index = static_cast<int64_t>(w);  // a tie is the earlier way's
        for (const Tensors& slot : slots) ways[w].slots.push_back(ways[w].on(slot));
        candidates.push_back(ways[w].candidate);
    }
    const std::vector<Placed> placed = placements(last_uses, [&](const std::string& name) -> uint64_t {
        const auto found = slots.front().find(name);
        return found == slots.front().end() ? 0 : slots.size() * found->second.getArraySizeInBytes();
    });
    const Contestant* selected = nullptr;
    runTimedContest(
        stream, candidates, [&](const CudnnFrontendContestCandidate& candidate) { selected = &ways.at(static_cast<size_t>(candidate.plan_index)); },
        [&](int iteration) { selected->slots[static_cast<size_t>(iteration) % slots.size()](stream); }, "Stitched kernels",
        static_cast<uint32_t>(slots.size()), [&]() {
            cold.emptyCache(stream);
            for (const Placed& operands : placed) {
                for (Tensors& slot : slots) {
                    std::vector<Tensor*> tensors;
                    for (const std::string& name : operands.names) tensors.push_back(&slot.at(name));
                    // Several slots are of small tensors, all of them in the cache whatever the order.
                    writeTogether(tensors, tensors.size() > 1 && slots.size() == 1 ? kPartsTogether : 1, stream);
                }
                cold.useOtherMemory(operands.other_memory, stream);
            }
        });
    stream.synchronize();
    for (Contestant& way : ways) way.slots.clear();  // and with them the contest's tensors
}

// The same of the ways to run a unit's kernels.
void timeWays(std::vector<Way>& ways, const LastUses& last_uses, Stream& stream) {
    std::unordered_map<std::string, TensorNeed> needs;
    std::vector<Contestant> contestants;
    for (Way& way : ways) {
        addNeeds(way.kernels, needs);
        contestants.push_back({[&way, device_num = stream.getGpuNum()](const Tensors& slot) -> std::function<void(Stream&)> {
                                   return [bound = std::make_shared<const StitchedKernels::Bound>(way.kernels, slot, device_num)](Stream& on) { bound->run(on); };
                               },
                               &way.candidate,
                               {}});
    }
    timeContestants(contestants, needs, last_uses, stream);
}

struct KeptContests {
    std::mutex mutex;  // held through a contest: two are not timed at once
    std::map<std::string, std::vector<StitchedKernels::Timed>> results;
    std::map<std::string, size_t> fastest_of;  // StitchedKernels::fastestOf's, by its candidates
    std::map<std::string, std::vector<WayTimed>> of_ways;  // timeWaysToRun's
    uint64_t timed = 0;
};
KeptContests& keptContests() {
    static KeptContests kept;
    return kept;
}
constexpr size_t kKeptResults = 1024;

// What a contest's result depends on, known before anything is compiled: the device, every kernel as it is given to the
// stitcher (its text, and its tensors' names, dtypes and sizes), what is read after them and where their inputs are.
std::string contestKey(const std::vector<KernelSource>& sources, const std::set<std::string>& stored, const LastUses& last_uses, int device_num) {
    std::ostringstream key;
    key << "gpu=" << device_num;
    for (const auto& [name, bytes] : last_uses) key << "|used=" << name << ':' << bytes;
    for (const KernelSource& kernel : sources) {
        key << "\n|kernel=" << kernel.label << '|' << kernel.channels << '|' << kernel.block_threads << '|' << kernel.elements_per_slot << '|' << kernel.output_slot << '|' << kernel.sensitive << '|'
            << kernel.register_limit;
        for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs}) {
            key << (ports == &kernel.outputs ? "|out" : "|in");
            for (const KernelPort& port : *ports) {
                key << '|' << port.name << ':' << port.tensor << ':' << static_cast<int>(port.dtype) << ':' << static_cast<int>(port.access) << ':' << port.elements << ':'
                    << (stored.contains(port.tensor) ? "stored" : "");
                if (port.access == KernelStitcher::PortAccess::Mapped) key << ":at" << port.map.offset;
                if (port.access == KernelStitcher::PortAccess::Part) key << ":of" << port.part.slice << ',' << port.part.offset << ',' << port.part.span;
                for (const KernelStitcher::IndexMap::Step& step : port.map.steps) key << ':' << step.inner << ',' << step.extent << ',' << step.stride;
            }
        }
        key << '\n' << kernel.prelude << '\n' << kernel.attributes << '\n' << kernel.body << '\n' << kernel.value;
    }
    return key.str();
}

// The way to run a unit's kernels, by the contest: of those within kFewerKernelsTolerance of the fastest the one with the
// fewest kernels, and of these the fastest.
size_t chosenWay(const std::vector<Way>& ways, size_t fastest) {
    const double most = (1.0 + StitchedKernels::kFewerKernelsTolerance) * static_cast<double>(ways[fastest].candidate.score_ms);
    size_t chosen = fastest;
    for (size_t w = 0; w < ways.size(); ++w) {
        const Way& way = ways[w];
        if (way.candidate.failed || way.candidate.screened_out || static_cast<double>(way.candidate.score_ms) > most) continue;
        const size_t kernels = way.kernels.size(), least = ways[chosen].kernels.size();
        if (kernels < least || (kernels == least && way.candidate.score_ms < ways[chosen].candidate.score_ms)) chosen = w;
    }
    return chosen;
}

// The ways a contest of a unit runs: each grouping once, then the fused one held to its sensitive kernels' limits.
const std::vector<std::pair<Grouping, bool>>& contestWays() {
    static const std::vector<std::pair<Grouping, bool>> ways = {{Grouping::Separate, false}, {Grouping::SensitiveAlone, false}, {Grouping::Fused, false}, {Grouping::Fused, true}};
    return ways;
}

using Request = DirectKernelsCompiledAhead::Request;

// What a contest of a unit compiles, in two batches: every way's kernels but those held to a limit, with each sensitive
// kernel alone, which the limits come from (registerLimit); then the ways held to them. A way that does not plan is left
// to the contest, which says why.
void addContestRequests(const std::vector<KernelSource>& sources, const std::set<std::string>& stored, int device_num, std::vector<Request>& first) {
    std::vector<Groups> tried;
    for (const auto& [grouping, at_limit] : contestWays()) {
        if (at_limit) continue;
        const Groups groups = KernelStitcher::groupSequence(sources, grouping);
        if (std::find(tried.begin(), tried.end(), groups) != tried.end()) continue;
        tried.push_back(groups);
        try {
            addRequests(first, plan(sources, stored, groups, false, device_num), device_num);
        } catch (const std::exception&) {
        }
    }
    for (const KernelSource& source : sources)
        if (source.sensitive && source.register_limit == 0) first.push_back(requestOf(KernelStitcher::stitch({source}, {}), device_num, 0));
}

void addLimitedRequests(const std::vector<KernelSource>& sources, const std::set<std::string>& stored, int device_num, std::vector<Request>& second) {
    try {
        addRequests(second, plan(sources, stored, KernelStitcher::groupSequence(sources, Grouping::Fused), true, device_num), device_num);
    } catch (const std::exception&) {
    }
}

// The fastest way to run a unit's kernels, by the contest; fewer kernels in a near tie (chosenWay).
std::vector<Kernel> decide(const std::vector<FusableKernel>& sequence,
                           const std::vector<KernelSource>& sources,
                           const std::set<std::string>& stored,
                           const LastUses& network_last_uses,
                           StitchedKernels::Unit& unit,
                           Stream& stream) {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    const LastUses last_uses = toAnEighthOfTheCache(network_last_uses, ContestColdStart::bytes(stream.getGpuNum()));
    const std::string key = contestKey(sources, stored, last_uses, stream.getGpuNum());
    if (const auto found = kept.results.find(key); found != kept.results.end()) {
        unit.timed = found->second;
        unit.cached = true;
        const auto chosen = std::find_if(unit.timed.begin(), unit.timed.end(), [](const StitchedKernels::Timed& result) { return result.chosen; });
        return build(sequence, sources, stored, KernelStitcher::groupSequence(sources, chosen->grouping), chosen->at_limit, stream.getGpuNum());
    }

    // Every way's kernels compiled at once, on threads; each build below then finds its kernels compiled.
    std::vector<Request> first, second;
    addContestRequests(sources, stored, stream.getGpuNum(), first);
    const DirectKernelsCompiledAhead ahead(first);
    addLimitedRequests(sources, stored, stream.getGpuNum(), second);
    const DirectKernelsCompiledAhead limited(second);

    std::vector<Way> ways;
    std::vector<StitchedKernels::Timed> timed;
    std::vector<Groups> tried;
    for (const auto& [grouping, at_limit] : contestWays()) {
        const Groups groups = KernelStitcher::groupSequence(sources, grouping);
        if (!at_limit) {
            if (std::find(tried.begin(), tried.end(), groups) != tried.end()) continue;
            tried.push_back(groups);
        }
        Way way;
        way.grouping = grouping;
        way.at_limit = at_limit;
        StitchedKernels::Timed result;
        result.grouping = grouping;
        result.at_limit = at_limit;
        result.microseconds = std::numeric_limits<double>::infinity();
        try {
            way.kernels = build(sequence, sources, stored, groups, at_limit, stream.getGpuNum());
            // No limit found, or the kernel states its own: the way before this one is the same.
            const auto same_limit = [](const Kernel& a, const Kernel& b) { return a.register_limit == b.register_limit; };
            if (at_limit && !ways.empty() && ways.back().grouping == grouping &&
                std::equal(way.kernels.begin(), way.kernels.end(), ways.back().kernels.begin(), ways.back().kernels.end(), same_limit))
                continue;
            ways.push_back(std::move(way));
        } catch (const std::exception& error) {
            // The kernels as they are must run; a fused one the device or the compiler refuses is only not chosen.
            if (grouping == Grouping::Separate) throw;
            result.failure = error.what();
        }
        timed.push_back(std::move(result));
    }
    std::reverse(ways.begin(), ways.end());  // a tie is the way with the fewest kernels

    timeWays(ways, last_uses, stream);
    std::vector<CudnnFrontendContestCandidate*> candidates;
    for (Way& way : ways) {
        candidates.push_back(&way.candidate);
        for (StitchedKernels::Timed& result : timed) {
            if (result.grouping != way.grouping || result.at_limit != way.at_limit) continue;
            if (way.candidate.failed) result.failure = way.candidate.rejection_reason;
            if (!way.candidate.failed) result.microseconds = 1000.0 * static_cast<double>(way.candidate.score_ms);
        }
    }
    const std::optional<size_t> fastest = fastestCudnnFrontendContestCandidate(candidates);
    if (!fastest.has_value()) throw std::runtime_error("Stitched kernels: no way to run the kernels ran: " + timed.back().failure);
    Way& chosen = ways[chosenWay(ways, *fastest)];
    for (StitchedKernels::Timed& result : timed) result.chosen = result.grouping == chosen.grouping && result.at_limit == chosen.at_limit;
    if (kept.results.size() >= kKeptResults) kept.results.erase(kept.results.begin());
    kept.results.emplace(key, timed);
    ++kept.timed;
    unit.timed = std::move(timed);
    return std::move(chosen.kernels);
}

// A part of a sequence decided by itself (StitchedKernels::Unit), with what deciding it takes.
struct UnitOf {
    std::vector<FusableKernel> kernels;
    std::vector<KernelSource> own;
    std::set<std::string> read_after;  // what something outside the unit reads of what it makes
    LastUses uses;                     // where the unit finds its inputs
    bool timed = false;                // whether a fused kernel would hold a sensitive one
};

std::vector<UnitOf> unitsOf(const std::vector<FusableKernel>& sequence, const std::set<std::string>& stored, const LastUses& last_uses) {
    const std::vector<KernelSource> sources = sourcesOf(sequence);
    std::vector<UnitOf> units;
    LastUses uses = last_uses;  // as each part of the sequence finds them
    for (const std::vector<size_t>& members : KernelStitcher::groupSequence(sources, Grouping::Fused)) {
        UnitOf& unit = units.emplace_back();
        for (const size_t k : members) {
            unit.kernels.push_back(sequence[k]);
            unit.own.push_back(sources[k]);
        }
        unit.read_after = stored;
        for (size_t k = 0; k < sources.size(); ++k)
            if (std::find(members.begin(), members.end(), k) == members.end())
                for (const KernelPort& port : sources[k].inputs) unit.read_after.insert(port.tensor);
        unit.timed = unit.own.size() > 1 && std::any_of(unit.own.begin(), unit.own.end(), [](const KernelSource& kernel) { return kernel.sensitive; });
        unit.uses = uses;
        std::map<std::string, uint64_t> used;
        for (const KernelSource& kernel : unit.own)
            for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs})
                for (const KernelPort& port : *ports) used[port.tensor] = TensorDescriptor(port.dtype, {port.elements}).getArraySizeInBytes();
        uint64_t bytes = 0;
        for (const auto& [name, size] : used) bytes += size;
        for (auto& [name, since] : uses) since += bytes;
        for (const auto& [name, size] : used) uses[name] = 0;
    }
    return units;
}

}  // namespace

StitchedKernels::StitchedKernels(const std::vector<FusableKernel>& sequence, const std::set<std::string>& stored, const LastUses& last_uses, Stream& stream) {
    for (const UnitOf& of : unitsOf(sequence, stored, last_uses)) {
        Unit unit;
        for (const KernelSource& kernel : of.own) unit.kernels.push_back(kernel.label);
        std::vector<Kernel> made = of.timed ? decide(of.kernels, of.own, of.read_after, of.uses, unit, stream)
                                            : build(of.kernels, of.own, of.read_after, KernelStitcher::groupSequence(of.own, Grouping::Fused), false, stream.getGpuNum());
        for (Kernel& kernel : made) kernels_.push_back(std::move(kernel));
        units_.push_back(std::move(unit));
    }
    addNeeds(kernels_, tensors_);
}

size_t StitchedKernels::fastestOf(const std::vector<std::vector<FusableKernel>>& candidates,
                                  const std::set<std::string>& stored,
                                  const LastUses& last_uses,
                                  Stream& stream,
                                  DirectKernelsCompiledAhead* keeps) {
    if (candidates.empty()) throw std::invalid_argument("Stitched kernels: fastestOf takes a candidate at the least.");
    if (candidates.size() == 1) return 0;
    const int device_num = stream.getGpuNum();
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    const LastUses uses = toAnEighthOfTheCache(last_uses, ContestColdStart::bytes(device_num));
    std::vector<std::vector<KernelSource>> sources;
    std::string key = "fastest of";
    for (const std::vector<FusableKernel>& candidate : candidates) {
        sources.push_back(sourcesOf(candidate));
        key += "\n|candidate\n" + contestKey(sources.back(), stored, uses, device_num);
    }
    if (const auto found = kept.fastest_of.find(key); found != kept.fastest_of.end()) {
        if (detail::planAuditEnabled()) detail::emitPlanAuditNote("fastest-of", "candidate " + std::to_string(found->second) + " of " + std::to_string(candidates.size()) + ", as timed before");
        return found->second;
    }

    // Every candidate compiled at once, then each as one grouping, timed on the contest's own tensors.
    std::vector<Request> requests;
    for (const std::vector<KernelSource>& of : sources) {
        try {
            addRequests(requests, plan(of, stored, KernelStitcher::groupSequence(of, Grouping::Fused), false, device_num), device_num);
        } catch (const std::exception&) {
        }
    }
    DirectKernelsCompiledAhead ahead(requests);
    std::vector<Way> ways;
    std::vector<size_t> candidate_of;
    std::string failure;
    for (size_t c = 0; c < candidates.size(); ++c) {
        try {
            Way way;
            way.kernels = build(candidates[c], sources[c], stored, KernelStitcher::groupSequence(sources[c], Grouping::Fused), false, device_num);
            ways.push_back(std::move(way));
            candidate_of.push_back(c);
        } catch (const std::exception& error) {
            failure = error.what();
        }
    }
    if (ways.empty()) throw std::runtime_error("Stitched kernels: no candidate compiled: " + failure);
    timeWays(ways, uses, stream);
    std::vector<CudnnFrontendContestCandidate*> timed;
    for (Way& way : ways) timed.push_back(&way.candidate);
    const std::optional<size_t> fastest = fastestCudnnFrontendContestCandidate(timed);  // a tie is the earlier candidate's
    if (!fastest.has_value()) throw std::runtime_error("Stitched kernels: no candidate ran.");
    const size_t chosen = candidate_of[*fastest];
    if (keeps != nullptr) *keeps = std::move(ahead);
    if (detail::planAuditEnabled()) {
        // Each candidate's time in its order, "-" where it was not built or did not run.
        std::vector<std::string> times(candidates.size(), "-");
        for (size_t w = 0; w < ways.size(); ++w) {
            if (ways[w].candidate.failed || !std::isfinite(ways[w].candidate.score_ms)) continue;
            std::ostringstream us;
            us.precision(2);
            us << std::fixed << 1000.0 * static_cast<double>(ways[w].candidate.score_ms);
            times[candidate_of[w]] = us.str();
        }
        std::string what = "candidate " + std::to_string(chosen) + " of " + std::to_string(candidates.size()) + ", us:";
        for (const std::string& time : times) what += " " + time;
        detail::emitPlanAuditNote("fastest-of", what);
    }
    if (kept.fastest_of.size() >= kKeptResults) kept.fastest_of.erase(kept.fastest_of.begin());
    kept.fastest_of.emplace(key, chosen);
    ++kept.timed;
    return chosen;
}

std::vector<WayTimed> timeWaysToRun(const std::string& key, const std::vector<WayToRun>& ways, const std::unordered_map<std::string, StitchedKernels::TensorNeed>& needs, const StitchedKernels::LastUses& last_uses, Stream& stream) {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);  // two contests are not timed at once
    const LastUses uses = toAnEighthOfTheCache(last_uses, ContestColdStart::bytes(stream.getGpuNum()));
    std::string of = "gpu=" + std::to_string(stream.getGpuNum()) + key;
    for (const auto& [name, bytes] : uses) of += "|used=" + name + ':' + std::to_string(bytes);
    if (const auto found = kept.of_ways.find(of); found != kept.of_ways.end()) return found->second;
    std::vector<CudnnFrontendContestCandidate> candidates(ways.size());
    std::vector<Contestant> contestants;
    for (size_t w = 0; w < ways.size(); ++w) contestants.push_back({ways[w].on, &candidates[w], {}});
    timeContestants(contestants, needs, uses, stream);
    std::vector<WayTimed> timed;
    for (const CudnnFrontendContestCandidate& candidate : candidates)
        timed.push_back({candidate.failed ? std::numeric_limits<double>::infinity() : 1000.0 * static_cast<double>(candidate.score_ms), candidate.rejection_reason});
    if (kept.of_ways.size() >= kKeptResults) kept.of_ways.erase(kept.of_ways.begin());
    kept.of_ways.emplace(std::move(of), timed);
    return timed;
}

StitchedKernels::CompiledAhead::CompiledAhead(const std::vector<Of>& sequences, int device_num) {
    std::vector<Request> first, second;
    std::vector<std::pair<std::vector<KernelSource>, std::set<std::string>>> limited;  // planned once the first are compiled
    const uint64_t cache = ContestColdStart::bytes(device_num);
    for (const Of& of : sequences) {
        std::vector<UnitOf> units;
        try {
            units = unitsOf(*of.sequence, *of.stored, *of.last_uses);
        } catch (const std::exception&) {
            continue;  // the constructor says why
        }
        for (const UnitOf& unit : units) {
            if (!unit.timed) {
                try {
                    addRequests(first, plan(unit.own, unit.read_after, KernelStitcher::groupSequence(unit.own, Grouping::Fused), false, device_num), device_num);
                } catch (const std::exception&) {
                }
                continue;
            }
            // A contest of these kernels this process has decided compiles its chosen way alone.
            std::optional<StitchedKernels::Timed> decided;
            {
                KeptContests& kept = keptContests();
                const std::lock_guard<std::mutex> lock(kept.mutex);
                const auto found = kept.results.find(contestKey(unit.own, unit.read_after, toAnEighthOfTheCache(unit.uses, cache), device_num));
                if (found != kept.results.end())
                    for (const StitchedKernels::Timed& result : found->second)
                        if (result.chosen) decided = result;
            }
            if (decided.has_value()) {
                try {
                    addRequests(first, plan(unit.own, unit.read_after, KernelStitcher::groupSequence(unit.own, decided->grouping), decided->at_limit, device_num), device_num);
                } catch (const std::exception&) {
                }
                continue;
            }
            addContestRequests(unit.own, unit.read_after, device_num, first);
            limited.emplace_back(unit.own, unit.read_after);
        }
    }
    batches_.emplace_back(first);
    for (const auto& [own, read_after] : limited) addLimitedRequests(own, read_after, device_num, second);
    batches_.emplace_back(second);
}

size_t StitchedKernels::CompiledAhead::compiled() const {
    size_t compiled = 0;
    for (const DirectKernelsCompiledAhead& batch : batches_) compiled += batch.compiled();
    return compiled;
}

StitchedKernels::StitchedKernels(const std::vector<FusableKernel>& sequence, const std::set<std::string>& stored, Grouping grouping, bool at_limit, Stream& stream) {
    const std::vector<KernelSource> sources = sourcesOf(sequence);
    kernels_ = build(sequence, sources, stored, KernelStitcher::groupSequence(sources, grouping), at_limit, stream.getGpuNum());
    addNeeds(kernels_, tensors_);
}

StitchedKernels::Bound::Bound(const std::vector<Kernel>& kernels, const std::unordered_map<std::string, Tensor>& tensors, int device_num) {
    std::unordered_map<std::string, TensorNeed> needs;
    addNeeds(kernels, needs);
    for (const auto& [name, need] : needs) {
        const auto found = tensors.find(name);
        if (found == tensors.end()) throw std::invalid_argument("Stitched kernels: no tensor " + name + ".");
        requireDirectKernelTensor(found->second, device_num, need.dtype, need.elements, name.c_str());
        if (reinterpret_cast<uintptr_t>(found->second.getMemPtr<void>()) % need.alignment_bytes != 0)
            throw std::invalid_argument("Stitched kernels: tensor " + name + " is not aligned to " + std::to_string(need.alignment_bytes) + " bytes.");
        tensors_.push_back(found->second);
    }
    launches_.resize(kernels.size());
    for (size_t k = 0; k < kernels.size(); ++k) {
        const Kernel& kernel = kernels[k];
        Launch& launch = launches_[k];
        launch.module = kernel.compiled.module;
        launch.function = kernel.compiled.function;
        launch.blocks = static_cast<unsigned int>(kernel.launch.blocks);
        launch.lines = static_cast<unsigned int>(kernel.launch.lines);
        launch.layers = static_cast<unsigned int>(kernel.launch.layers);
        launch.block_threads = kernel.text.block_threads;
        launch.scalars = kernel.launch.scalars;
        launch.pointers.reserve(kernel.text.arguments.size());  // the arguments point into it
        size_t scalar = 0;
        int of_struct = -1;
        for (const StitchedKernel::Argument& argument : kernel.text.arguments) {
            void* value = nullptr;
            size_t bytes = sizeof(void*);
            if (argument.is_scalar) {
                std::visit([&](auto& of) { value = &of, bytes = sizeof(of); }, launch.scalars[scalar++]);
            } else {
                launch.pointers.push_back(argument.absent ? nullptr : tensors.at(argument.name).getMemPtr<void>());
                value = &launch.pointers.back();
            }
            if (argument.of_struct < 0) {
                launch.arguments.push_back(value);
                continue;
            }
            // A struct's members, each at the next multiple of its size, as the compiler lays them out.
            if (argument.of_struct != of_struct) {
                of_struct = argument.of_struct;
                launch.structs.emplace_back();
            }
            std::vector<std::byte>& members = launch.structs.back();
            const size_t at = (members.size() + bytes - 1) / bytes * bytes;
            members.resize(at + bytes);
            std::memcpy(members.data() + at, value, bytes);
            if (at == 0) launch.arguments.push_back(nullptr);  // its place among the arguments
        }
        for (std::vector<std::byte>& members : launch.structs) members.resize((members.size() + 7) / 8 * 8);  // a struct's own size
        size_t next = 0;
        for (void*& value : launch.arguments)
            if (value == nullptr) value = launch.structs[next++].data();
    }
}

void StitchedKernels::Bound::run(Stream& stream) const {
    ScopedGpu scoped(stream.getGpuNum());
    for (const Launch& launch : launches_) {
        CU_CHECK(cuLaunchKernel(launch.function, launch.blocks, launch.lines, launch.layers, launch.block_threads, 1, 1, 0, stream.getStream(),
                                const_cast<void**>(launch.arguments.data()), nullptr));
    }
}

void StitchedKernels::run(const std::unordered_map<std::string, Tensor>& tensors, Stream& stream) const { bind(tensors, stream.getGpuNum()).run(stream); }

uint64_t stitchedKernelContestsTimed() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    return kept.timed;
}

void clearStitchedKernelContestsForTests() {
    KeptContests& kept = keptContests();
    const std::lock_guard<std::mutex> lock(kept.mutex);
    kept.results.clear();
    kept.fastest_of.clear();
    kept.of_ways.clear();
}

}  // namespace ThorImplementation
