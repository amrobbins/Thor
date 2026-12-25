#include "Utilities/Expression/StitchedKernels.h"

#include "Utilities/Common/ContestColdStart.h"
#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/CudaHelpers.h"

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

// The standard loop's launch: a thread a slot.
FusableLaunch standardLaunch(const StitchedKernel& text) {
    FusableLaunch launch;
    const unsigned long long packets = text.elements / text.elements_per_slot;
    launch.blocks = ceilDiv(packets, KernelStitcher::kStandardLoopThreads);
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

// The sequence in one grouping, compiled, with its launches. at_limit: its fused kernels held to their sensitive ones'
// limits (StitchedKernels.h); a limit a kernel states is kept either way.
std::vector<Kernel> build(const std::vector<FusableKernel>& sequence,
                          const std::vector<KernelSource>& sources,
                          const std::set<std::string>& stored,
                          const Groups& groups,
                          bool at_limit,
                          int device_num) {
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
        kernel.compiled = compile(kernel.text, device_num, kernel.register_limit);
        kernel.launch = kernel.text.owner < 0 ? standardLaunch(kernel.text)
                                              : sequence[group[static_cast<size_t>(kernel.text.owner)]].launch(kernel.compiled);
        const size_t scalars = static_cast<size_t>(std::count_if(kernel.text.arguments.begin(), kernel.text.arguments.end(), [](const auto& argument) { return argument.is_scalar; }));
        if (kernel.launch.scalars.size() != scalars) throw std::invalid_argument("Stitched kernels: " + kernel.text.name + "'s launch has other scalars than its source.");
        if (kernel.launch.blocks == 0 || kernel.launch.blocks > kMaxBlocks) throw std::invalid_argument("Stitched kernels: " + kernel.text.name + " has no launch of 1 to 2^31 blocks.");
        for (const uint64_t extent : {kernel.launch.lines, kernel.launch.layers})
            if (extent == 0 || extent > kMaxLayers) throw std::invalid_argument("Stitched kernels: " + kernel.text.name + " has no launch of 1 to 65535 lines and layers.");
        kernels.push_back(std::move(kernel));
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
    std::vector<StitchedKernels::Bound> slots;  // the kernels on each of the contest's operand slots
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

// Times the ways of a unit: every run finds the operands of `last_uses` that far back in the cache, and nothing else in it.
void timeWays(std::vector<Way>& ways, const LastUses& last_uses, Stream& stream) {
    const TensorPlacement placement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    std::unordered_map<std::string, TensorNeed> needs;
    for (const Way& way : ways) addNeeds(way.kernels, needs);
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
        ways[w].candidate.plan_index = static_cast<int64_t>(w);  // a tie is the earlier way's
        for (const Tensors& slot : slots) ways[w].slots.emplace_back(ways[w].kernels, slot, stream.getGpuNum());
        candidates.push_back(&ways[w].candidate);
    }
    const std::vector<Placed> placed = placements(last_uses, [&](const std::string& name) -> uint64_t {
        const auto found = slots.front().find(name);
        return found == slots.front().end() ? 0 : slots.size() * found->second.getArraySizeInBytes();
    });
    const Way* selected = nullptr;
    runTimedContest(
        stream, candidates, [&](const CudnnFrontendContestCandidate& candidate) { selected = &ways.at(static_cast<size_t>(candidate.plan_index)); },
        [&](int iteration) { selected->slots[static_cast<size_t>(iteration) % slots.size()].run(stream); }, "Stitched kernels",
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
    for (Way& way : ways) way.slots.clear();  // and with them the contest's tensors
}

struct KeptContests {
    std::mutex mutex;  // held through a contest: two are not timed at once
    std::map<std::string, std::vector<StitchedKernels::Timed>> results;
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
        key << "\n|kernel=" << kernel.label << '|' << kernel.channels << '|' << kernel.block_threads << '|' << kernel.elements_per_slot << '|' << kernel.sensitive << '|'
            << kernel.register_limit;
        for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs}) {
            key << (ports == &kernel.outputs ? "|out" : "|in");
            for (const KernelPort& port : *ports)
                key << '|' << port.name << ':' << port.tensor << ':' << static_cast<int>(port.dtype) << ':' << static_cast<int>(port.access) << ':' << port.elements << ':'
                    << (stored.contains(port.tensor) ? "stored" : "");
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

    std::vector<Way> ways;
    std::vector<StitchedKernels::Timed> timed;
    std::vector<Groups> tried;
    std::vector<std::pair<Grouping, bool>> wanted = {{Grouping::Separate, false}, {Grouping::SensitiveAlone, false}, {Grouping::Fused, false}, {Grouping::Fused, true}};
    for (const auto& [grouping, at_limit] : wanted) {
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

}  // namespace

StitchedKernels::StitchedKernels(const std::vector<FusableKernel>& sequence, const std::set<std::string>& stored, const LastUses& last_uses, Stream& stream) {
    const std::vector<KernelSource> sources = sourcesOf(sequence);
    LastUses uses = last_uses;  // as each part of the sequence finds them
    for (const std::vector<size_t>& members : KernelStitcher::groupSequence(sources, Grouping::Fused)) {
        Unit unit;
        std::vector<FusableKernel> kernels;
        std::vector<KernelSource> own;
        for (const size_t k : members) {
            kernels.push_back(sequence[k]);
            own.push_back(sources[k]);
            unit.kernels.push_back(sources[k].label);
        }
        std::set<std::string> read_after = stored;
        for (size_t k = 0; k < sources.size(); ++k)
            if (std::find(members.begin(), members.end(), k) == members.end())
                for (const KernelPort& port : sources[k].inputs) read_after.insert(port.tensor);
        // Whether a fused kernel would hold a sensitive one.
        const bool timed = own.size() > 1 && std::any_of(own.begin(), own.end(), [](const KernelSource& kernel) { return kernel.sensitive; });
        std::vector<Kernel> made = timed ? decide(kernels, own, read_after, uses, unit, stream)
                                         : build(kernels, own, read_after, KernelStitcher::groupSequence(own, Grouping::Fused), false, stream.getGpuNum());
        for (Kernel& kernel : made) kernels_.push_back(std::move(kernel));
        units_.push_back(std::move(unit));
        std::map<std::string, uint64_t> used;
        for (const KernelSource& kernel : own)
            for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs})
                for (const KernelPort& port : *ports) used[port.tensor] = TensorDescriptor(port.dtype, {port.elements}).getArraySizeInBytes();
        uint64_t bytes = 0;
        for (const auto& [name, size] : used) bytes += size;
        for (auto& [name, since] : uses) since += bytes;
        for (const auto& [name, size] : used) uses[name] = 0;
    }
    addNeeds(kernels_, tensors_);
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
}

}  // namespace ThorImplementation
