#include "Utilities/Expression/KernelStitcher.h"

#include "Utilities/Expression/DirectConvSourceText.h"

#include <algorithm>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace ThorImplementation::KernelStitcher {

using namespace DirectConvText;

namespace {

const std::string kMark = "@stitch";
const std::string kSeparator = " ;; ";
const std::string kAnnotationText = kAnnotation;
// Puts a packet that was made in the variable the author's text loads one into, which may be of a type with less alignment.
const std::string kSetPacket =
    "template <typename Packet, typename Made>\n"
    "__device__ __forceinline__ void setPacket(Packet& into, const Made& made) { into = *reinterpret_cast<const Packet*>(&made); }\n\n";

std::string mark(const std::string& what, const std::vector<std::string>& fields) {
    std::string line = kMark + " " + what;
    for (const std::string& field : fields) {
        if (field.find(";;") != std::string::npos || field.find('\n') != std::string::npos)
            throw std::invalid_argument("Kernel stitcher: a mark's text is one expression: " + field);
        line += kSeparator + field;
    }
    return line + "\n";
}

std::string joinNames(const std::vector<std::string>& values) {
    std::string text;
    for (const std::string& value : values) text += (text.empty() ? "" : ", ") + value;
    return text;
}

std::vector<std::string> split(const std::string& text, const std::string& separator) {
    std::vector<std::string> parts;
    size_t at = 0;
    for (size_t next = text.find(separator); next != std::string::npos; next = text.find(separator, at)) {
        parts.push_back(text.substr(at, next - at));
        at = next + separator.size();
    }
    parts.push_back(text.substr(at));
    return parts;
}

const KernelPort& portNamed(const std::vector<KernelPort>& ports, const std::string& name, const std::string& label) {
    for (const KernelPort& port : ports)
        if (port.name == name) return port;
    throw std::invalid_argument("Kernel stitcher: a mark of " + label + " names no port of it: " + name);
}

bool isIdentifier(const std::string& text) {
    if (text.empty() || (text[0] >= '0' && text[0] <= '9')) return false;
    return std::all_of(text.begin(), text.end(),
                       [](char c) { return c == '_' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); });
}

// Whether the elements of a slot are at one place of a Mapped port's tensor.
bool isOneValue(const IndexMap& map, uint32_t slot) {
    return std::all_of(map.steps.begin(), map.steps.end(), [&](const IndexMap::Step& step) { return step.inner % slot == 0; });
}
// Whether the elements beside each other are beside each other in the tensor too.
bool isByElement(const IndexMap& map) { return !map.steps.empty() && map.steps.front().inner == 1 && map.steps.front().stride == 1; }
// Whether a slot is at one place there, or is the packets of a slot there. No other slot can be loaded or stored.
bool holdsSlots(const IndexMap& map, uint32_t slot) {
    if (isOneValue(map, slot)) return true;
    return isByElement(map) && map.offset % slot == 0 && map.steps.front().extent % slot == 0 &&
           std::all_of(map.steps.begin() + 1, map.steps.end(), [&](const IndexMap::Step& step) { return step.inner % slot == 0 && step.stride % slot == 0; });
}
// Whether every slot is in one place of a port's tensor, or, of a Part's, wholly in it or not in it.
bool isInOnePlace(const KernelPort& port, uint32_t slot) {
    if (port.access == PortAccess::Part) return port.part.slice % slot == 0 && port.part.offset % slot == 0 && port.part.span % slot == 0;
    return port.access != PortAccess::Mapped || holdsSlots(port.map, slot);
}
// Whether a tensor's elements are loaded or stored a slot at a time: its dtype counts for the slot's size.
bool isInSlots(const KernelPort& port) { return port.access == PortAccess::Elementwise || port.access == PortAccess::Part || (port.access == PortAccess::Mapped && isByElement(port.map)); }

// Why the map is not one of a tensor of so many elements for each of a kernel's `elements`; empty where it is. An output's
// elements are each written once.
std::string whyNoMap(const IndexMap& map, uint64_t elements, uint64_t of_tensor, bool output) {
    uint64_t inner = 1, last = map.offset;
    for (const IndexMap::Step& step : map.steps) {
        if (step.extent < 2 || step.stride == 0 || step.inner % inner != 0 || elements % (step.inner * step.extent) != 0) return "its steps are not of its kernel's elements";
        if (output && last - map.offset >= step.stride) return "it writes an element twice";
        inner = step.inner * step.extent;
        last += (step.extent - 1) * step.stride;
    }
    if (output && !isOnePlaceEach(map, elements)) return "it writes an element twice";
    return last < of_tensor ? "" : "it is past the tensor's end";
}

// The elements of a group's elementwise tensors. The kernels before a loop's owner run at its load and those after it at
// its store, and its input and output may differ in size (a reduction's do): each side has a size of its own, 0 where it
// has no kernel. Without an owner every kernel is of the one size, `after`. The owner's own tensors are checked by the edges.
struct GroupElements {
    uint64_t before = 0, after = 0;
    // The side an index of the k-th kernel's elements is in.
    [[nodiscard]] uint64_t of(size_t kernel, int owner) const { return static_cast<int>(kernel) < owner ? before : after; }
};

// Those and the channels, or why there are none. The channels are the group's, one count, but of an owner whose slots differ
// from side to side (KernelSource::output_slot): its sides have counts of their own, as they have sizes.
std::string groupShape(const std::vector<const KernelSource*>& kernels, GroupElements& sizes, GroupElements& channels) {
    sizes = {};
    channels = {};
    const auto owner = std::find_if(kernels.begin(), kernels.end(), [](const KernelSource* kernel) { return kernel->ownsLoop(); });
    const bool of_a_side = owner != kernels.end() && (*owner)->output_slot != 0;
    for (auto at = kernels.begin(); at != kernels.end(); ++at) {
        const KernelSource* const kernel = *at;
        const bool is_before = owner != kernels.end() && at < owner;
        uint64_t& elements = is_before ? sizes.before : sizes.after;
        if (kernel->channels != 0) {
            for (uint64_t* const side : {&channels.before, &channels.after}) {
                if (of_a_side && !kernel->ownsLoop() && side != (is_before ? &channels.before : &channels.after)) continue;
                if (*side != 0 && *side != kernel->channels) return "their channels differ";
                *side = kernel->channels;
            }
        }
        if (kernel->ownsLoop()) continue;
        for (const std::vector<KernelPort>* ports : {&kernel->inputs, &kernel->outputs}) {
            for (const KernelPort& port : *ports) {
                if (port.access != PortAccess::Elementwise) continue;
                if (elements != 0 && elements != port.elements) return "their elements differ";
                elements = port.elements;
            }
        }
    }
    return {};
}

std::string whyNoGroup(const std::vector<const KernelSource*>& kernels) {
    std::map<std::string, std::pair<size_t, const KernelPort*>> made;
    std::optional<size_t> owner;
    for (size_t k = 0; k < kernels.size(); ++k) {
        const KernelSource& kernel = *kernels[k];
        if (kernel.opted_out && kernels.size() > 1) return kernel.label + " has opted out of fusing";
        if (kernel.ownsLoop()) {
            if (owner.has_value()) return kernels[*owner]->label + " and " + kernel.label + " each have a loop of their own";
            owner = k;
        }
        bool connected = false;
        for (const KernelPort& input : kernel.inputs) {
            const auto from = made.find(input.tensor);
            if (from == made.end()) continue;
            if (from->second.second->access != PortAccess::Elementwise)
                return kernels[from->second.first]->label + " does not write " + input.tensor + " element by element";
            if (input.access != PortAccess::Elementwise) return kernel.label + " does not read " + input.tensor + " element by element";
            if (owner.has_value() && k > *owner && from->second.first < *owner)
                return kernel.label + " reads " + input.tensor + ", made before " + kernels[*owner]->label + "'s loop stores";
            connected = true;
        }
        if (k > 0 && !connected) return kernel.label + " reads nothing the kernels before it make";
        for (const KernelPort& output : kernel.outputs) made[output.tensor] = {k, &output};
    }
    if (owner.has_value()) {
        // What runs before the loop's owner is for its one load.
        std::set<std::string> loaded;
        for (const KernelPort& input : kernels[*owner]->inputs)
            if (const auto from = made.find(input.tensor); from != made.end() && from->second.first < *owner) loaded.insert(input.tensor);
        if (loaded.size() > 1) return kernels[*owner]->label + " reads several tensors the kernels before it make";
    }
    GroupElements sizes, channels;
    if (const std::string why = groupShape(kernels, sizes, channels); !why.empty()) return why;
    if (owner.has_value()) {
        const KernelSource& loop = *kernels[*owner];
        if (channels.before % loop.elements_per_slot != 0 || channels.after % (loop.output_slot != 0 ? loop.output_slot : loop.elements_per_slot) != 0)
            return "a slot of " + loop.label + " crosses rows of the channels";
        for (size_t k = 0; k < kernels.size(); ++k)
            for (const std::vector<KernelPort>* ports : {&kernels[k]->inputs, &kernels[k]->outputs})
                for (const KernelPort& port : *ports)
                    if (!isInOnePlace(port, k > *owner && loop.output_slot != 0 ? loop.output_slot : loop.elements_per_slot))
                        return "a slot of " + loop.label + " is in several places of " + port.tensor;
    }
    return {};
}

std::vector<const KernelSource*> pointers(const std::vector<KernelSource>& kernels) {
    std::vector<const KernelSource*> out;
    for (const KernelSource& kernel : kernels) out.push_back(&kernel);
    return out;
}

// Whether a slot is in one place of every tensor that is Mapped, of the kernels before `end`.
bool inOnePlace(const std::vector<const KernelSource*>& kernels, uint32_t slot, size_t end) {
    for (size_t k = 0; k < end; ++k)
        for (const std::vector<KernelPort>* ports : {&kernels[k]->inputs, &kernels[k]->outputs})
            for (const KernelPort& port : *ports)
                if (!isInOnePlace(port, slot)) return false;
    return true;
}

// The standard loop's slot: 16 bytes of the narrowest elementwise tensor, or fewer elements where the tensors (or the
// channels, or what a Mapped tensor holds together) are not a multiple of that. A launch of more blocks than kSpreadBlocks
// whose slot is fewer has threads that take several, up to 16 bytes of that tensor (zip 2553, RTX 5090: 2 to 4 % less time of
// networks with groups of 4 and 8 bytes a slot).
struct StandardLoop {
    uint32_t slot = 1, slots_per_thread = 1;
};
constexpr uint64_t kSpreadBlocks = 768;  // as the concatenate's launches, which were measured on both sides of it (Concatenate.cu)

StandardLoop standardLoop(const std::vector<const KernelSource*>& kernels, const GroupElements& sizes, uint64_t channels) {
    uint32_t narrowest = 4;
    bool by_channel = false;
    for (const KernelSource* kernel : kernels) {
        for (const std::vector<KernelPort>* ports : {&kernel->inputs, &kernel->outputs}) {
            for (const KernelPort& port : *ports) {
                if (isInSlots(port)) narrowest = std::min(narrowest, elementBytes(port.dtype));
                by_channel = by_channel || port.access == PortAccess::Channel;
            }
        }
    }
    StandardLoop loop;
    const uint32_t widest = 16 / narrowest;
    const auto fits = [&](uint32_t slot) { return sizes.after % slot == 0 && (!by_channel || channels % slot == 0) && inOnePlace(kernels, slot, kernels.size()); };
    for (loop.slot = widest; loop.slot > 1 && !fits(loop.slot);) loop.slot /= 2;
    while (loop.slot * loop.slots_per_thread < widest && sizes.after / loop.slot > kSpreadBlocks * kStandardLoopThreads * loop.slots_per_thread) loop.slots_per_thread *= 2;
    return loop;
}

// An element of an Other port's tensor, or of one that is read as it is (isNumber), which may be of a type no value of a kernel is.
uint32_t otherElementBytes(DataType dtype) { return dtype == DataType::UINT8 ? 1U : dtype == DataType::UINT32 ? 4U : dtype == DataType::INT64 ? 8U : elementBytes(dtype); }
// Whether a port is one integer for all of its kernel's elements, which its text has as it is and no FP32 value.
bool isNumber(const KernelPort& port) { return port.dtype == DataType::INT64 && port.access == PortAccess::Mapped && port.map.steps.empty(); }

// The parameter of the name, among those the kernel's author wrote or in a struct of them; null where there is none.
const KernelParameter* parameterNamed(const std::vector<KernelParameter>& parameters, const std::string& name) {
    for (const KernelParameter& parameter : parameters) {
        if (parameter.members.empty() && parameter.name == name) return &parameter;
        if (const KernelParameter* const member = parameterNamed(parameter.members, name); member != nullptr) return member;
    }
    return nullptr;
}

std::string num(uint64_t value) { return std::to_string(value) + "ull"; }

std::string standardLoopBody(uint64_t channels, const StandardLoop& loop) {
    const std::string at = "at";
    const uint32_t slot = loop.slot;
    std::string text;
    if (loop.slots_per_thread > 1) {
        // Slot s of a warp's threads are beside each other. All are loaded before the first is computed and stored.
        text += "  // A thread takes " + std::to_string(loop.slots_per_thread) + " slots of " + std::to_string(slot) + " elements, " + std::to_string(kStandardLoopThreads) + " slots apart.\n";
        text += "  const unsigned long long packet = static_cast<unsigned long long>(blockIdx.x) * " + num(uint64_t{kStandardLoopThreads} * loop.slots_per_thread) + " + threadIdx.x;\n";
        text += "  if (packet >= packets) return;\n";
        const auto guard = [](uint32_t s) { return s == 0 ? std::string() : "has" + std::to_string(s); };  // whether the thread has the slot
        for (uint32_t s = 0; s < loop.slots_per_thread; ++s) {
            const std::string n = std::to_string(s), of_slot = "at" + n;
            if (s != 0) text += "  const bool " + guard(s) + " = packet + " + num(uint64_t{s} * kStandardLoopThreads) + " < packets;\n";
            text += "  const unsigned long long " + of_slot + " = (packet + " + num(uint64_t{s} * kStandardLoopThreads) + ") * " + num(slot) + ";\n";
            text += mark("channels early", {n, guard(s), "(" + of_slot + " % " + num(std::max<uint64_t>(channels, 1)) + ")"});
            text += Marks::early(s, guard(s), of_slot);
        }
        for (uint32_t s = 0; s < loop.slots_per_thread; ++s) {
            const std::string n = std::to_string(s);
            text += s == 0 ? "  {\n" : "  if (" + guard(s) + ") {\n";
            text += mark("channels", {n});
            text += mark("element", {n, "at" + n});
            text += "  }\n";
        }
        return text;
    }
    text += "  // A thread takes one slot of " + std::to_string(slot) + " elements.\n";
    text += "  const unsigned long long packet = static_cast<unsigned long long>(blockIdx.x) * " + num(kStandardLoopThreads) + " + threadIdx.x;\n";
    text += "  if (packet >= packets) return;\n";
    text += "  const unsigned long long at = packet * " + num(slot) + ";\n";
    text += Marks::setup("(at % " + num(std::max<uint64_t>(channels, 1)) + ")");
    text += Marks::early(0, "", at);
    text += mark("element", {"0", at});
    return text;
}

}  // namespace

namespace Marks {

std::string setup(const std::string& channel) { return mark("setup", {channel}); }
std::string early(uint32_t slot, const std::string& guard, const std::string& index) { return mark("early", {std::to_string(slot), guard, index}); }
std::string load(const std::string& port, uint32_t slot, const std::string& index, const std::vector<std::string>& values) {
    return mark("load", {port, std::to_string(slot), index, joinNames(values)});
}
std::string store(const std::string& port, uint32_t slot, const std::string& index, const std::vector<std::string>& values) {
    return mark("store", {port, std::to_string(slot), index, joinNames(values)});
}

}  // namespace Marks

IndexMap indexMapOf(const std::vector<IndexAxis>& axes, uint64_t offset) {
    IndexMap map;
    map.offset = offset;
    uint64_t inner = 1;
    for (auto axis = axes.rbegin(); axis != axes.rend(); ++axis) {
        if (axis->stride != 0 && axis->extent > 1) {
            if (!map.steps.empty() && map.steps.back().inner * map.steps.back().extent == inner && map.steps.back().stride * map.steps.back().extent == axis->stride) {
                map.steps.back().extent *= axis->extent;
            } else {
                map.steps.push_back({inner, axis->extent, axis->stride});
            }
        }
        inner *= axis->extent;
    }
    return map;
}

bool isOnePlaceEach(const IndexMap& map, uint64_t elements) {
    uint64_t places = 1;
    for (const IndexMap::Step& step : map.steps) places *= step.extent;
    return places == elements;
}

void validateSequence(const std::vector<KernelSource>& sequence) {
    std::map<std::string, const KernelPort*> seen;  // a tensor's first port
    std::set<std::string> made, read;
    for (const KernelSource& kernel : sequence) {
        const auto refuse = [&](const std::string& why) { throw std::invalid_argument("Kernel stitcher: " + kernel.label + ": " + why); };
        if (!isIdentifier(kernel.label)) refuse("a label is an identifier");
        if (kernel.ownsLoop() == !kernel.value.empty()) refuse("a kernel has a loop's body or a text for an element, one of the two");
        if (kernel.ownsLoop()) {
            if (kernel.block_threads == 0) refuse("a loop has its block's threads");
            const uint32_t slot = kernel.elements_per_slot;
            const auto is_slot = [](uint32_t elements) { return elements == 1 || elements == 2 || elements == 4 || elements == 8; };
            if (!is_slot(slot) || (kernel.widest_slot != 0 && !is_slot(kernel.widest_slot)) || (kernel.output_slot != 0 && !is_slot(kernel.output_slot))) refuse("a slot is 1, 2, 4 or 8 elements");
            if (kernel.output_slot != 0 && kernel.parameters.empty()) refuse("only an annotated loop has an output's slot of its own");
            if (!kernel.parameters.empty()) {
                const size_t named = kernel.inputs.size() + kernel.outputs.size() + kernel.scalars.size();
                size_t written = 0;
                for (const KernelParameter& parameter : kernel.parameters) written += std::max<size_t>(parameter.members.size(), 1);
                bool all = named == written;
                for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs})
                    for (const KernelPort& port : *ports) all = all && parameterNamed(kernel.parameters, port.name) != nullptr;
                for (const KernelScalar& scalar : kernel.scalars) all = all && parameterNamed(kernel.parameters, scalar.name) != nullptr;
                if (!all) refuse("its function's parameters are its ports and scalars, each once");
            }
        } else if (!kernel.scalars.empty() || !kernel.parameters.empty()) {
            refuse("only a kernel with its own loop has scalars and parameters");
        }
        bool elementwise = false;
        uint64_t elements = 0;
        for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs})
            for (const KernelPort& port : *ports)
                if (port.access == PortAccess::Elementwise) elements = port.elements;
        std::set<std::string> names, own_inputs;
        for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs}) {
            const bool outputs = ports == &kernel.outputs;
            for (const KernelPort& port : *ports) {
                if (!isIdentifier(port.name) || !names.insert(port.name).second) refuse("its ports' names are different identifiers: " + port.name);
                if (port.tensor.empty() || port.elements == 0) refuse("port " + port.name + " has no tensor");
                if (!isValueDType(port.dtype) && !isFp8DType(port.dtype) && !(isNumber(port) && !outputs)) {
                    const bool its_own = port.access == PortAccess::Other && parameterNamed(kernel.parameters, port.name) != nullptr;
                    if (!its_own || (port.dtype != DataType::UINT8 && port.dtype != DataType::UINT32))
                        refuse("port " + port.name + " is not FP32, FP16, BF16 or FP8 (or UINT8 or UINT32, of a tensor that only the text of its author touches, or INT64, of one value for all elements)");
                }
                if (outputs && port.access == PortAccess::Channel) refuse("port " + port.name + ": an output is not one value a channel");
                if (port.access == PortAccess::Channel && port.elements != kernel.channels) refuse("port " + port.name + " is one value a channel");
                if (port.access == PortAccess::Mapped) {
                    if (kernel.ownsLoop()) refuse("port " + port.name + ": a Mapped port is of a kernel in any loop");
                    if (const std::string why = whyNoMap(port.map, elements, port.elements, outputs); !why.empty()) refuse("port " + port.name + "'s map: " + why);
                }
                if (port.access == PortAccess::Part) {
                    const KernelPart& part = port.part;
                    if (kernel.ownsLoop()) refuse("port " + port.name + ": a Part is of a kernel in any loop");
                    if (part.span == 0 || part.offset + part.span > part.slice || elements % part.slice != 0 || port.elements != elements / part.slice * part.span)
                        refuse("port " + port.name + " is no span of every slice of its kernel's elements");
                }
                if (port.access == PortAccess::Elementwise) {
                    elementwise = true;
                    if (kernel.channels != 0 && port.elements % kernel.channels != 0) refuse("port " + port.name + " is whole rows of its channels");
                }
                const auto [first, is_new] = seen.emplace(port.tensor, &port);
                if (!is_new && (first->second->dtype != port.dtype || first->second->elements != port.elements))
                    refuse("tensor " + port.tensor + " is of another dtype or size elsewhere");
                if (outputs) {
                    if (!made.insert(port.tensor).second) refuse("tensor " + port.tensor + " is made twice");
                    if (read.contains(port.tensor) || own_inputs.contains(port.tensor)) refuse("tensor " + port.tensor + " is read before it is made");
                } else {
                    own_inputs.insert(port.tensor);
                }
            }
        }
        if (!kernel.ownsLoop() && !elementwise) refuse("a kernel in any loop has an elementwise tensor");
        read.insert(own_inputs.begin(), own_inputs.end());
    }
}

std::string whyNotFused(const std::vector<KernelSource>& group, const KernelSource& next) {
    std::vector<const KernelSource*> kernels = pointers(group);
    kernels.push_back(&next);
    return whyNoGroup(kernels);
}

Groups groupSequence(const std::vector<KernelSource>& sequence, Grouping grouping) {
    validateSequence(sequence);
    Groups groups;
    for (size_t k = 0; k < sequence.size(); ++k) {
        bool joins = !groups.empty() && grouping != Grouping::Separate;
        if (joins && grouping == Grouping::SensitiveAlone) {
            joins = !sequence[k].sensitive;
            for (const size_t other : groups.back()) joins = joins && !sequence[other].sensitive;
        }
        if (joins) {
            std::vector<const KernelSource*> kernels;
            for (const size_t other : groups.back()) kernels.push_back(&sequence[other]);
            kernels.push_back(&sequence[k]);
            joins = whyNoGroup(kernels).empty();
        }
        if (joins) {
            groups.back().push_back(k);
        } else {
            groups.push_back({k});
        }
    }
    return groups;
}

namespace {

// One group being written.
class Writer {
   public:
    Writer(const std::vector<KernelSource>& group, const std::set<std::string>& stored) : group_(group), stored_(stored) {
        validateSequence(group);
        if (group.empty()) throw std::invalid_argument("Kernel stitcher: an empty group.");
        const std::vector<const KernelSource*> kernels = pointers(group);
        if (const std::string why = whyNoGroup(kernels); !why.empty()) throw std::invalid_argument("Kernel stitcher: not one kernel: " + why + ".");
        (void)groupShape(kernels, sizes_, channels_);
        out_.elements = sizes_.after != 0 ? sizes_.after : sizes_.before;
        out_.channels = sizes_.after != 0 ? channels_.after : channels_.before;
        for (size_t k = 0; k < group.size(); ++k) {
            if (group[k].ownsLoop()) out_.owner = static_cast<int>(k);
            for (const KernelPort& port : group[k].outputs) maker_[port.tensor] = k;
        }
        for (const KernelSource& kernel : group)
            for (const KernelPort& port : kernel.inputs)
                if (maker_.contains(port.tensor)) inside_.insert(port.tensor);
        if (out_.owner >= 0) {
            const KernelSource& owner = group[static_cast<size_t>(out_.owner)];
            out_.elements_per_slot = owner.elements_per_slot;
            const bool input_is_made = std::any_of(owner.inputs.begin(), owner.inputs.end(), [&](const KernelPort& port) { return isInside(port.tensor); });
            if (owner.only_fused && !input_is_made) throw std::invalid_argument("Kernel stitcher: " + owner.label + " is run only where its input is made in its kernel.");
            if (owner.widest_slot > owner.elements_per_slot && input_is_made) out_.elements_per_slot = chosenSlot(kernels);
            out_.block_threads = owner.block_threads;
            body_ = owner.body;
            scalars_ = owner.scalars;
        } else {
            const StandardLoop loop = standardLoop(kernels, sizes_, out_.channels);
            out_.elements_per_slot = loop.slot;
            out_.slots_per_thread = loop.slots_per_thread;
            out_.block_threads = kStandardLoopThreads;
            body_ = standardLoopBody(out_.channels, loop);
            scalars_ = {{"unsigned long long", "packets"}};
        }
        slot_before_ = slot_after_ = lanes_ = out_.elements_per_slot;
        if (out_.owner >= 0 && group[static_cast<size_t>(out_.owner)].output_slot != 0) slot_after_ = group[static_cast<size_t>(out_.owner)].output_slot;
        if (channels_.before % slot_before_ != 0 || channels_.after % slot_after_ != 0) throw std::invalid_argument("Kernel stitcher: a loop's slot crosses rows of the channels.");
    }

    StitchedKernel write() {
        const KernelSource* const owner = out_.owner >= 0 ? &group_[static_cast<size_t>(out_.owner)] : nullptr;
        const bool as_written = owner != nullptr && !owner->parameters.empty();
        std::ostringstream text;
        std::istringstream lines(body_);
        for (std::string line; std::getline(lines, line);) {
            const size_t at = line.find_first_not_of(' ');
            if (at != std::string::npos && line.compare(at, kAnnotationText.size(), kAnnotationText) == 0) {
                annotation(text, lines, line.substr(at + kAnnotationText.size() + 1));
                continue;
            }
            if (at == std::string::npos || line.compare(at, kMark.size(), kMark) != 0) {
                text << line << "\n";
                continue;
            }
            const std::vector<std::string> fields = split(line.substr(at + kMark.size() + 1), kSeparator);
            const std::string& what = fields.front();
            if (what == "setup" && fields.size() == 2) {
                setup(text, fields[1]);
            } else if (what == "channels early" && fields.size() == 4) {
                for (const auto& [kernel, port] : channelPorts(0, group_.size())) loadRaw(text, rawName(kernel, *port, fields[1]), pointer(kernel, *port), port->dtype, fields[2], fields[3]);
            } else if (what == "channels" && fields.size() == 2) {
                if (fields[1] == "0") ++setups_;
                for (const auto& [kernel, port] : channelPorts(0, group_.size())) channelValues(text, rawName(kernel, *port, fields[1]), kernel, *port);
            } else if (what == "early" && fields.size() == 4) {
                early(text, fields[1], fields[2], fields[3]);
            } else if (what == "element" && fields.size() == 3) {
                Values values;
                run(text, 0, group_.size(), fields[1], fields[2], values);
            } else if (what == "load" && fields.size() == 5) {
                load(text, fields[1], fields[2], fields[3], split(fields[4], ", "));
            } else if (what == "store" && fields.size() == 5) {
                store(text, fields[1], fields[2], fields[3], split(fields[4], ", "));
            } else {
                throw std::invalid_argument("Kernel stitcher: not a mark: " + line);
            }
        }
        if (!as_written && setups_ != 1) throw std::invalid_argument("Kernel stitcher: a loop has one setup mark.");

        std::vector<DataType> dtypes;
        std::string parameters;
        std::string absent;  // the parameters the author's text still names and the function no longer has
        int of_struct = -1;  // the struct of the author's whose members are being added
        const auto parameter = [&](const KernelPort& port, size_t kernel, bool output) {
            const KernelParameter* const written = isOwner(kernel) ? parameterNamed(owner->parameters, port.name) : nullptr;
            StitchedKernel::Argument argument;
            argument.of_struct = of_struct;
            if (!isArgument(port, output)) {
                if (written != nullptr && of_struct < 0) absent += "  " + written->type + " " + written->name + " = nullptr;\n";
                argument.absent = true;
                if (of_struct >= 0) out_.arguments.push_back(argument);
                return;
            }
            argument.name = port.tensor;
            argument.dtype = port.dtype;
            argument.elements = port.elements;
            argument.written = output;
            on(static_cast<int>(kernel) < out_.owner || (isOwner(kernel) && !output) ? Side::Before : Side::After);
            argument.alignment_bytes = port.access == PortAccess::Elementwise || port.access == PortAccess::Part || (port.access == PortAccess::Mapped && !isOneValue(port.map, lanes_))
                                           ? std::max(port.alignment_bytes, elementBytes(port.dtype) * packetElements(port.dtype))
                                           : std::max(port.alignment_bytes, otherElementBytes(port.dtype));
            out_.arguments.push_back(argument);
            if (of_struct >= 0) return;
            parameters += (parameters.empty() ? "" : ", ") +
                          (written != nullptr ? written->type : std::string(output ? "" : "const ") + storageType(port.dtype) + "*" +
                                                                    (owner != nullptr && owner->separate_memory ? " __restrict__" : "")) +
                          " " + pointer(kernel, port);
        };
        const auto scalar = [&](const std::string& type, const std::string& name) {
            StitchedKernel::Argument argument;
            argument.is_scalar = true;
            argument.name = name;
            argument.of_struct = of_struct;
            out_.arguments.push_back(argument);
            if (of_struct >= 0) return;
            parameters += (parameters.empty() ? "" : ", ") + type + " " + name;
        };
        if (as_written) {
            // The function's own parameters first, in its author's order.
            const auto as_the_author_has_it = [&](const KernelParameter& written) {
                const auto named = [&](const KernelPort& port) { return port.name == written.name; };
                const auto input = std::find_if(owner->inputs.begin(), owner->inputs.end(), named);
                const auto output = std::find_if(owner->outputs.begin(), owner->outputs.end(), named);
                if (input != owner->inputs.end()) {
                    parameter(*input, static_cast<size_t>(out_.owner), false);
                } else if (output != owner->outputs.end()) {
                    parameter(*output, static_cast<size_t>(out_.owner), true);
                } else {
                    scalar(written.type, written.name);
                }
            };
            int structs = 0;
            for (const KernelParameter& written : owner->parameters) {
                if (written.members.empty()) {
                    as_the_author_has_it(written);
                    continue;
                }
                parameters += (parameters.empty() ? "" : ", ") + written.type + " " + written.name;
                of_struct = structs++;
                for (const KernelParameter& member : written.members) as_the_author_has_it(member);
                of_struct = -1;
            }
        }
        for (size_t k = 0; k < group_.size(); ++k) {
            if (!(as_written && isOwner(k))) {
                for (const KernelPort& port : group_[k].inputs) parameter(port, k, false);
                for (const KernelPort& port : group_[k].outputs) parameter(port, k, true);
            }
            for (const std::vector<KernelPort>* ports : {&group_[k].inputs, &group_[k].outputs})
                for (const KernelPort& port : *ports) dtypes.push_back(port.dtype);
            out_.name += (k == 0 ? "" : "_") + group_[k].label;
        }
        if (!as_written)
            for (const KernelScalar& value : scalars_) scalar(value.type, value.name);
        // A profiler shows the name: what is in the kernel, as far as a name goes.
        constexpr size_t kMostName = 200;
        out_.name = ("thor_" + out_.name).substr(0, kMostName);
        std::string preludes = as_written ? owner->prelude : "";
        std::set<std::string> there;
        for (const KernelSource& kernel : group_)
            if (!kernel.ownsLoop() && there.insert(kernel.prelude).second) preludes += kernel.prelude;
        const bool states_slot = owner != nullptr && owner->widest_slot > owner->elements_per_slot;
        out_.source = formatIncludes(dtypes) + "\n" + (states_slot ? "#define THOR_STITCH_SLOT " + std::to_string(slot_before_) + "\n" : "") + (sets_packets_ ? kSetPacket : "") + preludes + "extern \"C\" __global__\nvoid " +
                      (as_written && !owner->attributes.empty() ? owner->attributes + " " : "") + out_.name + "(" + parameters + ") {\n" + absent + text.str() + "}\n";
        return std::move(out_);
    }

   private:
    // A tensor's FP32 values in a slot, by the element of the slot; by valueName: a tensor may be read by several maps.
    using Values = std::map<std::string, std::vector<std::string>>;
    [[nodiscard]] static std::string valueName(const KernelPort& port) {
        if (port.access == PortAccess::Part) return port.tensor + " part " + std::to_string(port.part.slice) + "," + std::to_string(port.part.offset) + "," + std::to_string(port.part.span);
        if (port.access != PortAccess::Mapped) return port.tensor;
        std::string name = port.tensor + " at " + std::to_string(port.map.offset);
        for (const IndexMap::Step& step : port.map.steps) name += " " + std::to_string(step.inner) + "," + std::to_string(step.extent) + "," + std::to_string(step.stride);
        return name;
    }
    // Whether the port has one value for the slot being written.
    [[nodiscard]] bool hasOneValue(const KernelPort& port) const { return port.access == PortAccess::Mapped && isOneValue(port.map, lanes_); }

    // The side of the loop that is being written: before it, what makes its input and its loads; after it, its stores and what
    // reads its output. lanes_ is that side's slot. Without an owner there is one side.
    enum class Side { Before, After };
    void on(Side side) { lanes_ = side == Side::Before ? slot_before_ : slot_after_; }

    [[nodiscard]] bool isOwner(size_t kernel) const { return out_.owner == static_cast<int>(kernel); }
    [[nodiscard]] bool isInside(const std::string& tensor) const { return inside_.contains(tensor); }
    [[nodiscard]] bool isStored(const std::string& tensor) const { return !isInside(tensor) || stored_.contains(tensor); }
    [[nodiscard]] bool isArgument(const KernelPort& port, bool output) const { return output ? isStored(port.tensor) : !isInside(port.tensor); }
    // The names of a kernel that joins a loop are its own; the owner's are as its text has them.
    [[nodiscard]] static std::string prefix(size_t kernel) { return "fused" + std::to_string(kernel) + "_"; }
    [[nodiscard]] std::string pointer(size_t kernel, const KernelPort& port) const { return isOwner(kernel) ? port.name : prefix(kernel) + port.name; }

    // The slot of a loop that takes any (KernelSource::widest_slot).
    [[nodiscard]] uint32_t chosenSlot(const std::vector<const KernelSource*>& kernels) const {
        const size_t owner = static_cast<size_t>(out_.owner);
        uint32_t narrowest = 4;
        for (size_t k = 0; k < owner; ++k) {
            for (const KernelPort& port : group_[k].inputs)
                if (isInSlots(port) && !isInside(port.tensor)) narrowest = std::min(narrowest, elementBytes(port.dtype));
            for (const KernelPort& port : group_[k].outputs)
                if (isInSlots(port) && isStored(port.tensor)) narrowest = std::min(narrowest, elementBytes(port.dtype));
        }
        const uint32_t least = group_[owner].elements_per_slot;
        uint32_t slot = std::max(least, std::min(group_[owner].widest_slot, 4 / narrowest));
        const size_t end = group_[owner].output_slot != 0 ? owner : kernels.size();  // whose slot it is
        while (slot > least && (channels_.before % slot != 0 || !inOnePlace(kernels, slot, end))) slot /= 2;
        return slot;
    }

    // Elements of dtype loaded or stored at once: a slot's, within 16 bytes.
    [[nodiscard]] uint32_t packetElements(DataType dtype) const { return std::min(lanes_, 16U / elementBytes(dtype)); }

    static std::string at(const std::string& pointer, const std::string& index, uint32_t offset) {
        return pointer + " + (" + index + (offset == 0 ? "" : " + " + std::to_string(offset)) + ")";
    }

    // A slot's elements at `pointer` as loaded: declared, and loaded under guard.
    void loadRaw(std::ostringstream& text, const std::string& name, const std::string& pointer, DataType dtype, const std::string& guard,
                 const std::string& index) const {
        const uint32_t per = packetElements(dtype), bytes = per * elementBytes(dtype);
        const std::string type = packetType(bytes, dtype);
        for (uint32_t first = 0; first < lanes_; first += per) {
            const std::string packet = name + "_raw" + std::to_string(first);
            text << "      " << type << " " << packet << (guard.empty() ? "" : "{}") << ";\n";
            text << "      " << (guard.empty() ? "" : "if (" + guard + ") ") << packet << " = *reinterpret_cast<const " << type << "*>(" << at(pointer, index, first)
                 << ");\n";
        }
    }
    // A loaded slot's elements in FP32. `which`: after each packet's name, where it is one of an array ("[u]"). FP8 comes out of
    // its format two at a time, in variables written to text; other dtypes' values are expressions of the packets.
    [[nodiscard]] std::vector<std::string> decoded(std::ostringstream& text, const std::string& name, DataType dtype, const std::string& which = "") const {
        const uint32_t per = packetElements(dtype), bytes = per * elementBytes(dtype);
        std::vector<std::string> values;
        if (isFp8DType(dtype) && per > 1) {
            for (uint32_t e = 0; e < lanes_; e += 2) {
                const std::string pair = name + "_pair" + std::to_string(e / 2);
                text << "      const float2 " << pair << " = "
                     << decodeFp8Pair("reinterpret_cast<const " + pairType(dtype) + "*>(&" + name + "_raw" + std::to_string(e / per * per) + which + ")[" + std::to_string(e % per / 2) + "]")
                     << ";\n";
                values.push_back(pair + ".x");
                values.push_back(pair + ".y");
            }
            return values;
        }
        for (uint32_t e = 0; e < lanes_; ++e)
            values.push_back(decode(packetLane(name + "_raw" + std::to_string(e / per * per) + which, bytes, dtype, e % per, /*for_write=*/false), dtype));
        return values;
    }
    // Where in a port's tensor the slot at `index` is. (Divisions by constants: multiplications, of 32 bits where the elements
    // are few enough.)
    [[nodiscard]] std::string placeOf(size_t kernel, const KernelPort& port, const std::string& index) const {
        if (port.access != PortAccess::Mapped && port.access != PortAccess::Part) return index;
        const uint64_t elements = sizes_.of(kernel, out_.owner);
        const bool narrow = std::max(elements, port.elements) <= uint64_t{1} << 32;
        const auto number = [&](uint64_t value) { return narrow ? std::to_string(value) + "u" : num(value); };
        const std::string element = narrow ? "static_cast<unsigned int>(" + index + ")" : "(" + index + ")";
        if (port.access == PortAccess::Part) {
            if (port.part.slice == elements) return element + " - " + number(port.part.offset);
            return element + " / " + number(port.part.slice) + " * " + number(port.part.span) + " + " + element + " % " + number(port.part.slice) + " - " + number(port.part.offset);
        }
        std::string place;
        for (const IndexMap::Step& step : port.map.steps) {
            const bool divides = step.inner != 1, wraps = step.inner * step.extent != elements, times = step.stride != 1, adds = port.map.steps.size() > 1 || port.map.offset != 0;
            std::string term = element;
            if (divides) term += " / " + number(step.inner);
            if (wraps) term += " % " + number(step.extent);
            if (times) term = (divides || wraps ? "(" + term + ")" : term) + " * " + number(step.stride);
            place += (place.empty() ? "" : " + ") + (adds && (divides || wraps || times) ? "(" + term + ")" : term);
        }
        if (port.map.offset != 0 || place.empty()) place += (place.empty() ? "" : " + ") + number(port.map.offset);
        return place;
    }
    // Whether the slot at `index` is in a Part's tensor. (What is before the span wraps round, past every span.)
    [[nodiscard]] std::string isInPart(size_t kernel, const KernelPort& port, const std::string& index) const {
        const bool narrow = sizes_.of(kernel, out_.owner) <= uint64_t{1} << 32;
        const auto number = [&](uint64_t value) { return narrow ? std::to_string(value) + "u" : num(value); };
        return "((" + std::string(narrow ? "static_cast<unsigned int>(" : "(") + index + ") % " + number(port.part.slice) + ") - " + number(port.part.offset) + " < " + number(port.part.span) + ")";
    }
    [[nodiscard]] static std::string inPartName(size_t kernel, const KernelPort& port) { return prefix(kernel) + port.name + "_has"; }

    // An operand of a joined kernel, for the slot at `index`: its elements, or its one value there.
    void loadOperand(std::ostringstream& text, const std::string& name, size_t kernel, const KernelPort& port, const std::string& guarded, const std::string& index) const {
        const std::string in_part = port.access == PortAccess::Part ? isInPart(kernel, port, index) : "";
        const std::string guard = guarded.empty() ? in_part : in_part.empty() ? guarded : guarded + " && " + in_part;
        if (!hasOneValue(port)) {
            loadRaw(text, name, pointer(kernel, port), port.dtype, guard, placeOf(kernel, port, index));
            return;
        }
        text << "      " << storageType(port.dtype) << " " << name << "_row" << (guard.empty() ? "" : "{}") << ";\n";
        text << "      " << (guard.empty() ? "" : "if (" + guard + ") ") << name << "_row = " << pointer(kernel, port) << "[" << placeOf(kernel, port, index) << "];\n";
    }
    // The values made for a tensor as a later kernel of the group reads them: FP32. Under a ScopedFp8RoundedBetweenKernels
    // a value of an FP8 tensor is rounded to FP8 first, as the tensor would hold it, two at a time: fused FP8 layers then
    // give what they give apart.
    [[nodiscard]] std::vector<std::string> asStored(std::ostringstream& text, const std::string& name, DataType dtype, const std::vector<std::string>& values) const {
        if (!isFp8DType(dtype) || !ScopedFp8RoundedBetweenKernels::active()) return values;
        std::vector<std::string> rounded;
        for (size_t e = 0; e < values.size(); e += 2) {
            const std::string held = name + "_as_stored" + std::to_string(e / 2);
            if (e + 1 < values.size()) {
                text << "      const float2 " << held << " = " << decodeFp8Pair(encodePair(values[e], values[e + 1], dtype)) << ";\n";
                rounded.push_back(held + ".x");
                rounded.push_back(held + ".y");
            } else {
                text << "      const float " << held << " = " << decode(encode(values[e], dtype), dtype) << ";\n";
                rounded.push_back(held);
            }
        }
        return rounded;
    }
    [[nodiscard]] std::vector<std::string> valuesOf(std::ostringstream& text, const std::string& name, const KernelPort& port, const std::string& which = "") const {
        if (!hasOneValue(port)) return decoded(text, name, port.dtype, which);
        if (isNumber(port)) return std::vector<std::string>(lanes_, name + "_row" + which);
        const std::string value = decode(name + "_row" + which, port.dtype);
        if (!isFp8DType(port.dtype)) return std::vector<std::string>(lanes_, value);
        text << "      const float " << name << "_value = " << value << ";\n";
        return std::vector<std::string>(lanes_, name + "_value");
    }
    void storeSlot(std::ostringstream& text, const std::string& pointer, DataType dtype, const std::string& index, const std::vector<std::string>& values) const {
        const uint32_t per = packetElements(dtype), bytes = per * elementBytes(dtype);
        for (uint32_t first = 0; first < lanes_; first += per) {
            text << "      {\n";
            encodePacket(text, "        ", per, dtype, "stored_packet", [&](uint32_t e) { return values.at(first + e); });
            text << "        " << storeAt(at(pointer, index, first), bytes, dtype) << "stored_packet;\n";
            text << "      }\n";
        }
    }

    // The index of element `lane` of the slot at `index`. A slot is at a multiple of itself, within 16 bytes, for its packets
    // are loaded as one: of a slot of 8 each half is at a multiple of 4. Written as `half | place in it`, the compiler has one
    // index / 4 for the four (with + it had two, and computed a dropout's words twice).
    [[nodiscard]] std::string indexOf(const std::string& index, uint32_t lane) const {
        const std::string at = "static_cast<unsigned long long>(" + index + ")";
        if (lanes_ == 1) return at;
        const uint32_t whole = std::min(lanes_, 4U);
        return "(" + at + " / " + num(whole) + " * " + num(whole) + (lane >= whole ? " + " + num(lane / whole * whole) : "") + " | " + num(lane % whole) + ")";
    }

    // A joined kernel's text at element `lane` of the slot at `index`.
    [[nodiscard]] std::string filled(std::string text, size_t kernel, const std::string& index, uint32_t lane, const std::function<std::string(const KernelPort&, bool)>& value) const {
        const std::string suffix = "_" + std::to_string(lane);
        const KernelSource& source = group_[kernel];
        for (const std::vector<KernelPort>* ports : {&source.inputs, &source.outputs}) {
            for (const KernelPort& port : *ports) {
                if (port.access == PortAccess::Part) replaceAll(text, "{" + port.name + "?}", inPartName(kernel, port));
                if (text.find("{" + port.name + "}") == std::string::npos) continue;
                replaceAll(text, "{" + port.name + "}", port.access == PortAccess::Channel ? prefix(kernel) + port.name + suffix : value(port, ports == &source.outputs));
            }
        }
        replaceAll(text, "{i}", indexOf(index, lane));
        replaceAll(text, "{j}", suffix);
        return text;
    }

    void setup(std::ostringstream& text, const std::string& channel) {
        ++setups_;
        loadChannels(text, 0, group_.size(), channel);
    }

    // The values a channel that the kernels [from, to) read.
    [[nodiscard]] std::vector<std::pair<size_t, const KernelPort*>> channelPorts(size_t from, size_t to) const {
        std::vector<std::pair<size_t, const KernelPort*>> out;
        for (size_t k = from; k < to; ++k)
            for (const KernelPort& port : group_[k].inputs)
                if (port.access == PortAccess::Channel && !isOwner(k)) out.emplace_back(k, &port);
        return out;
    }
    // Those of a loaded slot, by the names a joined kernel's text has them by.
    void channelValues(std::ostringstream& text, const std::string& name, size_t kernel, const KernelPort& port, const std::string& which = "") const {
        const std::vector<std::string> values = decoded(text, name, port.dtype, which);
        for (uint32_t e = 0; e < lanes_; ++e) text << "      const float " << prefix(kernel) << port.name << "_" << e << " = " << values[e] << ";\n";
    }

    // What the kernels [from, to) read a value a channel, for the slot whose first element is of `channel`, under guard.
    void loadChannels(std::ostringstream& text, size_t from, size_t to, const std::string& channel, const std::string& guard = "") const {
        for (size_t k = from; k < to; ++k) {
            if (isOwner(k)) continue;
            for (const KernelPort& port : group_[k].inputs) {
                if (port.access != PortAccess::Channel) continue;
                // A slot's channels are a slot of [channels]: loaded as one, as Thor's expression kernels load theirs.
                const std::string name = prefix(k) + port.name + "_channels";
                loadRaw(text, name, pointer(k, port), port.dtype, guard, channel);
                const std::vector<std::string> values = decoded(text, name, port.dtype);
                for (uint32_t e = 0; e < lanes_; ++e) text << "  const float " << prefix(k) << port.name << "_" << e << " = " << values[e] << ";\n";
            }
        }
    }

    // The tensors the kernels [from, to) read an element at a time, in turn or by a map, and that are not made in the group,
    // each once.
    [[nodiscard]] std::vector<std::pair<size_t, const KernelPort*>> operands(size_t from, size_t to) const {
        std::vector<std::pair<size_t, const KernelPort*>> out;
        std::set<std::string> tensors;
        for (size_t k = from; k < to; ++k) {
            if (isOwner(k)) continue;
            for (const KernelPort& port : group_[k].inputs)
                if (isForAnElement(port) && !isInside(port.tensor) && tensors.insert(valueName(port)).second)
                    out.emplace_back(k, &port);
        }
        return out;
    }
    [[nodiscard]] static bool isForAnElement(const KernelPort& port) { return port.access == PortAccess::Elementwise || port.access == PortAccess::Mapped || port.access == PortAccess::Part; }
    [[nodiscard]] static std::string rawName(size_t kernel, const KernelPort& port, const std::string& slot) {
        return prefix(kernel) + port.name + "_slot" + slot;
    }

    void early(std::ostringstream& text, const std::string& slot, const std::string& guard, const std::string& index) {
        early_.insert(slot);
        const size_t from = out_.owner >= 0 ? static_cast<size_t>(out_.owner) + 1 : 0;
        for (const auto& [kernel, port] : operands(from, group_.size())) loadOperand(text, rawName(kernel, *port, slot), kernel, *port, guard, index);
    }

    // The kernels [from, to) at a slot, on the values already there, and their stores (stores). held: their operands are the held
    // slot's (holdOperands) at this place ("[u]").
    void run(std::ostringstream& text, size_t from, size_t to, const std::string& slot, const std::string& index, Values& values, const std::string& held = "", bool stores = true) {
        const bool before_owner = out_.owner >= 0 && to <= static_cast<size_t>(out_.owner);
        for (const auto& [kernel, port] : operands(from, to)) {
            const std::string name = rawName(kernel, *port, slot);
            if (!held.empty()) {
                values[valueName(*port)] = valuesOf(text, name, *port, held);
                continue;
            }
            // (What runs before the owner's load is that load: its operands are loaded in its place.)
            if (before_owner || !early_.contains(slot)) loadOperand(text, name, kernel, *port, "", index);
            values[valueName(*port)] = valuesOf(text, name, *port);
        }
        for (size_t k = from; k < to; ++k) {
            const KernelSource& kernel = group_[k];
            text << "      // " << kernel.label << "\n";
            for (const std::vector<KernelPort>* ports : {&kernel.inputs, &kernel.outputs})
                for (const KernelPort& port : *ports)
                    if (port.access == PortAccess::Part) text << "      const bool " << inPartName(k, port) << " = " << isInPart(k, port, index) << ";\n";
            for (const KernelPort& port : kernel.outputs) {
                if (!isForAnElement(port)) continue;
                std::vector<std::string>& made = values[valueName(port)];
                made.clear();
                for (uint32_t e = 0; e < lanes_; ++e) {
                    made.push_back(prefix(k) + port.name + "_" + std::to_string(e));
                    text << "      float " << made.back() << ";\n";
                }
            }
            for (uint32_t e = 0; e < lanes_; ++e) {
                text << "      { " << filled(kernel.value, k, index, e, [&](const KernelPort& port, bool) -> std::string {
                    const auto found = values.find(valueName(port));
                    if (port.access == PortAccess::Other || found == values.end())
                        throw std::invalid_argument("Kernel stitcher: " + kernel.label + ": " + port.name + " has no value at an element");
                    return found->second.at(e);
                }) << " }\n";
            }
            for (const KernelPort& port : kernel.outputs)
                if (port.access == PortAccess::Elementwise && isInside(port.tensor)) values[port.tensor] = asStored(text, prefix(k) + port.name, port.dtype, values[port.tensor]);
        }
        if (!stores) return;
        // After every load and value of the slot: a store keeps the compiler from moving a later load above it.
        for (size_t k = from; k < to; ++k)
            for (const KernelPort& port : group_[k].outputs)
                if (isForAnElement(port) && isStored(port.tensor)) {
                    const bool guarded = port.access == PortAccess::Part;
                    if (guarded) text << "      if (" << inPartName(k, port) << ") {\n";
                    storeSlot(text, pointer(k, port), port.dtype, placeOf(k, port, index), values.at(valueName(port)));
                    if (guarded) text << "      }\n";
                }
    }

    void load(std::ostringstream& text, const std::string& name, const std::string& slot, const std::string& index, const std::vector<std::string>& into) {
        on(Side::Before);
        const size_t owner = static_cast<size_t>(out_.owner);
        const KernelPort& port = portNamed(group_[owner].inputs, name, group_[owner].label);
        if (port.access != PortAccess::Elementwise || into.size() != lanes_) throw std::invalid_argument("Kernel stitcher: a load mark is of a slot of an elementwise input.");
        text << "      {\n";
        std::vector<std::string> from;
        if (isInside(port.tensor)) {
            Values values;
            run(text, 0, owner, slot, index, values);
            from = values.at(port.tensor);
        } else {
            loadRaw(text, "loaded_" + name, name, port.dtype, "", index);
            from = decoded(text, "loaded_" + name, port.dtype);
        }
        for (uint32_t e = 0; e < lanes_; ++e) text << "      " << into[e] << " = " << from[e] << ";\n";
        text << "      }\n";
    }

    void store(std::ostringstream& text, const std::string& name, const std::string& slot, const std::string& index, const std::vector<std::string>& from) {
        on(Side::After);
        const size_t owner = static_cast<size_t>(out_.owner);
        const KernelPort& port = portNamed(group_[owner].outputs, name, group_[owner].label);
        if (port.access != PortAccess::Elementwise || from.size() != lanes_) throw std::invalid_argument("Kernel stitcher: a store mark is of a slot of an elementwise output.");
        text << "      {\n";
        if (owner + 1 < group_.size()) {
            Values values;
            values[port.tensor] = asStored(text, name, port.dtype, from);
            run(text, owner + 1, group_.size(), slot, index, values);
        }
        if (isStored(port.tensor)) storeSlot(text, name, port.dtype, index, from);
        text << "      }\n";
    }

    // An annotation of the owner's text (KernelStitcher.h, "Annotations"), and the lines up to its end where it has them.
    void annotation(std::ostringstream& text, std::istringstream& lines, const std::string& written) {
        const size_t owner = static_cast<size_t>(out_.owner);
        const std::vector<std::string> fields = split(written, kSeparator);
        const auto refuse = [&](const std::string& why) { throw std::invalid_argument("Kernel stitcher: " + group_[owner].label + ": " + why + ": " + written); };
        // Between its braces a slot's names are its own: one name for every slot will do.
        const std::string slot = "0";
        if (fields[0] == "early" && (fields.size() == 3 || fields.size() == 4)) {
            on(Side::After);
            const std::string guard = fields.size() == 4 ? fields[3] : "";
            const std::string channel = fields[2] == "*" ? "(" + fields[1] + ") % " + num(std::max<uint64_t>(channels_.after, 1)) : fields[2];
            loadChannels(text, owner + 1, group_.size(), channel, guard);
            early(text, slot, guard, fields[1]);
            return;
        }
        const bool holds = (fields[0] == "hold" && fields.size() == 3) || ((fields[0] == "fetch" || fields[0] == "use") && fields.size() == 5);
        const bool peeks = fields[0] == "peek" && fields.size() == 4;
        const bool loads = holds || peeks || (fields[0] == "load" && fields.size() == 5);
        if (!loads && !(fields[0] == "store" && fields.size() == 4)) refuse("not an annotation");
        on(loads ? Side::Before : Side::After);
        std::string as_written, line;
        bool ended = false;
        while (!ended && std::getline(lines, line)) {
            const size_t at = line.find_first_not_of(' ');
            ended = at != std::string::npos && line.substr(at) == kAnnotationText + " end";
            if (!ended && line.find(kAnnotationText) != std::string::npos) refuse("an annotation inside another");
            if (!ended) as_written += line + "\n";
        }
        if (!ended) refuse("an annotation without its end");
        const KernelPort& port = portNamed(loads ? group_[owner].inputs : group_[owner].outputs, fields[1], group_[owner].label);
        // (An input this form of the kernel reads several times is Other, and so never made in the group.)
        if (!loads && port.access != PortAccess::Elementwise) refuse("it is of a slot of an elementwise tensor");
        if (loads) {
            if (!isInside(port.tensor)) {
                text << as_written;
                return;
            }
            if (holds) {
                held(text, port, slot, fields);
                return;
            }
            if (peeks) {
                text << "      {\n";
                loadChannels(text, 0, owner, "(" + fields[2] + ") % " + num(channels_.before));
                Values values;
                run(text, 0, owner, slot, fields[2], values, "", /*stores=*/false);
                give(text, values.at(port.tensor), fields[3]);
                text << "      }\n";
                return;
            }
            text << "      {\n";
            loadChannels(text, 0, owner, fields[3]);
            Values values;
            run(text, 0, owner, slot, fields[2], values);
            const uint32_t bytes = lanes_ * elementBytes(port.dtype);
            if (bytes > 16) refuse("a slot of it is more than a packet");
            const std::vector<std::string>& made = values.at(port.tensor);
            encodePacket(text, "      ", lanes_, port.dtype, "made_packet", [&](uint32_t e) { return made.at(e); });
            text << "      setPacket(" << fields[4] << ", made_packet);\n";
            sets_packets_ = true;
            text << "      }\n";
            return;
        }
        if (owner + 1 < group_.size()) {
            if (!early_.contains(slot)) refuse("a store with no early annotation before it");
            const std::string every = "[*]";
            const std::string& name = fields[3];
            const bool array = name.size() > every.size() && name.compare(name.size() - every.size(), every.size(), every) == 0;
            if (!array && lanes_ != 1) refuse("a slot has several values");
            Values values;
            for (uint32_t e = 0; e < lanes_; ++e) values[port.tensor].push_back(array ? name.substr(0, name.size() - every.size()) + "[" + std::to_string(e) + "]" : name);
            text << "      {\n";
            values[port.tensor] = asStored(text, "stored_" + port.name, port.dtype, values[port.tensor]);
            run(text, owner + 1, group_.size(), slot, fields[2], values);
            text << "      }\n";
        }
        if (isStored(port.tensor)) text << as_written;
    }

    // hold, fetch and use where the kernels before the owner make the input: their operands in place of it.
    void held(std::ostringstream& text, const KernelPort& made, const std::string& slot, const std::vector<std::string>& fields) {
        const size_t owner = static_cast<size_t>(out_.owner);
        // A value a channel is an operand of the slot too: the channels change from step to step.
        std::vector<std::pair<size_t, const KernelPort*>> all = operands(0, owner);
        const std::vector<std::pair<size_t, const KernelPort*>> channels = channelPorts(0, owner);
        all.insert(all.end(), channels.begin(), channels.end());
        const auto packets = [&](const KernelPort& port, const auto& each) {  // of a slot: type, name, what it is loaded from
            const uint32_t per = packetElements(port.dtype);
            if (hasOneValue(port)) return each(storageType(port.dtype), "_row", 0U);
            for (uint32_t first = 0; first < lanes_; first += per) each(packetType(per * elementBytes(port.dtype), port.dtype), "_raw" + std::to_string(first), first);
        };
        if (fields[0] == "hold") {
            for (const auto& [kernel, port] : all)
                packets(*port, [&](const std::string& type, const std::string& part, uint32_t) { text << "      " << type << " " << rawName(kernel, *port, slot) << part << "[" << fields[2] << "];\n"; });
            return;
        }
        const std::string which = "[" + fields[2] + "]";
        if (fields[0] == "fetch") {
            const std::string& index = fields[4];
            text << "      if (" << fields[3] << ") {\n";
            for (const auto& [kernel, port] : all) {
                const std::string first_element = port->access == PortAccess::Channel ? "(" + index + ") % " + num(channels_.before) : placeOf(kernel, *port, index);
                const std::string in_part = port->access == PortAccess::Part ? "if (" + isInPart(kernel, *port, index) + ") " : "";
                packets(*port, [&](const std::string& type, const std::string& part, uint32_t first) {
                    text << "        " << in_part << rawName(kernel, *port, slot) << part << which << " = ";
                    if (hasOneValue(*port))
                        text << pointer(kernel, *port) << "[" << first_element << "];\n";
                    else
                        text << "*reinterpret_cast<const " << type << "*>(" << at(pointer(kernel, *port), first_element, first) << ");\n";
                });
            }
            text << "      }\n";
            return;
        }
        text << "      {\n";
        for (const auto& [kernel, port] : channels) channelValues(text, rawName(kernel, *port, slot), kernel, *port, which);
        Values values;
        run(text, 0, owner, slot, fields[3], values, which);
        give(text, values.at(made.tensor), fields[4]);
        text << "      }\n";
    }
    // A slot's values to the owner's: one variable, or an expression with * for the element of the slot.
    void give(std::ostringstream& text, const std::vector<std::string>& values, const std::string& into) const {
        const size_t star = into.find('*');
        if (star == std::string::npos && lanes_ != 1) throw std::invalid_argument("Kernel stitcher: " + group_[static_cast<size_t>(out_.owner)].label + ": a slot has several values: " + into);
        for (uint32_t e = 0; e < lanes_; ++e)
            text << "      " << (star == std::string::npos ? into : into.substr(0, star) + std::to_string(e) + into.substr(star + 1)) << " = " << values.at(e) << ";\n";
    }

    const std::vector<KernelSource>& group_;
    const std::set<std::string>& stored_;
    StitchedKernel out_;
    GroupElements sizes_, channels_;
    std::string body_;
    std::vector<KernelScalar> scalars_;
    std::map<std::string, size_t> maker_;
    std::set<std::string> inside_;  // tensors made and read in the group
    std::set<std::string> early_;   // slots with an early mark
    uint32_t slot_before_ = 1, slot_after_ = 1;  // elements, of each side of the loop
    uint32_t lanes_ = 1;                         // the side's being written (on)
    int setups_ = 0;
    bool sets_packets_ = false;  // the text calls kSetPacket
};

}  // namespace

namespace {
thread_local bool fp8_rounded_between_kernels = false;
}  // namespace

ScopedFp8RoundedBetweenKernels::ScopedFp8RoundedBetweenKernels(bool rounded) : previous_(fp8_rounded_between_kernels) { fp8_rounded_between_kernels = rounded; }
ScopedFp8RoundedBetweenKernels::~ScopedFp8RoundedBetweenKernels() { fp8_rounded_between_kernels = previous_; }
bool ScopedFp8RoundedBetweenKernels::active() { return fp8_rounded_between_kernels; }

StitchedKernel stitch(const std::vector<KernelSource>& group, const std::set<std::string>& stored) { return Writer(group, stored).write(); }

}  // namespace ThorImplementation::KernelStitcher
