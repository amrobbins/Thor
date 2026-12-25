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

// The one size and channel count of a group's elementwise tensors, or why there is none. A loop owner's inputs and
// outputs may differ in size: `elements` is then its output's side's, checked tensor by tensor by the edges.
std::string groupShape(const std::vector<const KernelSource*>& kernels, uint64_t& elements, uint64_t& channels) {
    elements = 0;
    channels = 0;
    for (const KernelSource* kernel : kernels) {
        if (kernel->channels != 0) {
            if (channels != 0 && channels != kernel->channels) return "their channels differ";
            channels = kernel->channels;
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
    uint64_t elements = 0, channels = 0;
    if (const std::string why = groupShape(kernels, elements, channels); !why.empty()) return why;
    if (owner.has_value()) {
        const uint32_t slot = kernels[*owner]->elements_per_slot;
        for (const KernelSource* kernel : kernels)
            for (const KernelPort& input : kernel->inputs)
                if (input.access == PortAccess::Row && elements / input.elements % slot != 0) return "a slot of " + kernels[*owner]->label + " crosses rows of " + input.tensor;
    }
    return {};
}

std::vector<const KernelSource*> pointers(const std::vector<KernelSource>& kernels) {
    std::vector<const KernelSource*> out;
    for (const KernelSource& kernel : kernels) out.push_back(&kernel);
    return out;
}

// Whether a slot's elements are of one row, of every tensor that is read a value a row.
bool withinRows(const std::vector<const KernelSource*>& kernels, uint64_t elements, uint32_t slot) {
    return std::all_of(kernels.begin(), kernels.end(), [&](const KernelSource* kernel) {
        return std::all_of(kernel->inputs.begin(), kernel->inputs.end(),
                           [&](const KernelPort& port) { return port.access != PortAccess::Row || elements / port.elements % slot == 0; });
    });
}

// Slots of the standard loop: 16 bytes of the narrowest elementwise tensor, or fewer elements where the tensors (or the
// channels) are not a multiple of that.
uint32_t standardSlot(const std::vector<const KernelSource*>& kernels, uint64_t elements, uint64_t channels) {
    uint32_t narrowest = 4;
    bool by_channel = false;
    for (const KernelSource* kernel : kernels) {
        for (const std::vector<KernelPort>* ports : {&kernel->inputs, &kernel->outputs}) {
            for (const KernelPort& port : *ports) {
                if (port.access == PortAccess::Elementwise) narrowest = std::min(narrowest, elementBytes(port.dtype));
                by_channel = by_channel || port.access == PortAccess::Channel;
            }
        }
    }
    for (uint32_t slot = 16 / narrowest; slot > 1; slot /= 2)
        if (elements % slot == 0 && (!by_channel || channels % slot == 0) && withinRows(kernels, elements, slot)) return slot;
    return 1;
}

// The parameter of the name, among those the kernel's author wrote or in a struct of them; null where there is none.
const KernelParameter* parameterNamed(const std::vector<KernelParameter>& parameters, const std::string& name) {
    for (const KernelParameter& parameter : parameters) {
        if (parameter.members.empty() && parameter.name == name) return &parameter;
        if (const KernelParameter* const member = parameterNamed(parameter.members, name); member != nullptr) return member;
    }
    return nullptr;
}

std::string num(uint64_t value) { return std::to_string(value) + "ull"; }

std::string standardLoopBody(uint64_t channels, uint32_t slot) {
    const std::string at = "at";
    std::string text;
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
            if (!is_slot(slot) || (kernel.widest_slot != 0 && !is_slot(kernel.widest_slot))) refuse("a slot is 1, 2, 4 or 8 elements");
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
                if (!isValueDType(port.dtype)) refuse("port " + port.name + " is not FP32, FP16 or BF16");
                if (outputs && port.access == PortAccess::Channel) refuse("port " + port.name + ": an output is Elementwise or Other");
                if (port.access == PortAccess::Channel && port.elements != kernel.channels) refuse("port " + port.name + " is one value a channel");
                if (port.access == PortAccess::Row) {
                    if (outputs || kernel.ownsLoop()) refuse("port " + port.name + ": a value a row is an input of a kernel in any loop");
                    if (elements % port.elements != 0) refuse("port " + port.name + " is one value a row");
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
        (void)groupShape(kernels, out_.elements, out_.channels);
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
            out_.elements_per_slot = standardSlot(kernels, out_.elements, out_.channels);
            out_.block_threads = kStandardLoopThreads;
            body_ = standardLoopBody(out_.channels, out_.elements_per_slot);
            scalars_ = {{"unsigned long long", "packets"}};
        }
        lanes_ = out_.elements_per_slot;
        if (out_.channels != 0 && out_.channels % lanes_ != 0) throw std::invalid_argument("Kernel stitcher: a loop's slot crosses rows of the channels.");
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
            argument.alignment_bytes = std::max(port.alignment_bytes, elementBytes(port.dtype) * (port.access == PortAccess::Elementwise ? packetElements(port.dtype) : 1));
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
        const bool states_slot = owner != nullptr && owner->widest_slot > owner->elements_per_slot;
        out_.source = formatIncludes(dtypes) + "\n" + (states_slot ? "#define THOR_STITCH_SLOT " + std::to_string(lanes_) + "\n" : "") + (sets_packets_ ? kSetPacket : "") + (as_written ? owner->prelude : "") + "extern \"C\" __global__\nvoid " +
                      (as_written && !owner->attributes.empty() ? owner->attributes + " " : "") + out_.name + "(" + parameters + ") {\n" + absent + text.str() + "}\n";
        return std::move(out_);
    }

   private:
    // A tensor's FP32 values in a slot, by the element of the slot; by valueName.
    using Values = std::map<std::string, std::vector<std::string>>;
    [[nodiscard]] static std::string valueName(const KernelPort& port) { return port.access == PortAccess::Row ? port.tensor + " a row" : port.tensor; }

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
                if (port.access == PortAccess::Elementwise && !isInside(port.tensor)) narrowest = std::min(narrowest, elementBytes(port.dtype));
            for (const KernelPort& port : group_[k].outputs)
                if (port.access == PortAccess::Elementwise && isStored(port.tensor)) narrowest = std::min(narrowest, elementBytes(port.dtype));
        }
        const uint32_t least = group_[owner].elements_per_slot;
        uint32_t slot = std::max(least, std::min(group_[owner].widest_slot, 4 / narrowest));
        while (slot > least && ((out_.channels != 0 && out_.channels % slot != 0) || !withinRows(kernels, out_.elements, slot))) slot /= 2;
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
    // `which`: after each packet's name, where it is one of an array ("[u]").
    [[nodiscard]] std::vector<std::string> decoded(const std::string& name, DataType dtype, const std::string& which = "") const {
        const uint32_t per = packetElements(dtype), bytes = per * elementBytes(dtype);
        std::vector<std::string> values;
        for (uint32_t e = 0; e < lanes_; ++e)
            values.push_back(decode(packetLane(name + "_raw" + std::to_string(e / per * per) + which, bytes, dtype, e % per, /*for_write=*/false), dtype));
        return values;
    }
    // The row of the element at `index`, of a tensor of one value a row. (A division by a constant: a multiplication, of 32
    // bits where the elements are few enough.)
    [[nodiscard]] std::string rowOf(const KernelPort& port, const std::string& index) const {
        const uint64_t of_a_row = out_.elements / port.elements;
        if (out_.elements <= uint64_t{1} << 32) return "static_cast<unsigned int>(" + index + ") / " + std::to_string(of_a_row) + "u";
        return "(" + index + ") / " + num(of_a_row);
    }
    // An operand of a joined kernel, for the slot at `index`: its elements, or its row's one value.
    void loadOperand(std::ostringstream& text, const std::string& name, size_t kernel, const KernelPort& port, const std::string& guard, const std::string& index) const {
        if (port.access != PortAccess::Row) {
            loadRaw(text, name, pointer(kernel, port), port.dtype, guard, index);
            return;
        }
        text << "      " << storageType(port.dtype) << " " << name << "_row" << (guard.empty() ? "" : "{}") << ";\n";
        text << "      " << (guard.empty() ? "" : "if (" + guard + ") ") << name << "_row = " << pointer(kernel, port) << "[" << rowOf(port, index) << "];\n";
    }
    [[nodiscard]] std::vector<std::string> valuesOf(const std::string& name, const KernelPort& port, const std::string& which = "") const {
        if (port.access != PortAccess::Row) return decoded(name, port.dtype, which);
        return std::vector<std::string>(lanes_, decode(name + "_row" + which, port.dtype));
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

    // A joined kernel's text at element `lane` of a slot.
    [[nodiscard]] std::string filled(std::string text, size_t kernel, uint32_t lane, const std::function<std::string(const KernelPort&, bool)>& value) const {
        const std::string suffix = "_" + std::to_string(lane);
        const KernelSource& source = group_[kernel];
        for (const std::vector<KernelPort>* ports : {&source.inputs, &source.outputs}) {
            for (const KernelPort& port : *ports) {
                if (text.find("{" + port.name + "}") == std::string::npos) continue;
                replaceAll(text, "{" + port.name + "}", port.access == PortAccess::Channel ? prefix(kernel) + port.name + suffix : value(port, ports == &source.outputs));
            }
        }
        replaceAll(text, "{j}", suffix);
        return text;
    }

    void setup(std::ostringstream& text, const std::string& channel) {
        ++setups_;
        loadChannels(text, 0, group_.size(), channel);
    }

    // What the kernels [from, to) read a value a channel, for the slot whose first element is of `channel`.
    void loadChannels(std::ostringstream& text, size_t from, size_t to, const std::string& channel) const {
        for (size_t k = from; k < to; ++k) {
            if (isOwner(k)) continue;
            for (const KernelPort& port : group_[k].inputs) {
                if (port.access != PortAccess::Channel) continue;
                // A slot's channels are a slot of [channels]: loaded as one, as Thor's expression kernels load theirs.
                const std::string name = prefix(k) + port.name + "_channels";
                loadRaw(text, name, pointer(k, port), port.dtype, "", channel);
                const std::vector<std::string> values = decoded(name, port.dtype);
                for (uint32_t e = 0; e < lanes_; ++e) text << "  const float " << prefix(k) << port.name << "_" << e << " = " << values[e] << ";\n";
            }
        }
    }

    // The tensors the kernels [from, to) read an element, or a value a row, at a time and that are not made in the group,
    // each once.
    [[nodiscard]] std::vector<std::pair<size_t, const KernelPort*>> operands(size_t from, size_t to) const {
        std::vector<std::pair<size_t, const KernelPort*>> out;
        std::set<std::string> tensors;
        for (size_t k = from; k < to; ++k) {
            if (isOwner(k)) continue;
            for (const KernelPort& port : group_[k].inputs)
                if ((port.access == PortAccess::Elementwise || port.access == PortAccess::Row) && !isInside(port.tensor) && tensors.insert(valueName(port)).second)
                    out.emplace_back(k, &port);
        }
        return out;
    }
    [[nodiscard]] static std::string rawName(size_t kernel, const KernelPort& port, const std::string& slot) {
        return prefix(kernel) + port.name + "_slot" + slot;
    }

    void early(std::ostringstream& text, const std::string& slot, const std::string& guard, const std::string& index) {
        early_.insert(slot);
        const size_t from = out_.owner >= 0 ? static_cast<size_t>(out_.owner) + 1 : 0;
        for (const auto& [kernel, port] : operands(from, group_.size())) loadOperand(text, rawName(kernel, *port, slot), kernel, *port, guard, index);
    }

    // The kernels [from, to) at a slot, on the values already there, and their stores. held: their operands are the held
    // slot's (holdOperands) at this place ("[u]").
    void run(std::ostringstream& text, size_t from, size_t to, const std::string& slot, const std::string& index, Values& values, const std::string& held = "") {
        const bool before_owner = out_.owner >= 0 && to <= static_cast<size_t>(out_.owner);
        for (const auto& [kernel, port] : operands(from, to)) {
            const std::string name = rawName(kernel, *port, slot);
            if (!held.empty()) {
                values[valueName(*port)] = valuesOf(name, *port, held);
                continue;
            }
            // (What runs before the owner's load is that load: its operands are loaded in its place.)
            if (before_owner || !early_.contains(slot)) loadOperand(text, name, kernel, *port, "", index);
            values[valueName(*port)] = valuesOf(name, *port);
        }
        for (size_t k = from; k < to; ++k) {
            const KernelSource& kernel = group_[k];
            text << "      // " << kernel.label << "\n";
            for (const KernelPort& port : kernel.outputs) {
                if (port.access != PortAccess::Elementwise) continue;
                std::vector<std::string>& made = values[port.tensor];
                made.clear();
                for (uint32_t e = 0; e < lanes_; ++e) {
                    made.push_back(prefix(k) + port.name + "_" + std::to_string(e));
                    text << "      float " << made.back() << ";\n";
                }
            }
            for (uint32_t e = 0; e < lanes_; ++e) {
                text << "      { " << filled(kernel.value, k, e, [&](const KernelPort& port, bool) -> std::string {
                    const auto found = values.find(valueName(port));
                    if (port.access == PortAccess::Other || found == values.end())
                        throw std::invalid_argument("Kernel stitcher: " + kernel.label + ": " + port.name + " has no value at an element");
                    return found->second.at(e);
                }) << " }\n";
            }
        }
        // After every load and value of the slot: a store keeps the compiler from moving a later load above it.
        for (size_t k = from; k < to; ++k)
            for (const KernelPort& port : group_[k].outputs)
                if (port.access == PortAccess::Elementwise && isStored(port.tensor)) storeSlot(text, pointer(k, port), port.dtype, index, values.at(port.tensor));
    }

    void load(std::ostringstream& text, const std::string& name, const std::string& slot, const std::string& index, const std::vector<std::string>& into) {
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
            from = decoded("loaded_" + name, port.dtype);
        }
        for (uint32_t e = 0; e < lanes_; ++e) text << "      " << into[e] << " = " << from[e] << ";\n";
        text << "      }\n";
    }

    void store(std::ostringstream& text, const std::string& name, const std::string& slot, const std::string& index, const std::vector<std::string>& from) {
        const size_t owner = static_cast<size_t>(out_.owner);
        const KernelPort& port = portNamed(group_[owner].outputs, name, group_[owner].label);
        if (port.access != PortAccess::Elementwise || from.size() != lanes_) throw std::invalid_argument("Kernel stitcher: a store mark is of a slot of an elementwise output.");
        text << "      {\n";
        if (owner + 1 < group_.size()) {
            Values values;
            values[port.tensor] = from;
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
        if (fields[0] == "early" && fields.size() == 3) {
            loadChannels(text, owner + 1, group_.size(), fields[2]);
            early(text, slot, "", fields[1]);
            return;
        }
        const bool holds = (fields[0] == "hold" && fields.size() == 3) || ((fields[0] == "fetch" || fields[0] == "use") && fields.size() == 5);
        const bool loads = holds || (fields[0] == "load" && fields.size() == 5);
        if (!loads && !(fields[0] == "store" && fields.size() == 4)) refuse("not an annotation");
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
        for (size_t k = 0; k < owner; ++k)
            for (const KernelPort& port : group_[k].inputs)
                if (port.access == PortAccess::Channel) all.emplace_back(k, &port);
        const auto packets = [&](const KernelPort& port, const auto& each) {  // of a slot: type, name, what it is loaded from
            const uint32_t per = packetElements(port.dtype);
            if (port.access == PortAccess::Row) return each(storageType(port.dtype), "_row", 0U);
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
                const std::string first_element = port->access == PortAccess::Channel ? "(" + index + ") % " + num(out_.channels) : index;
                packets(*port, [&](const std::string& type, const std::string& part, uint32_t first) {
                    text << "        " << rawName(kernel, *port, slot) << part << which << " = ";
                    if (port->access == PortAccess::Row)
                        text << pointer(kernel, *port) << "[" << rowOf(*port, index) << "];\n";
                    else
                        text << "*reinterpret_cast<const " << type << "*>(" << at(pointer(kernel, *port), first_element, first) << ");\n";
                });
            }
            text << "      }\n";
            return;
        }
        text << "      {\n";
        for (const auto& [kernel, port] : all) {
            if (port->access != PortAccess::Channel) continue;
            const std::vector<std::string> values = decoded(rawName(kernel, *port, slot), port->dtype, which);
            for (uint32_t e = 0; e < lanes_; ++e) text << "      const float " << prefix(kernel) << port->name << "_" << e << " = " << values[e] << ";\n";
        }
        Values values;
        run(text, 0, owner, slot, fields[3], values, which);
        const std::string& into = fields[4];
        const size_t star = into.find('*');
        if (star == std::string::npos && lanes_ != 1) throw std::invalid_argument("Kernel stitcher: " + group_[owner].label + ": a slot has several values: " + into);
        for (uint32_t e = 0; e < lanes_; ++e)
            text << "      " << (star == std::string::npos ? into : into.substr(0, star) + std::to_string(e) + into.substr(star + 1)) << " = " << values.at(made.tensor).at(e) << ";\n";
        text << "      }\n";
    }

    const std::vector<KernelSource>& group_;
    const std::set<std::string>& stored_;
    StitchedKernel out_;
    std::string body_;
    std::vector<KernelScalar> scalars_;
    std::map<std::string, size_t> maker_;
    std::set<std::string> inside_;  // tensors made and read in the group
    std::set<std::string> early_;   // slots with an early mark
    uint32_t lanes_ = 1;
    int setups_ = 0;
    bool sets_packets_ = false;  // the text calls kSetPacket
};

}  // namespace

StitchedKernel stitch(const std::vector<KernelSource>& group, const std::set<std::string>& stored) { return Writer(group, stored).write(); }

}  // namespace ThorImplementation::KernelStitcher
