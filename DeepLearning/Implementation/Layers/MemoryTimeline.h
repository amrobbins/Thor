#pragma once

// Which memory a pass's kernels use, launch after launch, and so how far back in the GPU's cache a tensor is when a kernel
// reads it: what a contest needs to time the kernel as the network runs it (NetworkKernelFusion, StitchedKernels).

#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace ThorImplementation {

class MemoryTimeline {
   public:
    struct Use {
        uintptr_t address = 0;
        uint64_t bytes = 0;
    };

    // loads: the launch puts a batch in the network's inputs.
    void add(std::vector<Use> launch, bool loads = false) {
        launches_.push_back(std::move(launch));
        loads_.push_back(loads);
    }
    [[nodiscard]] size_t size() const { return launches_.size(); }

    // How much other memory the launches before launch `place` have used since the last of them that used the tensor.
    // Memory used twice counts once. That last launch goes through its tensors together, and so does the one that reads
    // the tensor next: on the average half of what else it used comes after an element of the tensor. Nothing where no
    // launch used the tensor, or where it is more than `most`.
    [[nodiscard]] std::optional<uint64_t> bytesSince(const Use& tensor, size_t place, uint64_t most) const {
        std::map<uintptr_t, uint64_t> since;
        uint64_t bytes = 0;
        for (size_t launch = place; launch-- > 0;) {
            bool uses_it = false;
            uint64_t others = 0;
            for (const Use& use : launches_.at(launch)) {
                if (overlap(use, tensor)) {
                    uses_it = true;
                } else {
                    uint64_t& counted = since[use.address];
                    if (use.bytes > counted) others += use.bytes - std::exchange(counted, use.bytes);
                }
            }
            bytes += uses_it ? others / 2 : others;
            if (bytes > most) return std::nullopt;
            if (uses_it) return bytes;
        }
        return std::nullopt;
    }

    // Whether the last launch before `place` that used the tensor was one that loads.
    [[nodiscard]] bool justLoaded(const Use& tensor, size_t place) const {
        for (size_t launch = place; launch-- > 0;)
            for (const Use& use : launches_.at(launch))
                if (overlap(use, tensor)) return loads_[launch];
        return false;
    }

   private:
    static bool overlap(const Use& a, const Use& b) { return a.address < b.address + b.bytes && b.address < a.address + a.bytes; }

    std::vector<std::vector<Use>> launches_;
    std::vector<bool> loads_;
};

}  // namespace ThorImplementation
