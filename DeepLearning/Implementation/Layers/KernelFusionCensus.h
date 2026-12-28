#pragma once

// What fusing a network's kernels (NetworkKernelFusion) has saved and has left: every tensor that one launch of a pass
// writes and a later one reads, its bytes, and why the two are not one kernel. For reports (thor_fusion_census), which rank
// by it what to make fusable next. Works on addresses alone; the network's pass says what stands between two launches.

#include "DeepLearning/Implementation/Layers/MemoryTimeline.h"
#include "DeepLearning/Implementation/Layers/OwnKernels.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ThorImplementation {

// While one is alive, networks placed in the process keep a census (NetworkKernelFusion::census). Asking every stage for its
// kernel's text takes time, so a placement does it only then.
class ScopedKernelFusionCensus final {
   public:
    ScopedKernelFusionCensus();
    ~ScopedKernelFusionCensus();
    ScopedKernelFusionCensus(const ScopedKernelFusionCensus&) = delete;
    ScopedKernelFusionCensus& operator=(const ScopedKernelFusionCensus&) = delete;

    [[nodiscard]] static bool active();
};

class KernelFusionCensus {
   public:
    // How far two launches are from being one kernel, the nearest first.
    enum class Reach {
        Fused,
        SeveralReaders,  // both are on offer and would fuse, but the tensor has other readers in the pass
        Refused,         // both are on offer, and the pass, the stitcher or the contest keeps them apart
        NotOffered,      // Thor's own kernels, of which one offers nothing, or a layer the pass does not see
        OutOfReach,      // one is cuBLASLt's or cuDNN's, or the reader reads each element several times (a window's)
    };
    struct Verdict {
        Reach reach = Reach::OutOfReach;
        std::string why;  // empty where fused
    };
    struct Launch {
        std::string name;
        std::vector<MemoryTimeline::Use> reads, writes;
    };
    struct Passage {
        // read_by: the reader that could join the writer. In a forward the first to run, before which the writer must have; in a
        // backward, whose kernels are launched with the writer, of all the one nearest to being fused with it.
        std::string written_by, read_by;
        uint64_t bytes = 0;
        size_t readers = 0;      // in the pass
        bool read_once = false;  // no element by two of them: one reader, or each its part
        bool kept = false;   // the backward reads what a training forward wrote: it is stored whatever is fused
        uint64_t since = 0;  // other memory that the launches between the two use (MemoryTimeline::bytesSince)
        Verdict verdict;

        // The traffic that one kernel in place of the two saves (or has saved): a read, and the write where nothing else reads
        // it. Bytes moved, whatever moves them.
        [[nodiscard]] uint64_t saves() const { return (savesWrite() ? bytes : 0) + bytes; }
        // What of that is the memory's, with a cache of so many bytes. What is written goes there in the end. What is read comes
        // from there where the tensor and what is used in between do not fit the cache; from the cache it costs little: sums that
        // saved only such reads were no faster in one kernel (NetworkKernelFusion.cpp, whyNotSummed).
        [[nodiscard]] uint64_t savesOfMemory(uint64_t cache) const { return (savesWrite() ? bytes : 0) + (bytes + since > cache ? bytes : 0); }

       private:
        [[nodiscard]] bool savesWrite() const { return read_once && !kept; }
    };
    struct Pass {
        LayerPass pass = LayerPass::Evaluation;
        size_t launches = 0;        // before fusing
        uint64_t bytes = 0;         // that these read and write
        std::vector<Passage> passages;

        // What the pass moves as it is.
        [[nodiscard]] uint64_t moves() const;
    };

    // A pass's launches, in the order they run. between(writer, reader, readers) is asked for each reader of each tensor,
    // by their places in `launches`. A backward goes on from the training forward added before it.
    void add(LayerPass pass, const std::vector<Launch>& launches, const std::function<Verdict(size_t writer, size_t reader, size_t readers)>& between);

    [[nodiscard]] const std::vector<Pass>& passes() const { return passes_; }

   private:
    // A tensor in memory, until another is written there.
    struct Written {
        uintptr_t address = 0;
        uint64_t bytes = 0;
        size_t pass = 0, launch = 0;
        std::vector<size_t> readers;  // launches of the pass
        uint64_t read = 0;            // bytes, by all of them
        bool kept = false;
    };
    using Memory = std::map<uintptr_t, size_t>;  // by first byte, into written_

    std::vector<Pass> passes_;
    std::vector<Written> written_;
    Memory memory_;
    // The passage each of written_ became, by pass and place: a later pass may say that it is kept.
    std::map<size_t, std::pair<size_t, size_t>> passage_of_;
};

}  // namespace ThorImplementation
