#include "DeepLearning/Implementation/Layers/KernelFusionCensus.h"

#include <algorithm>
#include <atomic>
#include <iterator>
#include <limits>
#include <utility>

namespace ThorImplementation {
namespace {

std::atomic<int> scopes{0};

}  // namespace

ScopedKernelFusionCensus::ScopedKernelFusionCensus() { ++scopes; }
ScopedKernelFusionCensus::~ScopedKernelFusionCensus() { --scopes; }
bool ScopedKernelFusionCensus::active() { return scopes > 0; }

uint64_t KernelFusionCensus::Pass::moves() const {
    uint64_t saved = 0;
    for (const Passage& passage : passages)
        if (passage.verdict.reach == Reach::Fused) saved += passage.saves();
    return bytes - std::min(bytes, saved);
}

void KernelFusionCensus::add(LayerPass pass, const std::vector<Launch>& launches, const std::function<Verdict(size_t, size_t, size_t)>& between) {
    if (pass != LayerPass::Backward) {
        written_.clear();
        memory_.clear();
        passage_of_.clear();
    }
    const size_t in_pass = passes_.size(), first = written_.size();
    Pass& now = passes_.emplace_back();
    now.pass = pass;
    now.launches = launches.size();
    MemoryTimeline timeline;
    for (const Launch& launch : launches) {
        std::vector<MemoryTimeline::Use> uses = launch.reads;
        uses.insert(uses.end(), launch.writes.begin(), launch.writes.end());
        timeline.add(std::move(uses));
    }

    // The tensors the use has memory of, each with how much: one, or the parts that several launches wrote of one.
    const auto held = [&](const MemoryTimeline::Use& use) {
        std::vector<std::pair<size_t, uint64_t>> tensors;
        auto at = memory_.upper_bound(use.address);
        if (at != memory_.begin()) --at;
        for (; at != memory_.end() && at->first < use.address + use.bytes; ++at) {
            const uintptr_t first = std::max(at->first, use.address), end = std::min(at->first + written_[at->second].bytes, use.address + use.bytes);
            if (first < end) tensors.emplace_back(at->second, end - first);
        }
        return tensors;
    };
    for (size_t launch = 0; launch < launches.size(); ++launch) {
        for (const MemoryTimeline::Use& read : launches[launch].reads) {
            now.bytes += read.bytes;
            for (const auto& [tensor, bytes] : held(read)) {
                Written& written = written_[tensor];
                if (written.pass != in_pass) {
                    written.kept = true;
                } else if (std::find(written.readers.begin(), written.readers.end(), launch) == written.readers.end()) {
                    written.readers.push_back(launch);
                    written.read += bytes;
                }
            }
        }
        for (const MemoryTimeline::Use& write : launches[launch].writes) {
            now.bytes += write.bytes;
            // What was there is gone.
            auto begin = memory_.lower_bound(write.address), end = memory_.lower_bound(write.address + std::max<uint64_t>(write.bytes, 1));
            if (begin != memory_.begin() && std::prev(begin)->first + written_[std::prev(begin)->second].bytes > write.address) --begin;
            memory_.erase(begin, end);
            memory_[write.address] = written_.size();
            written_.push_back({.address = write.address, .bytes = write.bytes, .pass = in_pass, .launch = launch});
        }
    }

    for (size_t w = 0; w < written_.size(); ++w) {
        const Written& written = written_[w];
        if (w < first) {
            const auto became = passage_of_.find(w);
            if (written.kept && became != passage_of_.end()) passes_[became->second.first].passages[became->second.second].kept = true;
            continue;
        }
        if (written.readers.empty()) continue;
        Passage passage;
        size_t read_at = written.readers.front();
        passage.written_by = launches[written.launch].name;
        passage.bytes = written.bytes;
        passage.readers = written.readers.size();
        passage.read_once = written.read <= written.bytes;
        bool any = false;
        for (const size_t reader : written.readers) {
            Verdict verdict = between(written.launch, reader, written.readers.size());
            if (any && verdict.reach >= passage.verdict.reach) continue;
            passage.verdict = std::move(verdict);
            passage.read_by = launches[reader].name;
            read_at = reader;
            any = true;
            if (pass != LayerPass::Backward) break;
        }
        passage.since = timeline.bytesSince({written.address, written.bytes}, read_at, std::numeric_limits<uint64_t>::max()).value_or(0);
        passage_of_.emplace(w, std::make_pair(in_pass, now.passages.size()));
        now.passages.push_back(std::move(passage));
    }
}

}  // namespace ThorImplementation
