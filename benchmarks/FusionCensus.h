#pragma once

// What fusing has saved in placed networks and what it has left, by the reason that kernels stay apart (KernelFusionCensus):
// the tables of thor_fusion_census, and of thor_conv_block_benchmark and thor_transformer_block_benchmark with --census.
//
// Every tensor that one launch writes and a later one reads counts once, with the reader that could join its writer.
// What one kernel would save is a read of the tensor, and its write where nothing else reads it. That is the most there is to
// win, for a fused kernel may need more registers. (1 MB is about 0.65 us at 1.55 TB/s.) What of it is the memory's leaves out the
// reads that the device's L2 serves (KernelFusionCensus::Passage::savesOfMemory), and the reasons are ranked by that.

#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Implementation/Layers/KernelFusionCensus.h"
#include "DeepLearning/Implementation/Layers/NetworkKernelFusion.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class FusionCensus {
   public:
    // The networks to add are placed while this is alive. csv: a file for every tensor counted, or empty.
    explicit FusionCensus(const std::string& csv) {
        if (csv.empty()) return;
        csv_ = std::fopen(csv.c_str(), "w");
        if (csv_ == nullptr) throw std::runtime_error("cannot write " + csv);
        std::fprintf(csv_, "network,pass,written_by,read_by,bytes,readers,kept,since_bytes,reach,why,saves_bytes,saves_memory_bytes,network_bytes\n");
    }
    ~FusionCensus() {
        if (csv_ != nullptr) std::fclose(csv_);
    }
    FusionCensus(const FusionCensus&) = delete;
    FusionCensus& operator=(const FusionCensus&) = delete;

    // A training placement's forward and backward, or an inference placement's forward.
    void add(const std::string& network, const std::shared_ptr<Thor::PlacedNetwork>& placed, bool inference) {
        const ThorImplementation::NetworkKernelFusion* const fusion = placed->getStampedNetwork(0).getKernelFusion();
        if (fusion == nullptr) throw std::runtime_error("fusing is off (THOR_KERNEL_FUSION)");
        const Census* const census = fusion->census();
        if (census == nullptr) throw std::runtime_error(network + " was placed before its census began");
        std::vector<const Census::Pass*> passes;
        for (const Census::Pass& pass : census->passes())
            if ((pass.pass == ThorImplementation::LayerPass::Evaluation) == inference) passes.push_back(&pass);
        uint64_t total = 0, moves = 0;
        size_t launches = 0;
        for (const Census::Pass* const pass : passes) {
            total += pass->bytes;
            moves += pass->moves();
            launches += pass->launches;
        }
        if (total == 0) throw std::runtime_error(network + " launches nothing");
        if (networks_ == 0) {
            std::printf("\nWhat the launches move, and what one kernel in place of two saves of it, %%; then the same without the reads that the L2 (%.0f MB) serves:\n"
                        "%-40s %8s %9s %9s | %7s | %8s %8s %8s %8s | %7s %8s %8s\n", static_cast<double>(cache_) / 1e6, "network", "launches", "MB", "MB fused", "saved", "readers", "refused", "no offer", "never",
                        "saved", "is left", "never");
        }
        ++networks_;
        std::array<uint64_t, kReaches> saves{}, of_memory{};
        for (const Census::Pass* const pass : passes) {
            for (const Census::Passage& passage : pass->passages) {
                const size_t reach = static_cast<size_t>(passage.verdict.reach);
                const uint64_t memory = passage.savesOfMemory(cache_);
                saves[reach] += passage.saves();
                of_memory[reach] += memory;
                // A sequence's tensors have numbers for names.
                static const std::regex numbered("\\bt[0-9]+\\b");
                const std::string why = std::regex_replace(passage.verdict.why, numbered, "a tensor");
                if (csv_ != nullptr)
                    std::fprintf(csv_, "\"%s\",%s,\"%s\",\"%s\",%llu,%zu,%d,%llu,%s,\"%s\",%llu,%llu,%llu\n", network.c_str(), passName(pass->pass), passage.written_by.c_str(), passage.read_by.c_str(),
                                 ull(passage.bytes), passage.readers, passage.kept ? 1 : 0, ull(passage.since), reachName(reach), why.c_str(), ull(passage.saves()), ull(memory), ull(total));
                Reason& reason = reasons_[{reach, why}];
                const double share = 100.0 * static_cast<double>(memory) / static_cast<double>(total);
                ++reason.tensors;
                reason.bytes += memory;
                reason.share += share;
                reason.traffic += 100.0 * static_cast<double>(passage.saves()) / static_cast<double>(total);
                reason.of_network[network] += share;
                if (share > reason.largest) {
                    reason.largest = share;
                    reason.example = network + ": " + passage.written_by + " -> " + passage.read_by;
                }
            }
        }
        const auto percentOf = [&](const std::array<uint64_t, kReaches>& of, Census::Reach reach) { return 100.0 * static_cast<double>(of[static_cast<size_t>(reach)]) / static_cast<double>(total); };
        const auto percent = [&](Census::Reach reach) { return percentOf(saves, reach); };
        std::printf("%-40s %8zu %9.1f %9.1f | %7.1f | %8.1f %8.1f %8.1f %8.1f | %7.1f %8.1f %8.1f\n", network.c_str(), launches, static_cast<double>(total) / 1e6, static_cast<double>(moves) / 1e6, percent(Census::Reach::Fused),
                    percent(Census::Reach::SeveralReaders), percent(Census::Reach::Refused), percent(Census::Reach::NotOffered), percent(Census::Reach::OutOfReach), percentOf(of_memory, Census::Reach::Fused),
                    percentOf(of_memory, Census::Reach::SeveralReaders) + percentOf(of_memory, Census::Reach::Refused) + percentOf(of_memory, Census::Reach::NotOffered), percentOf(of_memory, Census::Reach::OutOfReach));
        std::fflush(stdout);
    }

    // By reason: the share of a network's traffic that one kernel in place of two would save the memory, on the average over the
    // networks added, and with the reads that the L2 serves.
    void printReasons() const {
        std::vector<std::pair<std::pair<size_t, std::string>, Reason>> sorted(reasons_.begin(), reasons_.end());
        std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first.first != b.first.first ? a.first.first < b.first.first : a.second.share > b.second.share; });
        std::printf("\nWhat keeps kernels apart: %% of a network's traffic that is left there of the memory's, the mean over %zu networks and the most in one; the mean with what the L2 serves.\n", networks_);
        std::printf("%-9s %6s %6s %7s %8s %9s %8s  %s\n", "", "mean", "most", "with L2", "networks", "tensors", "MB", "why; the largest");
        for (const auto& [key, reason] : sorted) {
            double most = 0.0;
            for (const auto& [network, share] : reason.of_network) most = std::max(most, share);
            std::printf("%-9s %6.2f %6.2f %7.2f %8zu %9zu %8.1f  %s; %s\n", reachName(key.first), reason.share / static_cast<double>(networks_), most, reason.traffic / static_cast<double>(networks_), reason.of_network.size(), reason.tensors,
                        static_cast<double>(reason.bytes) / 1e6, key.second.empty() ? "(fused)" : key.second.c_str(), reason.example.c_str());
        }
        std::fflush(stdout);
    }

   private:
    using Census = ThorImplementation::KernelFusionCensus;
    static constexpr size_t kReaches = 5;
    struct Reason {
        size_t tensors = 0;
        uint64_t bytes = 0;
        double share = 0.0, largest = -1.0, traffic = 0.0;
        std::map<std::string, double> of_network;
        std::string example;
    };

    static unsigned long long ull(uint64_t value) { return value; }
    static const char* passName(ThorImplementation::LayerPass pass) {
        return pass == ThorImplementation::LayerPass::Training ? "training" : pass == ThorImplementation::LayerPass::Backward ? "backward" : "evaluation";
    }
    static const char* reachName(size_t reach) {
        static constexpr std::array<const char*, kReaches> names = {"fused", "readers", "refused", "no offer", "never"};
        return names.at(reach);
    }

    ThorImplementation::ScopedKernelFusionCensus scope_;
    std::FILE* csv_ = nullptr;
    size_t networks_ = 0;
    uint64_t cache_ = ThorImplementation::ScopedCacheForFusion::bytes(0);
    std::map<std::pair<size_t, std::string>, Reason> reasons_;
};
