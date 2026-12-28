// Transformer blocks as placed networks: where a training step's and a forward's GPU time goes, stage by stage, to see
// what fusing Thor's kernels across stages and layers could save there (plans/Thor_Fusion_Sockets_Design_2026-12-22.md).
// Measures only.
//
// A network is NetworkInput [S, H] BF16 -> a gradient rivet (so the first block computes its input's gradient, as inside
// a model) -> --layers blocks -> MSE against labels of the same shape -> NetworkOutput "loss"; SGD at a learning rate of
// 1e-20, so repeated steps leave the weights as they were. Blocks (pre-norm):
//   llama   RMSNorm; Attention (causal, RoPE, no bias); + x; RMSNorm; FullyConnected H -> 2F (no bias); SwiGLU;
//           FullyConnected F -> H (no bias); + x
//   gpt     LayerNorm; Attention (causal, bias); + x; LayerNorm; FullyConnected H -> F with GELU (bias); FullyConnected
//           F -> H (bias); + x
// Three layouts of each:
//   bf16        every GEMM in BF16; each residual handed to the layer in front of it (Attention's and FullyConnected's
//               residualInput), whose last kernel adds it
//   bf16-adds   the same with each residual an Add layer of its own. The difference from bf16 is what splicing the adds
//               into the layer before them is worth
//   fp8         bf16 with the projections' and the FullyConnecteds' GEMMs block-scaled FP8 (forward and both gradients)
//
// Per layout:
//   train_us, infer_us   the GPU's time a batch, gated (PlacedNetworkTiming.h's Runner): forward, backward and SGD; and an
//                        inference-only placement's forward, its output left on the GPU
//   per layer            infer_fwd, train_fwd, bwd: its stamped plans, back to back on their stream (warm). "-" for a layer
//                        that runs its own kernels and stamps no plans
//   by stage kind        every stage of every training plan timed alone, summed by kind. A stage the plan runs beside another
//                        is timed alone, so these can add up to more than the plans
//   other                the batch's time no plan accounts for: the rivet, the input, the loss, the optimizers'
//                        updates of the GEMMs' weights, and the hand-offs between streams
// and for the first block, each stage of its training plans in order: its kind, its time alone, and what it reads and
// writes where the stage says (fused kernels and matmuls). A tensor is "sN" where stage N of the same plan wrote it last,
// else "in". The buffers are the plan's: a plan's temporaries share storage, so the last writer is the one named.
//
// --gradient-streams=on|off|on,off: the training placements with gradient work on streams of its own (on, Thor's
// default) or on the layers' data streams (Network::setGradientStreamsEnabled); both, one after the other, each
// layout's runs with its own header. THOR_GRADIENT_STREAMS=0 makes them all off. --profile takes the first.
//
// --profile=train|infer: for nsys --capture-range=cudaProfilerApi. One placement of the first --blocks entry in the first
// --layouts entry, its --batches gated batches between cudaProfilerStart and cudaProfilerStop, and nothing else timed.
// benchmarks/nsys_gpu_batch.py reads the export: every kernel a batch runs, and one batch's kernels in order.
// --attribute (with --profile): after the gated batches, still in the capture, every layer's stamped plans of that pass
// run by themselves, as the per-layer table times them: once to warm, then kAloneRuns times in an NVTX range named
// "alone <block>.<layer> <fwd|bwd> x<runs>", the device synchronized before and after. An NVTX mark "gated batches N"
// says how many batches the gated part holds. benchmarks/nsys_batch_attribution.py reads that export and takes "other"
// apart: what the batch runs that no plan run alone does (fanout sums, copies, the rivet, fused groups), what the plans'
// own kernels cost more or less in the batch than alone, the batch's idle time, and the streams' overlap. Needs NVTX
// (nvtx3/nvToolsExt.h); nsys must trace it (--trace=cuda,nvtx).
//
// --census[=<csv>]: nothing is timed. Each placement's launches that are still apart, and why (FusionCensus.h).
//
// Usage: thor_transformer_block_benchmark [--blocks=llama,gpt] [--layouts=bf16,bf16-adds,fp8] [--batch=8] [--sequence=1024]
//            [--hidden=llama:2048,gpt:1024] [--ffn=llama:5632,gpt:4096] [--heads=llama:16,gpt:16] [--layers=2]
//            [--batches=16] [--runs=10] [--samples=5] [--gradient-streams=on|off|on,off] [--profile=train|infer [--attribute]] [--census[=<csv>]]

#include "benchmarks/FusionCensus.h"
#include "benchmarks/PlacedNetworkTiming.h"

#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Swiglu.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RMSNorm.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include "cuda_profiler_api.h"

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define THOR_TRANSFORMER_BLOCK_NVTX 1
#else
#define THOR_TRANSFORMER_BLOCK_NVTX 0
#endif

#include <sstream>

namespace {

using namespace PlacedNetworkTiming;

struct Options {
    std::vector<std::string> blocks = {"llama", "gpt"};
    std::vector<std::string> layouts = {"bf16", "bf16-adds", "fp8"};
    std::map<std::string, uint64_t> hidden = {{"llama", 2048}, {"gpt", 1024}};
    std::map<std::string, uint64_t> ffn = {{"llama", 5632}, {"gpt", 4096}};
    std::map<std::string, uint64_t> heads = {{"llama", 16}, {"gpt", 16}};
    uint64_t batch = 8;
    uint64_t sequence = 1024;
    uint32_t layers = 2;
    uint32_t batches = 16;
    int runs = 10;
    int samples = 5;
    std::string profile;  // "train" or "infer": that placement alone, its gated batches inside cudaProfilerStart/Stop
    bool census = false;      // --census: what fusing leaves apart in each placement (FusionCensus.h); nothing is timed
    std::string censusCsv;
    bool attribute = false;  // with profile: each layer's plans alone after the gated batches, in NVTX ranges
    std::vector<bool> gradientStreamsList = {true};  // --gradient-streams
    bool gradientStreams = true;                     // the run's: Network::setGradientStreamsEnabled
};

// The runs of a plan in its NVTX range under --attribute.
inline constexpr int kAloneRuns = 3;

struct NamedLayer {
    std::string name;
    uint64_t id;
};

struct BuiltNetwork {
    std::unique_ptr<Thor::Network> network;
    std::vector<NamedLayer> layers;  // in order; the first layersPerBlock are the first block's
    size_t layersPerBlock = 0;
};

class BlockBuilder {
   public:
    BlockBuilder(Thor::Network& network, std::vector<NamedLayer>& layers, const Options& o, const std::string& kind, const std::string& layout)
        : network(network),
          layers(layers),
          llama(kind == "llama"),
          addLayers(layout == "bf16-adds"),
          fp8(layout == "fp8"),
          hidden(static_cast<uint32_t>(o.hidden.at(kind))),
          ffn(static_cast<uint32_t>(o.ffn.at(kind))),
          heads(static_cast<uint32_t>(o.heads.at(kind))) {}

    Thor::Tensor block(Thor::Tensor x) {
        x = attention(norm("attention_norm", x), x);
        const Thor::Tensor n = norm("ffn_norm", x);
        Thor::Tensor h;
        if (llama) {
            h = fullyConnected("ffn_up", n, 2 * ffn, nullptr, std::nullopt);
            std::shared_ptr<Thor::Activation> swiglu = Thor::Swiglu::Builder().network(network).featureInput(h).build();
            h = keep("swiglu", swiglu->getId(), swiglu->getFeatureOutput());
        } else {
            h = fullyConnected("ffn_up_gelu", n, ffn, Thor::Gelu::Builder().build(), std::nullopt);
        }
        return withResidual("ffn_add", x, [&](std::optional<Thor::Tensor> residual) {
            return fullyConnected("ffn_down", h, hidden, nullptr, residual);
        });
    }

   private:
    Thor::Tensor keep(const std::string& name, uint64_t id, const std::optional<Thor::Tensor>& output) {
        layers.push_back({name, id});
        return output.value();
    }

    Thor::Tensor norm(const std::string& name, Thor::Tensor in) {
        if (llama) {
            Thor::RMSNorm layer = Thor::RMSNorm::Builder().network(network).featureInput(in).normalizedShape({hidden}).build();
            return keep(name, layer.getId(), layer.getFeatureOutput());
        }
        Thor::LayerNorm layer = Thor::LayerNorm::Builder().network(network).featureInput(in).normalizedShape({hidden}).build();
        return keep(name, layer.getId(), layer.getFeatureOutput());
    }

    // residual + the layer that `build` makes: handed to that layer, or an Add layer after it.
    template <typename Build>
    Thor::Tensor withResidual(const std::string& addName, Thor::Tensor residual, Build&& build) {
        if (!addLayers)
            return build(std::optional<Thor::Tensor>(residual));
        const Thor::Tensor h = build(std::optional<Thor::Tensor>());
        Thor::Add layer = Thor::Add::Builder().network(network).left(h).right(residual).build();
        return keep(addName, layer.getId(), layer.getFeatureOutput());
    }

    Thor::Tensor attention(Thor::Tensor in, Thor::Tensor x) {
        return withResidual("attention_add", x, [&](std::optional<Thor::Tensor> residual) {
            Thor::Attention::Builder builder;
            builder.network(network).queryInput(in).keyInput(in).valueInput(in).numHeads(heads).hasBias(!llama).causal();
            if (llama)
                builder.useRope(true);
            if (residual.has_value())
                builder.residualInput(residual.value());
            if (fp8)
                builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
            Thor::Attention layer = builder.build();
            return keep("attention", layer.getId(), layer.getFeatureOutput());
        });
    }

    Thor::Tensor fullyConnected(const std::string& name,
                                Thor::Tensor in,
                                uint32_t features,
                                std::shared_ptr<Thor::Activation> activation,
                                std::optional<Thor::Tensor> residual) {
        Thor::FullyConnected::Builder builder;
        builder.network(network).featureInput(in).numOutputFeatures(features).preserveInputPrefixDimensions(true).hasBias(!llama);
        if (activation != nullptr)
            builder.activation(activation);
        else
            builder.noActivation();
        if (residual.has_value())
            builder.residualInput(residual.value());
        if (fp8)
            builder.fp8BlockScaling({.forward = true, .lhs_gradient = true, .rhs_gradient = true});
        Thor::FullyConnected layer = builder.build();
        return keep(name, layer.getId(), layer.getFeatureOutput());
    }

    Thor::Network& network;
    std::vector<NamedLayer>& layers;
    bool llama;
    bool addLayers;
    bool fp8;
    uint32_t hidden;
    uint32_t ffn;
    uint32_t heads;
};

BuiltNetwork buildNetwork(const Options& o, const std::string& kind, const std::string& layout, bool inference) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    BuiltNetwork built;
    built.network = std::make_unique<Thor::Network>("transformer_block_" + kind + "_" + layout + (inference ? "_infer" : "_train"));
    Thor::Network& network = *built.network;
    network.setGradientStreamsEnabled(o.gradientStreams);
    const std::vector<uint64_t> dims = {o.sequence, o.hidden.at(kind)};

    Thor::NetworkInput tokens = Thor::NetworkInput::Builder().network(network).name("tokens").dimensions(dims).dataType(bf16).build();
    Thor::Tensor x = tokens.getFeatureOutput().value();
    if (!inference)
        x = Thor::GradientRivet::Builder().network(network).tensor(x).build().getFeatureOutput().value();
    BlockBuilder builder(network, built.layers, o, kind, layout);
    for (uint32_t i = 0; i < o.layers; ++i) {
        x = builder.block(x);
        if (i == 0)
            built.layersPerBlock = built.layers.size();
    }
    if (inference) {
        Thor::NetworkOutput::Builder().network(network).name("output").inputTensor(x).dataType(bf16).build();
        return built;
    }
    Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(dims).dataType(bf16).build();
    Thor::MSE loss = Thor::MSE::Builder()
                         .network(network)
                         .predictions(x)
                         .labels(labels.getFeatureOutput().value())
                         .build();
    Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
    (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-20f).decay(0.0f).momentum(0.0f).build();
    return built;
}

struct Placement {
    BuiltNetwork built;
    std::shared_ptr<Thor::PlacedNetwork> placed;
    std::optional<double> us;  // gated GPU time a batch
    uint32_t batches = 0;      // the batches that time is of
};

void runPlansAlone(const Placement& p, bool inference);

// Builds, places, warms and times one placement; `profiled`: its gated batches inside cudaProfilerStart/Stop, and with
// --attribute each layer's plans by themselves after them.
Placement placeAndTime(const Options& o, const std::string& kind, const std::string& layout, bool inference, bool profiled) {
    Placement p;
    p.built = buildNetwork(o, kind, layout, inference);
    p.placed = p.built.network->place(
        static_cast<uint32_t>(o.batch), inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference);
    const std::vector<uint64_t> dims = {o.batch, o.sequence, o.hidden.at(kind)};
    std::map<std::string, Impl::Tensor> inputs{{"tokens", deviceBf16(dims, 1, 1.0f)}};
    if (!inference)
        inputs.emplace("labels", deviceBf16(dims, 2, 0.5f));
    Runner runner(p.placed, std::move(inputs), inference);
    runner.warm(4);
    if (profiled) {
        checkCuda(cudaDeviceSynchronize(), "synchronize");
        checkCuda(cudaProfilerStart(), "cudaProfilerStart");
    }
    p.us = runner.gated(o.batches);
    p.batches = runner.lastGatedBatches;
    if (profiled) {
        checkCuda(cudaDeviceSynchronize(), "synchronize");
        if (o.attribute) {
#if THOR_TRANSFORMER_BLOCK_NVTX
            nvtxMarkA(("gated batches " + std::to_string(p.batches)).c_str());
#endif
            runPlansAlone(p, inference);
        }
        checkCuda(cudaProfilerStop(), "cudaProfilerStop");
    }
    return p;
}

// Every layer's stamped plans of the pass, each by itself on its stamping stream as timePlan runs it: once to warm,
// then kAloneRuns times inside an NVTX range "alone <block>.<layer> <fwd|bwd> x<runs>". The device is synchronized
// before each range opens and before it closes, so the GPU work of a range lies inside it.
void runPlansAlone(const Placement& p, bool inference) {
#if THOR_TRANSFORMER_BLOCK_NVTX
    const auto alone = [](const std::string& label,
                          const std::shared_ptr<Impl::StampedExecutionPlan>& plan,
                          const std::unordered_map<std::string, float>& scalars) {
        if (plan == nullptr)
            return;
        Stream stream = plan->stampingStream();
        const auto runOnce = [&]() {
            if (scalars.empty())
                plan->runOn(stream);
            else
                plan->runOn(stream, scalars);
        };
        runOnce();
        checkCuda(cudaDeviceSynchronize(), "synchronize");
        nvtxRangePushA(("alone " + label + " x" + std::to_string(kAloneRuns)).c_str());
        for (int r = 0; r < kAloneRuns; ++r)
            runOnce();
        checkCuda(cudaDeviceSynchronize(), "synchronize");
        nvtxRangePop();
    };
    for (size_t i = 0; i < p.built.layers.size(); ++i) {
        const NamedLayer& layer = p.built.layers[i];
        const std::shared_ptr<Impl::CustomLayer> custom = customLayerOf(p.placed, layer.id);
        if (custom == nullptr)
            continue;
        const std::string name = std::to_string(i / p.built.layersPerBlock) + "." + layer.name;
        if (inference) {
            alone(name + " fwd", custom->stampedPlansForDiagnostics(/*evaluation=*/true).forward, {});
            continue;
        }
        const Impl::CustomLayer::StampedPlansForDiagnostics plans = custom->stampedPlansForDiagnostics();
        alone(name + " fwd", plans.forward, {});
        alone(name + " bwd", plans.backward, plans.backward_runtime_scalars);
    }
#else
    (void)p;
    (void)inference;
#endif
}

std::string usOrWhy(const std::optional<double>& us) { return us.has_value() ? fmt(us.value()) : "- (the gate opened early)"; }

std::string shapeOf(const Impl::StageTensorDiagnostic& tensor) {
    std::string out;
    for (const uint64_t d : tensor.dims) out += (out.empty() ? "" : "x") + std::to_string(d);
    char mb[32];
    std::snprintf(mb, sizeof(mb), " %.1fMB", static_cast<double>(tensor.bytes) / 1.0e6);
    return (out.empty() ? "?" : out) + " " + Impl::TensorDescriptor::getElementTypeName(tensor.dtype) + (tensor.bytes >= 100000 ? mb : "");
}

// Times every stage of a plan alone, adds it to `byKind`, and (print) writes a line a stage.
void timeStages(const Options& o,
                const std::string& layer,
                const char* pass,
                const std::shared_ptr<Impl::StampedExecutionPlan>& plan,
                const std::unordered_map<std::string, float>& scalars,
                bool print,
                std::map<std::string, std::pair<double, int>>& byKind) {
    if (plan == nullptr)
        return;
    const std::vector<std::string> kinds = plan->stageKindNames();
    const std::vector<Impl::StageIoDiagnostic> io = plan->stageIoDiagnostics();
    std::map<uintptr_t, size_t> writer;
    for (size_t i = 0; i < kinds.size(); ++i) {
        const double us = timePlan(plan, scalars, o.runs, o.samples, static_cast<int>(i));
        std::pair<double, int>& sum = byKind[kinds[i]];
        sum.first += us;
        sum.second += 1;
        std::string text;
        if (i < io.size()) {
            for (const Impl::StageTensorDiagnostic& read : io[i].reads) {
                const auto from = writer.find(read.address);
                text += (text.empty() ? "" : ", ") + shapeOf(read) + " (" + (from == writer.end() ? "in" : "s" + std::to_string(from->second)) + ")";
            }
            std::string writes;
            for (const Impl::StageTensorDiagnostic& write : io[i].writes) {
                writes += (writes.empty() ? "" : ", ") + shapeOf(write);
                writer[write.address] = i;
            }
            if (!writes.empty())
                text += " -> " + writes;
        }
        if (print)
            std::printf("    %-15s %-3s s%-2zu %-18s %8s  %s\n", layer.c_str(), pass, i, kinds[i].c_str(), fmt(us).c_str(), text.c_str());
    }
}

void runLayout(const Options& o, const std::string& kind, const std::string& layout) {
    std::printf("\n%s, %s: batch %lu x %lu tokens, H %lu, F %lu, %lu heads, %u blocks, gradient streams %s\n",
                kind.c_str(),
                layout.c_str(),
                o.batch,
                o.sequence,
                o.hidden.at(kind),
                o.ffn.at(kind),
                o.heads.at(kind),
                o.layers,
                o.gradientStreams && gradientStreamsAllowed() ? "on" : "off");
    std::fflush(stdout);
    const Placement train = placeAndTime(o, kind, layout, /*inference=*/false, /*profiled=*/false);
    const Placement infer = placeAndTime(o, kind, layout, /*inference=*/true, /*profiled=*/false);
    std::printf("  train_us %s, infer_us %s (gated GPU time a batch)\n", usOrWhy(train.us).c_str(), usOrWhy(infer.us).c_str());

    std::printf("  %-18s %10s %10s %10s %7s  %s\n", "layer", "infer_fwd", "train_fwd", "bwd", "share", "stages (train fwd | bwd)");
    double trainSum = 0.0, inferSum = 0.0;
    for (size_t i = 0; i < train.built.layers.size(); ++i) {
        const NamedLayer& layer = train.built.layers[i];
        const std::string name = std::to_string(i / train.built.layersPerBlock) + "." + layer.name;
        const std::shared_ptr<Impl::CustomLayer> t = customLayerOf(train.placed, layer.id);
        const std::shared_ptr<Impl::CustomLayer> n = customLayerOf(infer.placed, infer.built.layers[i].id);
        double fwd = std::nan(""), bwd = std::nan(""), inf = std::nan("");
        std::string stages = "- (its own kernels, no stamped plans; in other)";
        if (t != nullptr) {
            const Impl::CustomLayer::StampedPlansForDiagnostics plans = t->stampedPlansForDiagnostics();
            fwd = timePlan(plans.forward, {}, o.runs, o.samples);
            bwd = timePlan(plans.backward, plans.backward_runtime_scalars, o.runs, o.samples);
            stages = stagesOf(plans.forward) + " | " + stagesOf(plans.backward);
            if (t->getNumFusedCustomLossGradients() != 0)
                stages = "[bwd includes MSE's gradient] " + stages;
        }
        if (n != nullptr)
            inf = timePlan(n->stampedPlansForDiagnostics(/*evaluation=*/true).forward, {}, o.runs, o.samples);
        const double both = (std::isfinite(fwd) ? fwd : 0.0) + (std::isfinite(bwd) ? bwd : 0.0);
        trainSum += both;
        inferSum += std::isfinite(inf) ? inf : 0.0;
        char share[16] = "-";
        if (train.us.has_value() && both > 0.0)
            std::snprintf(share, sizeof(share), "%.1f%%", 100.0 * both / train.us.value());
        std::printf("  %-18s %10s %10s %10s %7s  %s\n", name.c_str(), fmt(inf).c_str(), fmt(fwd).c_str(), fmt(bwd).c_str(), share, stages.c_str());
    }
    if (train.us.has_value() && infer.us.has_value())
        std::printf("  %-18s %10s %21s %6.1f%%\n",
                    "other",
                    fmt(infer.us.value() - inferSum).c_str(),
                    fmt(train.us.value() - trainSum).c_str(),
                    100.0 * (train.us.value() - trainSum) / train.us.value());
    std::fflush(stdout);

    std::printf("  the first block's stages, each alone (us)\n");
    std::map<std::string, std::pair<double, int>> forwardKinds, backwardKinds;
    for (size_t i = 0; i < train.built.layers.size(); ++i) {
        const NamedLayer& layer = train.built.layers[i];
        const std::shared_ptr<Impl::CustomLayer> t = customLayerOf(train.placed, layer.id);
        if (t == nullptr)
            continue;
        const bool print = i < train.built.layersPerBlock;
        const Impl::CustomLayer::StampedPlansForDiagnostics plans = t->stampedPlansForDiagnostics();
        timeStages(o, layer.name, "fwd", plans.forward, {}, print, forwardKinds);
        timeStages(o, layer.name, "bwd", plans.backward, plans.backward_runtime_scalars, print, backwardKinds);
    }
    std::printf("  by stage kind, all blocks: us (stages)\n  %-22s %18s %18s %7s\n", "kind", "train_fwd", "bwd", "share");
    std::map<std::string, std::pair<double, int>> all = forwardKinds;
    for (const auto& [name, sum] : backwardKinds) {
        all[name].first += sum.first;
        all[name].second += sum.second;
    }
    for (const auto& [name, sum] : all) {
        const auto cell = [&](const std::map<std::string, std::pair<double, int>>& kinds) -> std::string {
            const auto it = kinds.find(name);
            return it == kinds.end() ? "-" : fmt(it->second.first) + " (" + std::to_string(it->second.second) + ")";
        };
        char share[16] = "-";
        if (train.us.has_value())
            std::snprintf(share, sizeof(share), "%.1f%%", 100.0 * sum.first / train.us.value());
        std::printf("  %-22s %18s %18s %7s\n", name.c_str(), cell(forwardKinds).c_str(), cell(backwardKinds).c_str(), share);
    }
    std::fflush(stdout);
}

// --census: every block and layout, placed for training and for inference.
void runCensus(const Options& o) {
    FusionCensus census(o.censusCsv);
    for (const std::string& kind : o.blocks) {
        for (const std::string& layout : o.layouts) {
            for (const bool inference : {false, true}) {
                const BuiltNetwork built = buildNetwork(o, kind, layout, inference);
                census.add(kind + " " + layout + (inference ? ", inference" : ", training"),
                           built.network->place(static_cast<uint32_t>(o.batch), inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference),
                           inference);
            }
        }
    }
    census.printReasons();
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream all(text);
    std::string one;
    while (std::getline(all, one, ','))
        if (!one.empty())
            out.push_back(one);
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const size_t equals = arg.find('=');
        const std::string key = arg.substr(0, equals);
        const std::string value = equals == std::string::npos ? "" : arg.substr(equals + 1);
        const auto perBlock = [&](std::map<std::string, uint64_t>& values) {
            for (const std::string& pair : splitList(value)) {
                const size_t colon = pair.find(':');
                if (colon == std::string::npos || !values.count(pair.substr(0, colon)))
                    throw std::invalid_argument(key + " takes llama:N and gpt:N, not '" + pair + "'");
                values[pair.substr(0, colon)] = std::stoull(pair.substr(colon + 1));
            }
        };
        if (key == "--blocks")
            o.blocks = splitList(value);
        else if (key == "--layouts")
            o.layouts = splitList(value);
        else if (key == "--hidden")
            perBlock(o.hidden);
        else if (key == "--ffn")
            perBlock(o.ffn);
        else if (key == "--heads")
            perBlock(o.heads);
        else if (key == "--batch")
            o.batch = std::stoull(value);
        else if (key == "--sequence")
            o.sequence = std::stoull(value);
        else if (key == "--layers")
            o.layers = static_cast<uint32_t>(std::stoul(value));
        else if (key == "--batches")
            o.batches = static_cast<uint32_t>(std::stoul(value));
        else if (key == "--runs")
            o.runs = std::stoi(value);
        else if (key == "--samples")
            o.samples = std::stoi(value);
        else if (key == "--profile")
            o.profile = value;
        else if (key == "--attribute" && equals == std::string::npos)
            o.attribute = true;
        else if (key == "--census" && (equals == std::string::npos || !value.empty())) {
            o.census = true;
            o.censusCsv = value;
        }
        else if (key == "--gradient-streams") {
            o.gradientStreamsList.clear();
            for (const std::string& setting : splitList(value)) {
                if (setting != "on" && setting != "off")
                    throw std::invalid_argument("--gradient-streams takes on, off or both, not '" + setting + "'");
                o.gradientStreamsList.push_back(setting == "on");
            }
            if (o.gradientStreamsList.empty())
                throw std::invalid_argument("--gradient-streams takes on, off or both");
        }
        else
            throw std::invalid_argument("unknown argument '" + arg + "'");
    }
    for (const std::string& kind : o.blocks)
        if (!o.hidden.count(kind))
            throw std::invalid_argument("unknown block '" + kind + "' (llama, gpt)");
    for (const std::string& layout : o.layouts)
        if (layout != "bf16" && layout != "bf16-adds" && layout != "fp8")
            throw std::invalid_argument("unknown layout '" + layout + "' (bf16, bf16-adds, fp8)");
    if (o.blocks.empty() || o.layouts.empty() || o.batch == 0 || o.sequence == 0 || o.layers == 0 || o.batches == 0 || o.runs <= 0 || o.samples <= 0)
        throw std::invalid_argument("--blocks and --layouts must name something, and the counts must be positive");
    if (!o.profile.empty() && o.profile != "train" && o.profile != "infer")
        throw std::invalid_argument("--profile takes train or infer");
    if (o.attribute && o.profile.empty())
        throw std::invalid_argument("--attribute goes with --profile=train or --profile=infer");
    if (o.attribute && !THOR_TRANSFORMER_BLOCK_NVTX)
        throw std::invalid_argument("--attribute needs NVTX (nvtx3/nvToolsExt.h), which this build did not find");
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options o = parse(argc, argv);
        o.gradientStreams = o.gradientStreamsList.front();
        cudaDeviceProp prop{};
        checkCuda(cudaGetDeviceProperties(&prop, 0), "device properties");
        std::printf("%s; runs %d, samples %d\n", prop.name, o.runs, o.samples);
        if (o.census) {
            runCensus(o);
            return 0;
        }
        if (!o.profile.empty()) {
            const Placement p = placeAndTime(o, o.blocks[0], o.layouts[0], o.profile == "infer", /*profiled=*/true);
            std::printf("profiled %s, %s, %s, gradient streams %s: %u batches, %s us a batch (a retry's batches are in the capture too)%s\n",
                        o.blocks[0].c_str(),
                        o.layouts[0].c_str(),
                        o.profile.c_str(),
                        o.gradientStreams && gradientStreamsAllowed() ? "on" : "off",
                        p.batches,
                        usOrWhy(p.us).c_str(),
                        o.attribute ? "; then each layer's plans alone" : "");
            return 0;
        }
        for (const std::string& kind : o.blocks) {
            for (const std::string& layout : o.layouts) {
                for (const bool gradientStreams : o.gradientStreamsList) {
                    o.gradientStreams = gradientStreams;
                    try {
                        runLayout(o, kind, layout);
                    } catch (const std::exception& e) {
                        // One layout that does not place says why; the others still run.
                        std::printf("  failed: %s\n", e.what());
                        std::fflush(stdout);
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_transformer_block_benchmark: %s\n", e.what());
        return 1;
    }
}
