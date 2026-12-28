#pragma once

// The convolutional layers of public models, each with how often its model runs it: what thor_model_gap_benchmark times.
//
// Every model is walked as its published code builds it (the file or paper is named with each), so shapes and counts
// follow from the definition and are not listed by hand. parameters() and gmacs() are what the walk adds up to, with
// what is no layer of this table (fully connected heads, attention) added from its formula: thor_model_gap_benchmark
// --list prints them beside the published figures.
//
// In the table: convolutions, transposed convolutions, poolings, upsamplings, and the normalizations among them. Not in it:
// activations that are layers of their own, residual sums, concatenations, attention, fully connected layers. ConvNeXt's
// fully connected layers on channels-last maps are 1x1 convolutions here, as its first code release had them.
//
// Needs nothing of Thor's, so it compiles and can be checked without a GPU.

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PublicModels {

enum class Kind { Convolution, Transposed, Pooling, Upsampling, BatchNorm, GroupNorm, LayerNorm };
enum class Act { None, Relu, Relu6, LeakyRelu, Swish, Gelu, Sigmoid, Tanh };

struct Axis {
    uint32_t filter = 1, stride = 1, dilation = 1;
    uint32_t before = 0, after = 0;  // padding; a transposed convolution's shortens its output
    bool operator==(const Axis&) const = default;
};

// A layer on one example's channels-last map [size..., in] -> [out_size..., out].
struct Layer {
    Kind kind = Kind::Convolution;
    std::vector<uint64_t> size, out_size;
    uint64_t in = 0, out = 0;
    std::vector<Axis> axes;  // convolutions and poolings
    uint32_t groups = 1;     // convolutions; of a GroupNorm, its groups (as many as channels: an instance normalization)
    bool bias = false;
    // Of a convolution, that a BatchNorm follows, with `act` behind it: in training it runs bare, and in inference with a
    // bias and `act` where the placement folds the normalization into it. Without one, `act` is its own in both.
    // Of a BatchNorm, that it follows a convolution it is folded into: one that is not transposed.
    bool batch_normed = false;
    Act act = Act::None;
    bool maximum = false;         // poolings
    bool linear = false;          // upsamplings
    bool align_corners = false;   // linear ones
    bool input_gradient = true;   // false: it reads the network's input
    bool operator==(const Layer&) const = default;

    [[nodiscard]] uint32_t rank() const { return static_cast<uint32_t>(size.size()); }
};

inline uint64_t product(const std::vector<uint64_t>& dims) {
    uint64_t of = 1;
    for (const uint64_t dim : dims) of *= dim;
    return of;
}
inline bool isConvolution(const Layer& layer) { return layer.kind == Kind::Convolution || layer.kind == Kind::Transposed; }
// Whether an inference placement folds the BatchNorm behind a convolution into it.
inline bool foldsBatchNorm(const Layer& layer) { return layer.batch_normed && layer.kind == Kind::Convolution; }
inline uint64_t taps(const Layer& layer) {
    uint64_t of = 1;
    for (const Axis& axis : layer.axes) of *= axis.filter;
    return of;
}
inline uint64_t weights(const Layer& layer) { return isConvolution(layer) ? layer.in / layer.groups * layer.out * taps(layer) : 0; }
// Multiply-adds of a forward, an example.
inline uint64_t macs(const Layer& layer) { return weights(layer) * product(layer.kind == Kind::Transposed ? layer.size : layer.out_size); }
inline uint64_t parameters(const Layer& layer) {
    if (isConvolution(layer)) return weights(layer) + (layer.bias ? layer.out : 0);
    return layer.kind == Kind::Pooling || layer.kind == Kind::Upsampling ? 0 : 2 * layer.in;
}

inline const char* actName(Act act) {
    constexpr const char* names[] = {"", "relu", "relu6", "leaky", "swish", "gelu", "sigmoid", "tanh"};
    return names[static_cast<size_t>(act)];
}
inline std::string joined(const std::vector<uint64_t>& dims) {
    std::string of;
    for (const uint64_t dim : dims) of += (of.empty() ? "" : "x") + std::to_string(dim);
    return of;
}
// As the tables name it: "conv 64>256 1x1 56x56 bn relu".
inline std::string nameOf(const Layer& layer) {
    constexpr const char* kinds[] = {"conv", "transposed", "pool", "upsample", "batchnorm", "groupnorm", "layernorm"};
    std::string name = kinds[static_cast<size_t>(layer.kind)];
    if (layer.kind == Kind::GroupNorm && layer.groups == layer.in) name = "instancenorm";
    const auto each = [&](const std::function<uint64_t(const Axis&)>& of) {
        std::vector<uint64_t> values;
        for (const Axis& axis : layer.axes) values.push_back(of(axis));
        return values;
    };
    if (isConvolution(layer)) {
        const bool depthwise = layer.groups > 1 && layer.groups == layer.in && layer.in == layer.out;
        name += depthwise ? " dw " + std::to_string(layer.in) : " " + std::to_string(layer.in) + ">" + std::to_string(layer.out);
        if (layer.groups > 1 && !depthwise) name += " g" + std::to_string(layer.groups);
    } else {
        if (layer.kind == Kind::Pooling) name += layer.maximum ? " max" : " avg";
        if (layer.kind == Kind::Upsampling) name += layer.linear ? (layer.align_corners ? " linear-corners" : " linear") : " nearest";
        name += " " + std::to_string(layer.in);
        if (layer.kind == Kind::GroupNorm && layer.groups != layer.in) name += " g" + std::to_string(layer.groups);
    }
    if (!layer.axes.empty()) {
        name += " " + joined(each([](const Axis& axis) { return axis.filter; }));
        const std::vector<uint64_t> strides = each([](const Axis& axis) { return axis.stride; }), dilations = each([](const Axis& axis) { return axis.dilation; });
        const auto uniform = [](const std::vector<uint64_t>& of) { return std::all_of(of.begin(), of.end(), [&](uint64_t value) { return value == of.front(); }); };
        if (product(strides) > 1) name += "/" + (uniform(strides) ? std::to_string(strides.front()) : joined(strides));
        if (product(dilations) > 1) name += " d" + (uniform(dilations) ? std::to_string(dilations.front()) : joined(dilations));
    }
    name += " " + joined(layer.size);
    if (layer.kind == Kind::Upsampling) name += ">" + joined(layer.out_size);
    if (layer.batch_normed && isConvolution(layer)) name += " bn";
    if (layer.kind == Kind::BatchNorm && !layer.batch_normed) name += " unfolded";
    if (layer.act != Act::None) name += std::string(" ") + actName(layer.act);
    if (!layer.input_gradient) name += " first";
    return name;
}

// A map in a model as it is walked, and where it came from.
struct Map {
    std::vector<uint64_t> size;
    uint64_t channels = 0;
    bool network_input = false;
};

// Collects a model's layers, each different one once with its count.
class Model {
   public:
    Model(std::string name, uint32_t batch) : name_(std::move(name)), batch_(batch) {}

    struct Conv {
        std::vector<uint32_t> stride = {}, dilation = {};              // one value: of every axis
        std::optional<std::vector<uint32_t>> padding = std::nullopt;   // both ends; none given: dilation * (filter - 1) / 2
        uint32_t groups = 1;
        Act act = Act::None;
        enum class Norm { Batch, None } norm = Norm::Batch;
        std::optional<bool> bias = std::nullopt;                       // none given: without a BatchNorm
        bool transposed = false;
        uint32_t times = 1;                                            // the same layer on the same map, several times
    };

    static Map input(std::vector<uint64_t> size, uint64_t channels) { return {std::move(size), channels, true}; }

    Map conv(const Map& x, uint64_t out, const std::vector<uint32_t>& filter, Conv how) {
        const size_t rank = x.size.size();
        const auto along = [&](const std::vector<uint32_t>& of, size_t axis) { return of.empty() ? 1u : of.size() == 1 ? of.front() : of.at(axis); };
        Layer layer;
        layer.kind = how.transposed ? Kind::Transposed : Kind::Convolution;
        layer.size = x.size;
        layer.in = x.channels;
        layer.out = out;
        layer.groups = how.groups;
        layer.batch_normed = how.norm == Conv::Norm::Batch;
        layer.bias = how.bias.value_or(!layer.batch_normed);
        layer.act = how.act;
        layer.input_gradient = !x.network_input;
        if (x.channels % how.groups != 0 || out % how.groups != 0) throw std::logic_error(name_ + ": groups that do not divide the channels");
        for (size_t a = 0; a < rank; ++a) {
            Axis axis{along(filter, a), along(how.stride, a), along(how.dilation, a)};
            const uint32_t reach = axis.dilation * (axis.filter - 1);
            axis.before = axis.after = how.padding.has_value() ? along(*how.padding, a) : reach / 2;
            const uint64_t extent = x.size[a], padding = axis.before + axis.after;
            if (!how.transposed && extent + padding < reach + 1) throw std::logic_error(name_ + ": a filter larger than its map");
            layer.out_size.push_back(how.transposed ? (extent - 1) * axis.stride + reach + 1 - padding : (extent + padding - reach - 1) / axis.stride + 1);
            layer.axes.push_back(axis);
        }
        add(layer, how.times);
        const Map y{layer.out_size, out, false};
        if (layer.batch_normed) norm(y, Kind::BatchNorm, 1, how.times, foldsBatchNorm(layer));
        return y;
    }

    Map pool(const Map& x, bool maximum, const std::vector<uint32_t>& window, const std::vector<uint32_t>& stride, const std::vector<uint32_t>& padding, uint32_t times = 1) {
        Layer layer;
        layer.kind = Kind::Pooling;
        layer.size = x.size;
        layer.in = layer.out = x.channels;
        layer.maximum = maximum;
        for (size_t a = 0; a < x.size.size(); ++a) {
            const Axis axis{window.at(a), stride.at(a), 1, padding.at(a), padding.at(a)};
            layer.out_size.push_back((x.size[a] + 2 * axis.before - axis.filter) / axis.stride + 1);
            layer.axes.push_back(axis);
        }
        add(layer, times);
        return {layer.out_size, x.channels, false};
    }
    // The mean of the whole map: [1..., C].
    Map globalAverage(const Map& x, uint32_t times = 1) {
        const std::vector<uint32_t> window(x.size.begin(), x.size.end());
        return pool(x, false, window, window, std::vector<uint32_t>(window.size(), 0), times);
    }

    Map upsample(const Map& x, const std::vector<uint64_t>& to, bool linear, bool align_corners = false, uint32_t times = 1) {
        Layer layer;
        layer.kind = Kind::Upsampling;
        layer.size = x.size;
        layer.out_size = to;
        layer.in = layer.out = x.channels;
        layer.linear = linear;
        layer.align_corners = align_corners;
        add(layer, times);
        return {to, x.channels, false};
    }

    void norm(const Map& x, Kind kind, uint32_t groups = 1, uint32_t times = 1, bool folded = false) {
        Layer layer;
        layer.kind = kind;
        layer.batch_normed = folded;
        layer.size = layer.out_size = x.size;
        layer.in = layer.out = x.channels;
        layer.groups = kind == Kind::GroupNorm ? groups : 1;
        add(layer, times);
    }

    void elsewhere(uint64_t parameters) { elsewhere_ += parameters; }
    void published(double parameters_in_millions, std::optional<double> gmacs = std::nullopt) {
        published_parameters_ = parameters_in_millions;
        published_gmacs_ = gmacs;
    }

    [[nodiscard]] const std::string& name() const { return name_; }
    [[nodiscard]] uint32_t batch() const { return batch_; }
    [[nodiscard]] const std::vector<std::pair<Layer, uint32_t>>& layers() const { return layers_; }
    [[nodiscard]] uint64_t parameters() const {
        uint64_t of = elsewhere_;
        for (const auto& [layer, count] : layers_) of += count * PublicModels::parameters(layer);
        return of;
    }
    [[nodiscard]] double gmacs() const {
        double of = 0.0;
        for (const auto& [layer, count] : layers_) of += static_cast<double>(count) * static_cast<double>(macs(layer));
        return of / 1.0e9;
    }
    [[nodiscard]] std::optional<double> publishedParameters() const { return published_parameters_; }  // in millions
    [[nodiscard]] std::optional<double> publishedGmacs() const { return published_gmacs_; }

   private:
    void add(const Layer& layer, uint32_t times) {
        for (auto& [known, count] : layers_) {
            if (known == layer) {
                count += times;
                return;
            }
        }
        layers_.emplace_back(layer, times);
    }

    std::string name_;
    uint32_t batch_;
    std::vector<std::pair<Layer, uint32_t>> layers_;
    uint64_t elsewhere_ = 0;
    std::optional<double> published_parameters_, published_gmacs_;
};

using Conv = Model::Conv;
inline constexpr Conv::Norm kNoNorm = Conv::Norm::None;
inline Map joinedOf(const Map& a, uint64_t channels) { return {a.size, a.channels + channels, false}; }  // a concatenation

// torchvision's Bottleneck (resnet.py): the stride and the dilation on the 3x3, at any rank.
inline Map bottleneck(Model& m, Map x, uint64_t width, uint64_t out, uint32_t stride, uint32_t groups, uint32_t dilation = 1) {
    if (stride != 1 || x.channels != out) (void)m.conv(x, out, {1}, {.stride = {stride}});
    Map y = m.conv(x, width, {1}, {.act = Act::Relu});
    y = m.conv(y, width, {3}, {.stride = {stride}, .dilation = {dilation}, .groups = groups, .act = Act::Relu});
    return m.conv(y, out, {1}, {});
}

// torchvision's ResNet-50 and ResNeXt-50 32x4d, and the backbone of its DeepLabV3 (`dilated`: the last two stages keep
// their maps and dilate instead).
inline Map resnet50Features(Model& m, const std::vector<uint64_t>& size, uint32_t groups, uint32_t width_per_group, bool dilated) {
    Map x = m.conv(Model::input(size, 3), 64, {7}, {.stride = {2}, .act = Act::Relu});
    x = m.pool(x, true, {3, 3}, {2, 2}, {1, 1});
    const uint32_t blocks[] = {3, 4, 6, 3};
    uint32_t dilation = 1;
    for (uint32_t stage = 0; stage < 4; ++stage) {
        const uint64_t planes = 64ull << stage, width = planes * width_per_group / 64 * groups;
        const bool dilates = dilated && stage >= 2;
        for (uint32_t block = 0; block < blocks[stage]; ++block) {
            const uint32_t stride = block == 0 && stage > 0 && !dilates ? 2 : 1;
            x = bottleneck(m, x, width, 4 * planes, stride, groups, dilation);  // a dilated stage's first block has the one before's
            if (dilates && block == 0) dilation *= 2;
        }
    }
    return x;
}
inline Model resnet50() {
    Model m("resnet50", 32);
    m.globalAverage(resnet50Features(m, {224, 224}, 1, 64, false));
    m.elsewhere(2048 * 1000 + 1000);
    m.published(25.557032, 4.089);
    return m;
}
inline Model resnext50() {
    Model m("resnext50", 32);
    m.globalAverage(resnet50Features(m, {224, 224}, 32, 4, false));
    m.elsewhere(2048 * 1000 + 1000);
    m.published(25.028904, 4.230);
    return m;
}

// torchvision's DeepLabV3 on ResNet-50 (segmentation/deeplabv3.py), 21 classes, at the 520 x 520 it is evaluated at.
inline Model deeplabv3() {
    Model m("deeplabv3-r50", 8);
    const std::vector<uint64_t> image = {520, 520};
    const Map x = resnet50Features(m, image, 1, 64, true);
    (void)m.conv(x, 256, {1}, {.act = Act::Relu});
    for (const uint32_t rate : {12u, 24u, 36u}) (void)m.conv(x, 256, {3}, {.dilation = {rate}, .act = Act::Relu});
    (void)m.upsample(m.conv(m.globalAverage(x), 256, {1}, {.act = Act::Relu}), x.size, true);
    Map y = m.conv({x.size, 5 * 256}, 256, {1}, {.act = Act::Relu});
    y = m.conv(m.conv(y, 256, {3}, {.act = Act::Relu}), 21, {1}, {.norm = kNoNorm});
    (void)m.upsample(y, image, true);
    // The auxiliary classifier on the third stage (fcn.py's head).
    Map aux = m.conv({x.size, 1024}, 256, {3}, {.act = Act::Relu});
    (void)m.upsample(m.conv(aux, 21, {1}, {.norm = kNoNorm}), image, true);
    m.published(42.004074, 178.722);
    return m;
}

// torchvision's RegNetX-3.2GF (regnet.py): bottlenecks of ratio 1, groups of 48 channels.
inline Model regnetx() {
    Model m("regnetx-3.2gf", 32);
    Map x = m.conv(Model::input({224, 224}, 3), 32, {3}, {.stride = {2}, .act = Act::Relu});
    const std::pair<uint32_t, uint64_t> stages[] = {{2, 96}, {6, 192}, {15, 432}, {2, 1008}};
    for (const auto& [depth, width] : stages)
        for (uint32_t block = 0; block < depth; ++block) x = bottleneck(m, x, width, width, block == 0 ? 2 : 1, static_cast<uint32_t>(width / 48));
    m.globalAverage(x);
    m.elsewhere(1008 * 1000 + 1000);
    m.published(15.296552, 3.177);
    return m;
}

// torchvision's MobileNetV2 (mobilenetv2.py).
inline Model mobilenetv2() {
    Model m("mobilenetv2", 32);
    Map x = m.conv(Model::input({224, 224}, 3), 32, {3}, {.stride = {2}, .act = Act::Relu6});
    const uint32_t stages[][4] = {{1, 16, 1, 1}, {6, 24, 2, 2}, {6, 32, 3, 2}, {6, 64, 4, 2}, {6, 96, 3, 1}, {6, 160, 3, 2}, {6, 320, 1, 1}};
    for (const auto& [expand, out, repeats, first_stride] : stages) {
        for (uint32_t block = 0; block < repeats; ++block) {
            const uint32_t inner = static_cast<uint32_t>(x.channels) * expand;
            if (expand != 1) x = m.conv(x, inner, {1}, {.act = Act::Relu6});
            x = m.conv(x, inner, {3}, {.stride = {block == 0 ? first_stride : 1}, .groups = inner, .act = Act::Relu6});
            x = m.conv(x, out, {1}, {});
        }
    }
    m.globalAverage(m.conv(x, 1280, {1}, {.act = Act::Relu6}));
    m.elsewhere(1280 * 1000 + 1000);
    m.published(3.504872, 0.301);
    return m;
}

// Squeeze and excitation: the map's mean through two 1x1 convolutions.
inline void squeezeExcitation(Model& m, const Map& x, uint64_t squeezed, Act act) {
    const Map mean = m.globalAverage(x);
    const std::vector<uint32_t> one(x.size.size(), 1);
    (void)m.conv(m.conv(mean, squeezed, one, {.act = act, .norm = kNoNorm}), x.channels, one, {.act = Act::Sigmoid, .norm = kNoNorm});
}

// torchvision's EfficientNet-B0 (efficientnet.py).
inline Model efficientnetb0() {
    Model m("efficientnet-b0", 32);
    Map x = m.conv(Model::input({224, 224}, 3), 32, {3}, {.stride = {2}, .act = Act::Swish});
    const uint32_t stages[][5] = {{1, 3, 1, 16, 1}, {6, 3, 2, 24, 2}, {6, 5, 2, 40, 2}, {6, 3, 2, 80, 3}, {6, 5, 1, 112, 3}, {6, 5, 2, 192, 4}, {6, 3, 1, 320, 1}};
    for (const auto& [expand, filter, first_stride, out, repeats] : stages) {
        for (uint32_t block = 0; block < repeats; ++block) {
            const uint32_t in = static_cast<uint32_t>(x.channels), inner = in * expand;
            if (expand != 1) x = m.conv(x, inner, {1}, {.act = Act::Swish});
            x = m.conv(x, inner, {filter}, {.stride = {block == 0 ? first_stride : 1}, .groups = inner, .act = Act::Swish});
            squeezeExcitation(m, x, in / 4, Act::Swish);
            x = m.conv(x, out, {1}, {});
        }
    }
    m.globalAverage(m.conv(x, 1280, {1}, {.act = Act::Swish}));
    m.elsewhere(1280 * 1000 + 1000);
    m.published(5.288548, 0.386);
    return m;
}

// torchvision's ConvNeXt-T (convnext.py).
inline Model convnextt() {
    Model m("convnext-t", 32);
    Map x = m.conv(Model::input({224, 224}, 3), 96, {4}, {.stride = {4}, .padding = {{0}}, .norm = kNoNorm});
    m.norm(x, Kind::LayerNorm);
    const std::pair<uint32_t, uint32_t> stages[] = {{3, 96}, {3, 192}, {9, 384}, {3, 768}};
    for (const auto& [depth, width] : stages) {
        if (x.channels != width) {
            m.norm(x, Kind::LayerNorm);
            x = m.conv(x, width, {2}, {.stride = {2}, .padding = {{0}}, .norm = kNoNorm});
        }
        (void)m.conv(x, width, {7}, {.groups = width, .norm = kNoNorm, .times = depth});
        m.norm(x, Kind::LayerNorm, 1, depth);
        const Map wide = m.conv(x, 4 * width, {1}, {.act = Act::Gelu, .norm = kNoNorm, .times = depth});
        x = m.conv(wide, width, {1}, {.norm = kNoNorm, .times = depth});
        m.elsewhere(static_cast<uint64_t>(depth) * width);  // its scale a channel
    }
    m.globalAverage(x);
    m.elsewhere(2 * 768 + 768 * 1000 + 1000);
    m.published(28.589128, 4.456);
    return m;
}

// YOLOv8s with its neck and detection head (ultralytics' yolov8.yaml, scale s, 80 classes) at 640 x 640.
inline Model yolov8s() {
    Model m("yolov8s", 16);
    const auto conv = [&](const Map& x, uint64_t out, uint32_t filter, uint32_t stride = 1) { return m.conv(x, out, {filter}, {.stride = {stride}, .act = Act::Swish}); };
    const auto c2f = [&](const Map& x, uint64_t out, uint32_t repeats) {
        const Map split = conv(x, out, 1);
        const Map half = {split.size, out / 2, false};
        for (uint32_t i = 0; i < repeats; ++i) (void)conv(conv(half, out / 2, 3), out / 2, 3);
        return conv({x.size, (2 + repeats) * (out / 2), false}, out, 1);
    };
    const auto twice = [](const Map& x) { return std::vector<uint64_t>{2 * x.size[0], 2 * x.size[1]}; };
    Map x = c2f(conv(conv(Model::input({640, 640}, 3), 32, 3, 2), 64, 3, 2), 64, 1);
    const Map p3 = c2f(conv(x, 128, 3, 2), 128, 2), p4 = c2f(conv(p3, 256, 3, 2), 256, 2);
    // SPPF: three maximum poolings in a row, and all four concatenated.
    const Map half = conv(c2f(conv(p4, 512, 3, 2), 512, 1), 256, 1);
    (void)m.pool(half, true, {5, 5}, {1, 1}, {2, 2}, 3);
    const Map p5 = conv({half.size, 4 * 256, false}, 512, 1);
    const Map up4 = c2f(joinedOf(m.upsample(p5, twice(p5), false), 256), 256, 1);
    const Map out3 = c2f(joinedOf(m.upsample(up4, twice(up4), false), 128), 128, 1);
    const Map out4 = c2f(joinedOf(conv(out3, 128, 3, 2), 256), 256, 1), out5 = c2f(joinedOf(conv(out4, 256, 3, 2), 512), 512, 1);
    for (const Map& level : {out3, out4, out5}) {
        (void)m.conv(conv(conv(level, 64, 3), 64, 3), 64, {1}, {.norm = kNoNorm});
        (void)m.conv(conv(conv(level, 128, 3), 128, 3), 80, {1}, {.norm = kNoNorm});
    }
    m.elsewhere(16);  // the head's fixed 16-tap mean of its distributions
    m.published(11.166560, 14.4);
    return m;
}

// HRNetV2-W48 for Cityscapes (HRNet-Semantic-Segmentation, seg_hrnet.py), 19 classes, trained at 512 x 1024.
inline Model hrnetw48() {
    Model m("hrnetv2-w48", 4);
    const std::vector<uint64_t> image = {512, 1024};
    const auto conv = [&](const Map& x, uint64_t out, uint32_t filter, uint32_t stride, bool relu) { return m.conv(x, out, {filter}, {.stride = {stride}, .act = relu ? Act::Relu : Act::None}); };
    Map x = conv(conv(Model::input(image, 3), 64, 3, 2, true), 64, 3, 2, true);
    for (int block = 0; block < 4; ++block) x = bottleneck(m, x, 64, 256, 1, 1);
    std::vector<Map> branches = {conv(x, 48, 3, 1, true), conv(x, 96, 3, 2, true)};
    const uint32_t modules[] = {1, 4, 3};
    for (uint32_t stage = 0; stage < 3; ++stage) {
        if (stage > 0) branches.push_back(conv(branches.back(), 2 * branches.back().channels, 3, 2, true));
        for (uint32_t module = 0; module < modules[stage]; ++module) {
            for (const Map& branch : branches)
                for (int block = 0; block < 4; ++block) (void)conv(conv(branch, branch.channels, 3, 1, true), branch.channels, 3, 1, false);
            // Every branch gets the sum of all: finer ones through strided convolutions, coarser ones upsampled.
            for (size_t to = 0; to < branches.size(); ++to) {
                for (size_t from = 0; from < branches.size(); ++from) {
                    if (from > to) (void)m.upsample(conv(branches[from], branches[to].channels, 1, 1, false), branches[to].size, true);
                    Map down = branches[from];
                    for (size_t step = from; step < to; ++step) down = conv(down, step + 1 == to ? branches[to].channels : branches[from].channels, 3, 2, step + 1 != to);
                }
            }
        }
    }
    for (size_t branch = 1; branch < branches.size(); ++branch) (void)m.upsample(branches[branch], branches[0].size, true);
    const Map all = {branches[0].size, 48 + 96 + 192 + 384, false};
    const Map classes = m.conv(m.conv(all, all.channels, {1}, {.act = Act::Relu, .bias = true}), 19, {1}, {.norm = kNoNorm});
    (void)m.upsample(classes, image, true);
    m.published(65.8, 696.2 / 4);  // its GFLOPs are of 1024 x 2048
    return m;
}

// The U-Net with transposed convolutions (milesial's Pytorch-UNet, after Ronneberger et al.), one class, 512 x 512.
inline Model unet() {
    Model m("unet", 8);
    const auto twice = [&](const Map& x, uint64_t out) { return m.conv(m.conv(x, out, {3}, {.act = Act::Relu}), out, {3}, {.act = Act::Relu}); };
    std::vector<Map> skips;
    Map x = twice(Model::input({512, 512}, 3), 64);
    for (uint64_t channels = 128; channels <= 1024; channels *= 2) {
        skips.push_back(x);
        x = twice(m.pool(x, true, {2, 2}, {2, 2}, {0, 0}), channels);
    }
    for (; !skips.empty(); skips.pop_back()) {
        const Map up = m.conv(x, x.channels / 2, {2}, {.stride = {2}, .padding = {{0}}, .norm = kNoNorm, .transposed = true});
        x = twice(joinedOf(up, skips.back().channels), up.channels);
    }
    (void)m.conv(x, 1, {1}, {.norm = kNoNorm});
    m.published(31.037633);
    return m;
}

// Stable Diffusion 1.5's U-Net (CompVis, openaimodel.py with v1-inference.yaml) on 64 x 64 latents: its residual blocks,
// the 1x1 projections and normalizations of its transformers, and its resampling. The transformers' own layers are elsewhere.
inline Model stableDiffusion() {
    Model m("sd1.5-unet", 8);
    const auto normed = [&](const Map& x, uint64_t out, uint32_t filter, uint32_t stride = 1) {
        m.norm(x, Kind::GroupNorm, 32);
        return m.conv(x, out, {filter}, {.stride = {stride}, .norm = kNoNorm});
    };
    const auto residual = [&](const Map& x, uint64_t out) {
        if (x.channels != out) (void)m.conv(x, out, {1}, {.norm = kNoNorm});
        m.elsewhere(1280 * out + out);  // the time embedding's
        return normed(normed(x, out, 3), out, 3);
    };
    const auto transformer = [&](const Map& x) {
        const uint64_t d = x.channels, context = 768;
        (void)m.conv(normed(x, d, 1), d, {1}, {.norm = kNoNorm});
        m.elsewhere(4 * d * d + d + 2 * d * d + 2 * context * d + d + (8 * d * d + 8 * d) + (4 * d * d + d) + 6 * d);
    };
    m.elsewhere(320 * 1280 + 1280 + 1280 * 1280 + 1280);
    Map x = m.conv(Model::input({64, 64}, 4), 320, {3}, {.norm = kNoNorm});
    std::vector<Map> skips = {x};
    const uint64_t widths[] = {320, 640, 1280, 1280};
    for (int level = 0; level < 4; ++level) {
        for (int block = 0; block < 2; ++block) {
            x = residual(x, widths[level]);
            if (level < 3) transformer(x);
            skips.push_back(x);
        }
        if (level < 3) skips.push_back(x = m.conv(x, x.channels, {3}, {.stride = {2}, .norm = kNoNorm}));
    }
    x = residual(x, 1280);
    transformer(x);
    x = residual(x, 1280);
    for (int level = 3; level >= 0; --level) {
        for (int block = 0; block < 3; ++block) {
            x = residual(joinedOf(x, skips.back().channels), widths[level]);
            skips.pop_back();
            if (level < 3) transformer(x);
        }
        if (level > 0) x = m.conv(m.upsample(x, {2 * x.size[0], 2 * x.size[1]}, false), x.channels, {3}, {.norm = kNoNorm});
    }
    (void)normed(x, 4, 3);
    m.published(859.520964);
    return m;
}

// ResNeXt-101 in 3-d (Hara et al., 3D-ResNets-PyTorch's resnext.py), 32 groups, a 16-frame clip at 112 x 112, 400 classes.
inline Model resnext3d() {
    Model m("resnext3d-101", 8);
    Map x = m.conv(Model::input({16, 112, 112}, 3), 64, {7}, {.stride = {1, 2, 2}, .act = Act::Relu});
    x = m.pool(x, true, {3, 3, 3}, {2, 2, 2}, {1, 1, 1});
    const uint32_t blocks[] = {3, 4, 23, 3};
    for (uint32_t stage = 0; stage < 4; ++stage)
        for (uint32_t block = 0; block < blocks[stage]; ++block) x = bottleneck(m, x, 128ull << stage, 256ull << stage, block == 0 && stage > 0 ? 2 : 1, 32);
    m.globalAverage(x);
    m.elsewhere(2048 * 400 + 400);
    return m;
}

// X3D-M (pytorchvideo's x3d.py and hub/x3d.py), a 16-frame clip at 224 x 224.
inline Model x3dm() {
    Model m("x3d-m", 8);
    Map x = m.conv(Model::input({16, 224, 224}, 3), 24, {1, 3, 3}, {.stride = {1, 2, 2}, .norm = kNoNorm, .bias = false});
    x = m.conv(x, 24, {3, 1, 1}, {.groups = 24, .act = Act::Relu});
    const std::pair<uint32_t, uint64_t> stages[] = {{3, 24}, {5, 48}, {11, 96}, {7, 192}};
    for (const auto& [depth, width] : stages) {
        const uint32_t inner = static_cast<uint32_t>(width * 9 / 4);
        const auto squeezed = [&] {  // round_width(inner, 0.0625), its multiples of 8
            const double wanted = inner * 0.0625;
            const uint64_t near = std::max<uint64_t>(8, static_cast<uint64_t>(wanted + 4) / 8 * 8);
            return static_cast<double>(near) < 0.9 * wanted ? near + 8 : near;
        }();
        for (uint32_t block = 0; block < depth; ++block) {
            const uint32_t stride = block == 0 ? 2 : 1;
            if (block == 0) (void)m.conv(x, width, {1}, {.stride = {1, stride, stride}, .norm = x.channels != width ? Conv::Norm::Batch : kNoNorm, .bias = false});
            Map y = m.conv(x, inner, {1}, {.act = Act::Relu});
            y = m.conv(y, inner, {3}, {.stride = {1, stride, stride}, .groups = inner, .act = Act::Swish});
            if (block % 2 == 0) squeezeExcitation(m, y, squeezed, Act::Relu);
            x = m.conv(y, width, {1}, {});
        }
    }
    const Map wide = m.conv(x, 432, {1}, {.act = Act::Relu});
    (void)m.conv(m.globalAverage(wide), 2048, {1}, {.act = Act::Relu, .norm = kNoNorm, .bias = false});
    m.elsewhere(2048 * 400 + 400);
    m.published(3.79);
    return m;
}

// torchvision's R(2+1)D-18 (video/resnet.py), a 16-frame clip at 112 x 112.
inline Model r2plus1d() {
    Model m("r2plus1d-18", 8);
    const auto split = [&](const Map& x, uint64_t middle, uint64_t out, uint32_t stride, bool relu) {
        const Map y = m.conv(x, middle, {1, 3, 3}, {.stride = {1, stride, stride}, .act = Act::Relu});
        return m.conv(y, out, {3, 1, 1}, {.stride = {stride, 1, 1}, .act = relu ? Act::Relu : Act::None});
    };
    Map x = m.conv(Model::input({16, 112, 112}, 3), 45, {1, 7, 7}, {.stride = {1, 2, 2}, .act = Act::Relu});
    x = m.conv(x, 64, {3, 1, 1}, {.act = Act::Relu});
    for (uint32_t stage = 0; stage < 4; ++stage) {
        for (uint32_t block = 0; block < 2; ++block) {
            const uint64_t planes = 64ull << stage, middle = x.channels * planes * 27 / (x.channels * 9 + 3 * planes);
            const uint32_t stride = block == 0 && stage > 0 ? 2 : 1;
            if (x.channels != planes) (void)m.conv(x, planes, {1}, {.stride = {stride}});
            x = split(split(x, middle, planes, stride, true), middle, planes, 1, false);
        }
    }
    m.globalAverage(x);
    m.elsewhere(512 * 400 + 400);
    m.published(31.505325, 40.519);
    return m;
}

// nnU-Net's 3-d full-resolution plan for BraTS (Isensee et al.): patches of 128^3, 4 modalities, 2 patches a batch,
// strided convolutions down and transposed ones up, instance normalization, deep supervision.
inline Model nnunet3d() {
    Model m("nnunet-3d", 2);
    const auto twice = [&](Map x, uint64_t out, uint32_t stride) {
        for (const uint32_t of : {stride, 1u}) {
            x = m.conv(x, out, {3}, {.stride = {of}, .norm = kNoNorm});
            m.norm(x, Kind::GroupNorm, static_cast<uint32_t>(out));
        }
        return x;
    };
    const uint64_t widths[] = {32, 64, 128, 256, 320, 320};
    std::vector<Map> skips;
    Map x = Model::input({128, 128, 128}, 4);
    for (const uint64_t width : widths) skips.push_back(x = twice(x, width, skips.empty() ? 1 : 2));
    skips.pop_back();
    for (; !skips.empty(); skips.pop_back()) {
        const Map up = m.conv(x, skips.back().channels, {2}, {.stride = {2}, .padding = {{0}}, .norm = kNoNorm, .transposed = true});
        x = twice(joinedOf(up, skips.back().channels), up.channels, 1);
        (void)m.conv(x, 4, {1}, {.norm = kNoNorm});
    }
    return m;
}

// wav2vec 2.0's feature extractor (fairseq's wav2vec2.py, conv_feature_layers), 250,000 samples of audio.
inline Model wav2vec2() {
    Model m("wav2vec2-features", 8);
    Map x = Model::input({250000}, 1);
    const std::pair<uint32_t, uint32_t> layers[] = {{10, 5}, {3, 2}, {3, 2}, {3, 2}, {3, 2}, {2, 2}, {2, 2}};
    for (const auto& [filter, stride] : layers) {
        const bool first = x.network_input;  // its normalization, a group a channel, comes between it and its GELU
        x = m.conv(x, 512, {filter}, {.stride = {stride}, .padding = {{0}}, .act = first ? Act::None : Act::Gelu, .norm = kNoNorm, .bias = false});
        if (first) m.norm(x, Kind::GroupNorm, 512);
    }
    return m;
}

// The convolutions of NeMo's Conformer-CTC Large (conformer_ctc_char.yaml's table: 18 layers of 512, a filter of 31):
// striding subsampling of 16 s of 80 mel bands and each layer's convolution module.
inline Model conformer() {
    Model m("conformer-l", 16);
    Map x = m.conv(Model::input({1600, 80}, 1), 512, {3}, {.stride = {2}, .act = Act::Relu, .norm = kNoNorm});
    x = m.conv(x, 512, {3}, {.stride = {2}, .act = Act::Relu, .norm = kNoNorm});
    const Map frames = {{x.size[0]}, 512, false};
    constexpr uint32_t kLayers = 18;
    m.norm(frames, Kind::LayerNorm, 1, kLayers);
    (void)m.conv(frames, 1024, {1}, {.norm = kNoNorm, .times = kLayers});  // a gated linear unit halves it
    (void)m.conv(frames, 512, {31}, {.groups = 512, .act = Act::Swish, .times = kLayers});
    (void)m.conv(frames, 512, {1}, {.norm = kNoNorm, .times = kLayers});
    return m;
}

// QuartzNet 15x5 (NeMo's quartznet_15x5.yaml), 16 s of 64 mel bands: separable convolutions.
inline Model quartznet() {
    Model m("quartznet15x5", 32);
    const auto separable = [&](const Map& x, uint64_t out, uint32_t filter, uint32_t stride, uint32_t dilation, bool relu) {
        const uint32_t groups = static_cast<uint32_t>(x.channels);
        const Map y = m.conv(x, x.channels, {filter}, {.stride = {stride}, .dilation = {dilation}, .groups = groups, .norm = kNoNorm, .bias = false});
        return m.conv(y, out, {1}, {.act = relu ? Act::Relu : Act::None});
    };
    Map x = separable(Model::input({1600}, 64), 256, 33, 2, 1, true);
    const std::pair<uint32_t, uint64_t> stages[] = {{33, 256}, {39, 256}, {51, 512}, {63, 512}, {75, 512}};
    for (const auto& [filter, channels] : stages) {
        for (int block = 0; block < 3; ++block) {
            (void)m.conv(x, channels, {1}, {});  // the residual's
            for (int repeat = 0; repeat < 5; ++repeat) x = separable(x, channels, filter, 1, 1, repeat < 4);
        }
    }
    x = m.conv(separable(x, 512, 87, 1, 2, true), 1024, {1}, {.act = Act::Relu});
    (void)m.conv(x, 29, {1}, {.norm = kNoNorm});
    m.published(18.9);
    return m;
}

// Conv-TasNet (Luo and Mesgarani; N 512, L 16, B 128, H 512, Sc 128, P 3, X 8, R 3), 4 s at 8 kHz: a dilated temporal network
// between a convolution and a transposed one. Its PReLUs are leaky ReLUs here, without the learned slope.
inline Model convtasnet() {
    Model m("conv-tasnet", 8);
    Map x = m.conv(Model::input({32000}, 1), 512, {16}, {.stride = {8}, .padding = {{0}}, .norm = kNoNorm, .bias = false});
    m.norm(x, Kind::GroupNorm, 1);
    const Map encoded = x;
    x = m.conv(x, 128, {1}, {.norm = kNoNorm});
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (uint32_t dilation = 1; dilation <= 128; dilation *= 2) {
            Map y = m.conv(x, 512, {1}, {.act = Act::LeakyRelu, .norm = kNoNorm});
            m.norm(y, Kind::GroupNorm, 1);
            y = m.conv(y, 512, {3}, {.dilation = {dilation}, .groups = 512, .act = Act::LeakyRelu, .norm = kNoNorm});
            m.norm(y, Kind::GroupNorm, 1);
            for (int path = 0; path < 2; ++path) (void)m.conv(y, 128, {1}, {.norm = kNoNorm});  // the residual's and the skip's
            m.elsewhere(2);
        }
    }
    (void)m.conv(x, 1024, {1}, {.act = Act::Sigmoid, .norm = kNoNorm});
    (void)m.conv(encoded, 1, {16}, {.stride = {8}, .padding = {{0}}, .norm = kNoNorm, .bias = false, .transposed = true, .times = 2});
    m.published(5.1);
    return m;
}

// HiFi-GAN V1's generator (jik876/hifi-gan, models.py with config_v1.json) on its training segments of 8192 samples. The
// leaky ReLU in front of each convolution is a layer of its own there.
inline Model hifigan() {
    Model m("hifigan-v1", 16);
    const auto conv = [&](const Map& x, uint32_t filter, uint32_t dilation) { return m.conv(x, x.channels, {filter}, {.dilation = {dilation}, .norm = kNoNorm}); };
    Map x = m.conv(Model::input({32}, 80), 512, {7}, {.norm = kNoNorm});
    const std::pair<uint32_t, uint32_t> ups[] = {{16, 8}, {16, 8}, {4, 2}, {4, 2}};
    for (const auto& [filter, stride] : ups) {
        x = m.conv(x, x.channels / 2, {filter}, {.stride = {stride}, .padding = {{(filter - stride) / 2}}, .norm = kNoNorm, .transposed = true});
        for (const uint32_t block : {3u, 7u, 11u})
            for (const uint32_t dilation : {1u, 3u, 5u}) (void)conv(conv(x, block, dilation), block, 1);
    }
    (void)m.conv(x, 1, {7}, {.act = Act::Tanh, .norm = kNoNorm});
    m.published(13.92);
    return m;
}

inline std::vector<Model> all() {
    return {resnet50(), resnext50(), regnetx(), mobilenetv2(), efficientnetb0(), convnextt(), yolov8s(), deeplabv3(), hrnetw48(), unet(), stableDiffusion(),
            resnext3d(), x3dm(), r2plus1d(), nnunet3d(), wav2vec2(), conformer(), quartznet(), convtasnet(), hifigan()};
}

}  // namespace PublicModels
