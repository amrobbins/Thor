#include "Utilities/Expression/ConvolutionForms.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace ThorImplementation {

namespace {

std::optional<std::string> only_form;  // ScopedConvolutionFormForTests's

// An axis that the convolution does not move along.
bool isUnit(const ConvolutionForm& form, size_t axis) {
    return form.w[axis + 1] == 1 && form.strides[axis] == 1 && form.pre_padding[axis] == 0 && form.post_padding[axis] == 0;
}

// The tensors' and the convolution's axes, one of them gone.
void dropAxis(ConvolutionForm& form, size_t axis) {
    const auto at = static_cast<std::ptrdiff_t>(axis);
    for (std::vector<uint64_t>* const dims : {&form.x, &form.w, &form.y}) dims->erase(dims->begin() + at + 1);
    for (std::vector<int64_t>* const of : {&form.strides, &form.dilations, &form.pre_padding, &form.post_padding}) of->erase(of->begin() + at);
}

std::optional<ConvolutionForm> describedOtherwise(const ConvolutionForm& form) {
    ConvolutionForm other = form;
    if (form.strides.size() == 3) {
        other.name = "of rank 2";
        if (isUnit(form, 0)) {
            other.x[0] *= form.x[1];
            other.y[0] *= form.y[1];
            dropAxis(other, 0);
            return other;
        }
        if (isUnit(form, 1) && isUnit(form, 2)) {
            other.x[2] *= form.x[3];
            other.y[2] *= form.y[3];
            dropAxis(other, 2);
            return other;
        }
        return std::nullopt;
    }
    for (const size_t axis : {size_t{0}, size_t{1}}) {
        if (!isUnit(form, axis) || form.x[axis + 1] != 1) continue;
        other.name = "along the other axis";
        for (std::vector<uint64_t>* const dims : {&other.x, &other.w, &other.y}) std::swap((*dims)[1], (*dims)[2]);
        for (std::vector<int64_t>* const of : {&other.strides, &other.dilations, &other.pre_padding, &other.post_padding}) std::swap((*of)[0], (*of)[1]);
        return other;
    }
    return std::nullopt;
}

std::optional<ConvolutionForm> turnedRound(const ConvolutionForm& form) {
    ConvolutionForm other = form;
    other.name += kTurnedForm;
    other.turned = true;
    std::swap(other.x, other.y);
    other.w.front() = form.x.back();
    other.w.back() = form.w.front() / form.groups;
    for (size_t axis = 0; axis < form.strides.size(); ++axis) {
        const int64_t reach = form.dilations[axis] * (static_cast<int64_t>(form.w[axis + 1]) - 1);
        if (form.strides[axis] != 1 || form.pre_padding[axis] > reach || form.post_padding[axis] > reach) return std::nullopt;
        other.pre_padding[axis] = reach - form.pre_padding[axis];
        other.post_padding[axis] = reach - form.post_padding[axis];
    }
    return other;
}

}  // namespace

FilterTurn ConvolutionForm::turn() const {
    if (!turned) throw std::logic_error("ConvolutionForm::turn: the form " + name + " reads the filter as it is.");
    uint64_t taps = 1;
    for (size_t axis = 1; axis + 1 < w.size(); ++axis) taps *= w[axis];
    // w is [the layer's inputs, taps..., a group's outputs].
    return {w.back() * groups, taps, w.front() / groups, groups};
}

ConvolutionForm::Exchange ConvolutionForm::exchange() const {
    if (!exchanged) throw std::logic_error("ConvolutionForm::exchange: the form " + name + " has the layer's tensors.");
    const auto between = [](const std::vector<uint64_t>& dims) {
        uint64_t positions = 1;
        for (size_t axis = 1; axis + 1 < dims.size(); ++axis) positions *= dims[axis];
        return positions;
    };
    const uint64_t examples = w.back(), outputs = w.front(), group_inputs = x.front(), inputs = group_inputs * groups;
    return {.x = {{group_inputs, between(x), groups, examples}, {1, inputs, group_inputs, inputs * between(x)}},
            .dy = {{outputs, between(w), examples}, {1, outputs, outputs * between(w)}},
            .dw = {{outputs, between(y), group_inputs}, {1, outputs, outputs * between(y)}}};
}

std::optional<ConvolutionForm> filterGradientAsForward(const ConvolutionForm& as_it_is) {
    ConvolutionForm form = as_it_is;
    form.name = kExchangedForm;
    form.exchanged = true;
    const uint64_t examples = as_it_is.x.front(), group_inputs = as_it_is.w.back(), outputs = as_it_is.w.front();
    form.x.front() = group_inputs, form.x.back() = as_it_is.groups * examples;
    form.w = as_it_is.y, form.w.front() = outputs, form.w.back() = examples;
    form.y = as_it_is.w, form.y.front() = group_inputs, form.y.back() = outputs;
    form.strides = as_it_is.dilations, form.dilations = as_it_is.strides;
    for (size_t axis = 0; axis < form.strides.size(); ++axis) {
        const auto last = [axis](const std::vector<uint64_t>& of) { return static_cast<int64_t>(of[axis + 1]) - 1; };
        form.post_padding[axis] =
            as_it_is.dilations[axis] * last(as_it_is.w) + as_it_is.strides[axis] * last(as_it_is.y) - last(as_it_is.x) - as_it_is.pre_padding[axis];
        if (form.post_padding[axis] < 0) return std::nullopt;
    }
    return form;
}

std::vector<ConvolutionForm> convolutionForms(const ConvolutionForm& as_it_is) {
    const size_t axes = as_it_is.strides.size();
    const auto isOf = [&](const auto& of, size_t size) { return of.size() == size; };
    if ((axes != 2 && axes != 3) || !isOf(as_it_is.dilations, axes) || !isOf(as_it_is.pre_padding, axes) || !isOf(as_it_is.post_padding, axes) ||
        !isOf(as_it_is.x, axes + 2) || !isOf(as_it_is.w, axes + 2) || !isOf(as_it_is.y, axes + 2) || as_it_is.turned || as_it_is.groups == 0 ||
        as_it_is.x.back() != as_it_is.w.back() * as_it_is.groups || as_it_is.y.back() != as_it_is.w.front() || as_it_is.w.front() % as_it_is.groups != 0) {
        throw std::invalid_argument("convolutionForms: a convolution of rank 2 or 3 on [N, axes..., C], [K, taps..., C / groups] and [N, axes..., K].");
    }
    std::vector<ConvolutionForm> forms = {as_it_is};
    if (std::all_of(as_it_is.w.begin() + 1, as_it_is.w.end() - 1, [](uint64_t taps) { return taps == 1; })) return forms;
    if (std::optional<ConvolutionForm> other = describedOtherwise(as_it_is)) forms.push_back(*std::move(other));
    for (size_t form = 0, described = forms.size(); form < described; ++form)
        if (std::optional<ConvolutionForm> other = turnedRound(forms[form])) forms.push_back(*std::move(other));
    return forms;
}

bool convolutionFormsTimed() {
    const char* const setting = std::getenv("THOR_CONVOLUTION_FORMS");
    return setting == nullptr || std::string(setting) != "0";
}

ScopedConvolutionFormForTests::ScopedConvolutionFormForTests(std::string name) { only_form = std::move(name); }
ScopedConvolutionFormForTests::~ScopedConvolutionFormForTests() { only_form.reset(); }
const std::optional<std::string>& convolutionFormForTests() { return only_form; }

}  // namespace ThorImplementation
