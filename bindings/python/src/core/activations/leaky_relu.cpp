#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

#include "DeepLearning/Api/Layers/Activations/Activation.h"
#include "DeepLearning/Api/Layers/Activations/LeakyRelu.h"

#include <cmath>

namespace nb = nanobind;
using namespace nb::literals;
using namespace std;
using namespace Thor;

void bind_leaky_relu(nb::module_ &m) {
    auto activation = nb::class_<LeakyRelu, Activation>(m, "LeakyRelu");
    activation.attr("__module__") = "thor.activations";

    activation.def_static(
        "__new__",
        [](nb::handle cls, double negative_slope) -> std::shared_ptr<LeakyRelu> {
            if (!std::isfinite(negative_slope)) {
                throw nb::value_error("LeakyRelu requires a finite negative_slope");
            }
            LeakyRelu::Builder b;
            b.negativeSlope(negative_slope);

            std::shared_ptr<Activation> base = b.build();
            std::shared_ptr<LeakyRelu> concrete = std::dynamic_pointer_cast<LeakyRelu>(base);
            if (!concrete)
                throw nb::type_error("LeakyRelu builder did not return a LeakyRelu instance");
            return concrete;
        },
        "cls"_a, "negative_slope"_a = 0.01,
        R"nbdoc(Construct a LeakyRelu activation.)nbdoc");

    activation.def(
        "__init__",
        [](LeakyRelu *self, double negative_slope) -> void {
            (void)self;
            (void)negative_slope;
        },
        "negative_slope"_a = 0.01,
        R"nbdoc(Initialize a LeakyRelu activation (construction happens in __new__).)nbdoc");

    activation.attr("__doc__") = R"doc(
Leaky ReLU activation.

Applied elementwise:

    f(x) = x                  if x > 0
           negative_slope * x if x <= 0

Its gradient is 1 above 0 and ``negative_slope`` at and below it.
)doc";
}
