// cuDNN frontend specializes nlohmann::adl_serializer<float> to write floats as hex strings. Thor compiles the sources
// that include cuDNN frontend in their own nlohmann ABI namespace (Utilities/Common/CudnnFrontendInclude.h), so the
// library's own float settings stay JSON numbers whatever the link order. This reads them without converting a float
// here: is_number_float and get<double> only.
#include "DeepLearning/Api/Optimizers/AdamW.h"

#include <nlohmann/json.hpp>
#include "gtest/gtest.h"

#include <memory>
#include <string>

namespace {
namespace Api = Thor;
using json = nlohmann::json;
}  // namespace

TEST(CudnnFrontendJsonIsolation, LibraryFloatSettingsAreJsonNumbers) {
    std::shared_ptr<Api::AdamW> adamw = Api::AdamW::Builder().build();
    ASSERT_NE(adamw, nullptr);
    adamw->setAlpha(0.02f);
    adamw->setEpsilon(1e-5f);

    const json j = adamw->architectureJson();
    for (const char* key : {"t", "alpha", "beta1", "beta2", "epsilon", "weight_decay"}) {
        SCOPED_TRACE(key);
        ASSERT_TRUE(j.contains(key));
        EXPECT_TRUE(j.at(key).is_number_float()) << j.at(key).dump();
    }
    EXPECT_EQ(j.at("alpha").get<double>(), static_cast<double>(0.02f));
    EXPECT_EQ(j.at("epsilon").get<double>(), static_cast<double>(1e-5f));
}
