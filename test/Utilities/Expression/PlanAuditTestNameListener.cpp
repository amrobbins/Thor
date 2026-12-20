// Names each plan-audit line after the gtest that stamped the plan: THOR_CURRENT_TEST is set to "Suite.Name" while a
// test runs (PlanAudit.h prefixes its lines with it, as it does with PYTEST_CURRENT_TEST under pytest).

#include "gtest/gtest.h"

#include <cstdlib>
#include <string>

namespace {

class PlanAuditTestNameListener : public ::testing::EmptyTestEventListener {
    void OnTestStart(const ::testing::TestInfo& test) override {
        const std::string name = std::string(test.test_suite_name()) + "." + test.name();
        setenv("THOR_CURRENT_TEST", name.c_str(), 1);
    }
    void OnTestEnd(const ::testing::TestInfo& test) override {
        (void)test;
        unsetenv("THOR_CURRENT_TEST");
    }
};

// Registered before main runs the tests (gtest_main): listeners may be appended any time before RUN_ALL_TESTS.
[[maybe_unused]] const bool registered = [] {
    ::testing::UnitTest::GetInstance()->listeners().Append(new PlanAuditTestNameListener);
    return true;
}();

}  // namespace
