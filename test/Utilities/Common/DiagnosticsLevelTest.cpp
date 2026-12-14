#include "Utilities/Common/DiagnosticsLevel.h"

#include "gtest/gtest.h"

using ThorImplementation::DiagnosticsLevel;
using ThorImplementation::parseDiagnosticsLevel;

TEST(DiagnosticsLevel, UnsetEmptyOrZeroIsOff) {
    EXPECT_EQ(parseDiagnosticsLevel(nullptr), DiagnosticsLevel::OFF);
    EXPECT_EQ(parseDiagnosticsLevel(""), DiagnosticsLevel::OFF);
    EXPECT_EQ(parseDiagnosticsLevel("0"), DiagnosticsLevel::OFF);
}

TEST(DiagnosticsLevel, NamedLevels) {
    for (const char *value : {"2", "verbose", "VERBOSE", "full", "FULL"}) {
        EXPECT_EQ(parseDiagnosticsLevel(value), DiagnosticsLevel::VERBOSE) << value;
    }
    for (const char *value : {"3", "trace", "TRACE"}) {
        EXPECT_EQ(parseDiagnosticsLevel(value), DiagnosticsLevel::TRACE) << value;
    }
    for (const char *value : {"1", "yes", "on", "00", "4"}) {
        EXPECT_EQ(parseDiagnosticsLevel(value), DiagnosticsLevel::ON) << value;
    }
}

TEST(DiagnosticsLevel, EachLevelIncludesTheOnesBelow) {
    EXPECT_LT(DiagnosticsLevel::OFF, DiagnosticsLevel::ON);
    EXPECT_LT(DiagnosticsLevel::ON, DiagnosticsLevel::VERBOSE);
    EXPECT_LT(DiagnosticsLevel::VERBOSE, DiagnosticsLevel::TRACE);
}
