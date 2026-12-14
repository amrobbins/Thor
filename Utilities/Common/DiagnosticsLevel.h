#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace ThorImplementation {

// How much a THOR_*_DIAGNOSTICS environment variable asks a stage to print. Each level includes the ones below it.
enum class DiagnosticsLevel : uint8_t { OFF, ON, VERBOSE, TRACE };

// Unset, empty or "0": OFF. "2", "verbose" / "VERBOSE", "full" / "FULL": VERBOSE. "3", "trace" / "TRACE": TRACE.
// Anything else: ON.
[[nodiscard]] inline DiagnosticsLevel parseDiagnosticsLevel(const char *value) noexcept {
    if (value == nullptr) return DiagnosticsLevel::OFF;
    const std::string_view mode(value);
    if (mode.empty() || mode == "0") return DiagnosticsLevel::OFF;
    if (mode == "3" || mode == "trace" || mode == "TRACE") return DiagnosticsLevel::TRACE;
    if (mode == "2" || mode == "verbose" || mode == "VERBOSE" || mode == "full" || mode == "FULL")
        return DiagnosticsLevel::VERBOSE;
    return DiagnosticsLevel::ON;
}

// The level `variable` asks for, read from the environment on each call. Callers on a hot path read it once into a
// function-local static: the environment is fixed for the process by then.
[[nodiscard]] inline DiagnosticsLevel diagnosticsLevelFromEnvironment(const char *variable) noexcept {
    return parseDiagnosticsLevel(std::getenv(variable));
}

}  // namespace ThorImplementation
