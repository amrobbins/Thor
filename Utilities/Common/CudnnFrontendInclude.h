#pragma once

// The one way Thor includes cuDNN frontend.
//
// cuDNN frontend specializes nlohmann::adl_serializer<float> to write a float as an 8-digit hex string (and to read
// only that). A translation unit that sees the specialization still emits nlohmann's inline functions under the same
// names as every other translation unit (basic_json's constructor from a float, get<float>, the optional<float>
// conversions, ...), only with the hex body, and the linker keeps one copy of each for the whole library. Which copy
// wins depends on link order, so every float Thor writes to or reads from JSON anywhere (optimizer and loss settings,
// layer options, expression nodes) could silently become a hex string, or a saved number could fail to load.
//
// So a translation unit that includes cuDNN frontend compiles nlohmann in its own ABI namespace: CMake defines
// NLOHMANN_JSON_NAMESPACE_NO_VERSION=1 for each source that includes this header (thor_isolate_cudnn_frontend_json,
// CMakeLists.txt), which makes its nlohmann namespace nlohmann::json_abi... instead of nlohmann::json_abi_v3_..., and
// its symbols can no longer stand in for anyone else's. Such a translation unit must not pass nlohmann::json to or from
// the rest of Thor; that would fail to link rather than fail silently.

#include <nlohmann/json.hpp>

#if !defined(NLOHMANN_JSON_VERSION_MAJOR) ||                                                                         \
    (NLOHMANN_JSON_VERSION_MAJOR * 10000 + NLOHMANN_JSON_VERSION_MINOR * 100 + NLOHMANN_JSON_VERSION_PATCH) < 31102
#error "Thor needs nlohmann/json 3.11.2 or newer (its ABI namespaces) to keep cuDNN frontend's float serializer to itself."
#endif

#if !NLOHMANN_JSON_NAMESPACE_NO_VERSION
#error "A source that includes Utilities/Common/CudnnFrontendInclude.h must be compiled with NLOHMANN_JSON_NAMESPACE_NO_VERSION=1. CMake sets it for sources that include this header directly; one that gets it through another header needs adding by hand (see thor_isolate_cudnn_frontend_json in CMakeLists.txt)."
#endif

#include <cudnn_frontend.h>
