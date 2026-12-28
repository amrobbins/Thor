cmake_minimum_required(VERSION 3.28)

# ============================================================
# Python and CUDA stack bootstrap
# ============================================================
# CMake has to identify the CUDA compiler while project() is executing, so
# the compiler path and target architectures must be initialized before the
# CUDA language is enabled. Thor intentionally still uses host nvcc for local
# builds. The CUDA runtime libraries come from the exact Python wheel stack.
# Host CUDA Toolkit headers are used only to compile Thor's AOT C++/CUDA code;
# runtime NVRTC JIT uses the bundled headers of the resolved NVRTC
# wheel/libnvrtc-builtins stack so installed wheels do not require host CUDA
# headers and local source-tree testing matches wheel runtime behavior.
option(THOR_USE_PROJECT_VENV "Use project .venv Python when present" ON)
option(THOR_ENABLE_CPU_BACKEND "Build Thor CPU backend dependency support" OFF)
option(THOR_CPU_BACKEND_USE_SYSTEM_ONEDNN "Use a system-installed oneDNN/DNNL package instead of FetchContent" OFF)

set(
        THOR_ONEDNN_CPU_RUNTIME
        "OMP"
        CACHE STRING
        "oneDNN CPU runtime for Thor's CPU backend dependency surface: OMP, TBB, THREADPOOL, SYCL, or NONE."
)
set_property(CACHE THOR_ONEDNN_CPU_RUNTIME PROPERTY STRINGS OMP TBB THREADPOOL SYCL NONE)

set(
        THOR_ONEDNN_GPU_RUNTIME
        "NONE"
        CACHE STRING
        "oneDNN GPU runtime for Thor's CPU backend dependency surface: NONE, OCL, or SYCL."
)
set_property(CACHE THOR_ONEDNN_GPU_RUNTIME PROPERTY STRINGS NONE OCL SYCL)

set(
        THOR_ONEDNN_GIT_TAG
        "v3.12.1"
        CACHE STRING
        "oneDNN Git tag to fetch when THOR_ENABLE_CPU_BACKEND=ON and THOR_CPU_BACKEND_USE_SYSTEM_ONEDNN=OFF. Must match an upstream oneDNN release tag exactly."
)

set(
        THOR_ONEDNN_ENABLE_PRIMITIVES
        "BINARY;CONCAT;ELTWISE;INNER_PRODUCT;MATMUL;POOLING;REDUCTION;REORDER;SOFTMAX;SUM"
        CACHE STRING
        "Semicolon-delimited oneDNN primitive set for Thor's initial CPU backend dependency surface. Use ALL to keep every oneDNN primitive."
)

set(
        THOR_PYTHON_EXECUTABLE
        ""
        CACHE FILEPATH
        "Python executable to use for Thor Python bindings and Python CUDA stack resolution. Overrides project .venv detection."
)

set(
        THOR_CUDA_STACK
        "python"
        CACHE STRING
        "CUDA user-space stack for local builds: python requires the selected Python environment's exact NVIDIA wheel runtime stack; host uses the host CUDA toolkit."
)
set_property(CACHE THOR_CUDA_STACK PROPERTY STRINGS python host)
if (NOT THOR_CUDA_STACK STREQUAL "python" AND NOT THOR_CUDA_STACK STREQUAL "host")
    message(FATAL_ERROR "Invalid THOR_CUDA_STACK='${THOR_CUDA_STACK}'. Use 'python' or 'host'.")
endif ()

set(_thor_selected_python "")

if (THOR_PYTHON_EXECUTABLE)
    set(_thor_selected_python "${THOR_PYTHON_EXECUTABLE}")
elseif (DEFINED Python_EXECUTABLE AND Python_EXECUTABLE)
    set(_thor_selected_python "${Python_EXECUTABLE}")
elseif (DEFINED Python3_EXECUTABLE AND Python3_EXECUTABLE)
    set(_thor_selected_python "${Python3_EXECUTABLE}")
elseif (THOR_USE_PROJECT_VENV AND EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python3")
    set(_thor_selected_python "${CMAKE_SOURCE_DIR}/.venv/bin/python3")
else ()
    find_program(_thor_found_python3 NAMES python3 python)
    if (_thor_found_python3)
        set(_thor_selected_python "${_thor_found_python3}")
    endif ()
endif ()

if (_thor_selected_python)
    set(Python_EXECUTABLE "${_thor_selected_python}" CACHE FILEPATH "Python executable for Thor bindings" FORCE)
    set(Python3_EXECUTABLE "${_thor_selected_python}" CACHE FILEPATH "Python3 executable for Thor/dependency CMake" FORCE)
endif ()

if (THOR_CUDA_STACK STREQUAL "python")
    if (NOT _thor_selected_python)
        message(FATAL_ERROR
                "THOR_CUDA_STACK=python requires a selected Python interpreter. "
                "Pass -DTHOR_PYTHON_EXECUTABLE=/path/to/venv/bin/python3 or use -DTHOR_CUDA_STACK=host.")
    endif ()

    set(_thor_cuda_stack_resolver "${CMAKE_SOURCE_DIR}/bindings/python/tools/resolve_cuda_stack_for_cmake.py")
    if (NOT EXISTS "${_thor_cuda_stack_resolver}")
        message(FATAL_ERROR "Thor Python CUDA stack resolver is missing: ${_thor_cuda_stack_resolver}")
    endif ()

    execute_process(
            COMMAND "${_thor_selected_python}" "${_thor_cuda_stack_resolver}" "${CMAKE_SOURCE_DIR}"
            RESULT_VARIABLE _thor_python_cuda_stack_result
            OUTPUT_VARIABLE _thor_python_cuda_stack_json
            ERROR_VARIABLE _thor_python_cuda_stack_error
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_STRIP_TRAILING_WHITESPACE
    )

    if (NOT _thor_python_cuda_stack_result EQUAL 0)
        message(FATAL_ERROR
                "Thor requires the selected Python environment to contain the exact CUDA user-space stack frozen into the Thor wheel manifest.\n"
                "Python: ${_thor_selected_python}\n"
                "Resolver: ${_thor_cuda_stack_resolver}\n"
                "${_thor_python_cuda_stack_error}\n"
                "Install/update the NVIDIA Python CUDA dependencies in that environment, or pass -DTHOR_CUDA_STACK=host to opt out.")
    endif ()

    string(JSON THOR_PYTHON_CUDA_VERSION GET "${_thor_python_cuda_stack_json}" cuda_version)
    string(JSON THOR_PYTHON_CUDA_STACK_NAME GET "${_thor_python_cuda_stack_json}" stack_name)

    set(_thor_python_cuda_variables
            THOR_CUDA_INCLUDE_DIR
            THOR_CUDA_CCCL_INCLUDE_DIR
            THOR_CUDNN_INCLUDE_DIR
            THOR_CUDNN_FRONTEND_INCLUDE_DIR
            THOR_CUBLAS_INCLUDE_DIR
            THOR_NVRTC_INCLUDE_DIR
            THOR_NVJITLINK_INCLUDE_DIR
            THOR_CUDART_LIBRARY
            THOR_NVJITLINK_LIBRARY
            THOR_NVRTC_BUILTINS_LIBRARY
            THOR_NVRTC_LIBRARY
            THOR_CUBLAS_LIBRARY
            THOR_CUBLASLT_LIBRARY
            THOR_CUDNN_LIBRARY
    )
    foreach (_thor_python_cuda_var IN LISTS _thor_python_cuda_variables)
        string(JSON _thor_python_cuda_value GET "${_thor_python_cuda_stack_json}" variables ${_thor_python_cuda_var})
        if (_thor_python_cuda_var MATCHES "_LIBRARY$")
            set(${_thor_python_cuda_var} "${_thor_python_cuda_value}" CACHE FILEPATH "Thor Python CUDA stack ${_thor_python_cuda_var}" FORCE)
        else ()
            set(${_thor_python_cuda_var} "${_thor_python_cuda_value}" CACHE PATH "Thor Python CUDA stack ${_thor_python_cuda_var}" FORCE)
        endif ()
    endforeach ()

    set(THOR_CUDA_INCLUDE_DIRS "")
    string(JSON _thor_python_cuda_include_count LENGTH "${_thor_python_cuda_stack_json}" include_dirs)
    if (_thor_python_cuda_include_count GREATER 0)
        math(EXPR _thor_python_cuda_include_last "${_thor_python_cuda_include_count} - 1")
        foreach (_thor_python_cuda_index RANGE 0 ${_thor_python_cuda_include_last})
            string(JSON _thor_python_cuda_include_dir GET "${_thor_python_cuda_stack_json}" include_dirs ${_thor_python_cuda_index})
            list(APPEND THOR_CUDA_INCLUDE_DIRS "${_thor_python_cuda_include_dir}")
        endforeach ()
    endif ()

    set(THOR_CUDA_LINK_LIBRARIES "")
    set(THOR_CUDA_RUNTIME_LIBRARY_DIRS "")
    string(JSON _thor_python_cuda_library_count LENGTH "${_thor_python_cuda_stack_json}" link_libraries)
    if (_thor_python_cuda_library_count GREATER 0)
        math(EXPR _thor_python_cuda_library_last "${_thor_python_cuda_library_count} - 1")
        foreach (_thor_python_cuda_index RANGE 0 ${_thor_python_cuda_library_last})
            string(JSON _thor_python_cuda_library GET "${_thor_python_cuda_stack_json}" link_libraries ${_thor_python_cuda_index})
            list(APPEND THOR_CUDA_LINK_LIBRARIES "${_thor_python_cuda_library}")
            get_filename_component(_thor_python_cuda_library_dir "${_thor_python_cuda_library}" DIRECTORY)
            list(APPEND THOR_CUDA_RUNTIME_LIBRARY_DIRS "${_thor_python_cuda_library_dir}")
        endforeach ()
    endif ()
    list(REMOVE_DUPLICATES THOR_CUDA_RUNTIME_LIBRARY_DIRS)

    # CMake would otherwise add the host CUDA runtime selected by nvcc.  Thor
    # links the exact Python-wheel libcudart explicitly in this mode.
    set(CMAKE_CUDA_RUNTIME_LIBRARY None CACHE STRING "CUDA runtime library" FORCE)
endif ()

# ============================================================
# C++23 host compiler bootstrap
# ============================================================
# CUDA 13.3+ requires a C++23-capable host compiler for nvcc's C++23 mode.
# On Ubuntu 24.04 the system default may still be GCC 13 even when GCC 14 is
# installed side by side. Prefer the versioned GCC 14 toolchain for a clean
# build unless the caller selected compilers explicitly through CMake or the
# standard CC/CXX environment variables.
option(
        THOR_AUTO_SELECT_GCC14
        "Automatically select gcc-14/g++-14 when no host compiler was explicitly requested"
        ON
)

set(_thor_c_compiler_was_explicit OFF)
if ((DEFINED CMAKE_C_COMPILER AND NOT "${CMAKE_C_COMPILER}" STREQUAL "")
        OR (DEFINED ENV{CC} AND NOT "$ENV{CC}" STREQUAL ""))
    set(_thor_c_compiler_was_explicit ON)
endif ()

set(_thor_cxx_compiler_was_explicit OFF)
if ((DEFINED CMAKE_CXX_COMPILER AND NOT "${CMAKE_CXX_COMPILER}" STREQUAL "")
        OR (DEFINED ENV{CXX} AND NOT "$ENV{CXX}" STREQUAL ""))
    set(_thor_cxx_compiler_was_explicit ON)
endif ()

if (THOR_AUTO_SELECT_GCC14 AND NOT _thor_c_compiler_was_explicit)
    find_program(_thor_gcc14 NAMES gcc-14 NO_CACHE)
    if (_thor_gcc14)
        set(CMAKE_C_COMPILER "${_thor_gcc14}" CACHE FILEPATH "C compiler for Thor" FORCE)
    endif ()
endif ()

if (THOR_AUTO_SELECT_GCC14 AND NOT _thor_cxx_compiler_was_explicit)
    find_program(_thor_gxx14 NAMES g++-14 NO_CACHE)
    if (_thor_gxx14)
        set(CMAKE_CXX_COMPILER "${_thor_gxx14}" CACHE FILEPATH "C++ compiler for Thor" FORCE)
    endif ()
endif ()

# nvcc does not automatically inherit CMake's C++ compiler selection. Pin its
# host compiler to the selected C++ compiler unless the caller explicitly set
# CMAKE_CUDA_HOST_COMPILER or CUDAHOSTCXX. This must happen before project()
# enables the CUDA language.
if ((NOT DEFINED CMAKE_CUDA_HOST_COMPILER OR "${CMAKE_CUDA_HOST_COMPILER}" STREQUAL "")
        AND (NOT DEFINED ENV{CUDAHOSTCXX} OR "$ENV{CUDAHOSTCXX}" STREQUAL ""))
    if (DEFINED CMAKE_CXX_COMPILER AND NOT "${CMAKE_CXX_COMPILER}" STREQUAL "")
        set(
                CMAKE_CUDA_HOST_COMPILER
                "${CMAKE_CXX_COMPILER}"
                CACHE FILEPATH
                "Host C++ compiler used by nvcc for Thor"
                FORCE
        )
    elseif (DEFINED ENV{CXX} AND NOT "$ENV{CXX}" STREQUAL "")
        if (IS_ABSOLUTE "$ENV{CXX}")
            set(_thor_cuda_host_cxx "$ENV{CXX}")
        else ()
            find_program(_thor_cuda_host_cxx NAMES "$ENV{CXX}")
        endif ()
        if (_thor_cuda_host_cxx)
            set(
                    CMAKE_CUDA_HOST_COMPILER
                    "${_thor_cuda_host_cxx}"
                    CACHE FILEPATH
                    "Host C++ compiler used by nvcc for Thor"
                    FORCE
            )
        endif ()
    endif ()
endif ()

# ============================================================
# Python wheel artifact selection
# ============================================================
# Wheel builds are intentionally split across the public thor-cuda distribution
# and one native backend distribution per supported SM. There is no monolithic
# wheel compatibility mode: every scikit-build wheel configure must identify the
# concrete release artifact it is producing. Ordinary source-tree CMake builds
# leave this unset and retain their existing build/install behavior.
set(
        THOR_PYTHON_WHEEL_ARTIFACT
        ""
        CACHE STRING
        "Thor Python wheel artifact: thor-cuda, thor-cuda-kernels-sm89, or thor-cuda-kernels-sm120. Empty for non-wheel source builds."
)
set_property(
        CACHE THOR_PYTHON_WHEEL_ARTIFACT
        PROPERTY STRINGS
        ""
        thor-cuda
        thor-cuda-kernels-sm89
        thor-cuda-kernels-sm120
)

set(_thor_python_kernel_wheel_sm "")
set(_thor_python_release_wheel_bundle OFF)
if (DEFINED SKBUILD_PROJECT_NAME)
    if (THOR_PYTHON_WHEEL_ARTIFACT STREQUAL "")
        message(FATAL_ERROR
                "Thor scikit-build wheel builds must set THOR_PYTHON_WHEEL_ARTIFACT to one of: "
                "thor-cuda, thor-cuda-kernels-sm89, thor-cuda-kernels-sm120.")
    elseif (THOR_PYTHON_WHEEL_ARTIFACT STREQUAL "thor-cuda")
        # The public wheel build is also Thor's complete release-wheel build.
        # CMake compiles the shared host implementation once, compiles each
        # supported SM exactly once, links the sm120 backend as the _thor
        # build-time provider, and emits the sm89/sm120 kernel wheels alongside
        # the public thor-cuda wheel.
        set(_thor_python_release_wheel_bundle ON)
        set(THOR_BUILD_PYTHON ON CACHE BOOL "Build Python bindings" FORCE)
    elseif (THOR_PYTHON_WHEEL_ARTIFACT STREQUAL "thor-cuda-kernels-sm89")
        set(_thor_python_kernel_wheel_sm "89")
        set(THOR_BUILD_PYTHON OFF CACHE BOOL "Build Python bindings" FORCE)
    elseif (THOR_PYTHON_WHEEL_ARTIFACT STREQUAL "thor-cuda-kernels-sm120")
        set(_thor_python_kernel_wheel_sm "120")
        set(THOR_BUILD_PYTHON OFF CACHE BOOL "Build Python bindings" FORCE)
    else ()
        message(FATAL_ERROR
                "Invalid THOR_PYTHON_WHEEL_ARTIFACT='${THOR_PYTHON_WHEEL_ARTIFACT}'. "
                "Use thor-cuda, thor-cuda-kernels-sm89, or thor-cuda-kernels-sm120.")
    endif ()
elseif (NOT THOR_PYTHON_WHEEL_ARTIFACT STREQUAL "")
    message(FATAL_ERROR
            "THOR_PYTHON_WHEEL_ARTIFACT is only valid for scikit-build wheel builds. "
            "Leave it empty for ordinary source-tree CMake builds.")
endif ()

# ============================================================
# CUDA compiler bootstrap
# ============================================================
# CUDA 13.x no longer supports some older default probe architectures, and
# CMake's automatic architecture detection can fail before Thor's normal
# configuration code runs. Architecture defaults therefore have to be chosen
# before project() enables CUDA. Establish the single-config default build type
# here as well so an otherwise-unspecified build gets the Release architecture
# policy rather than accidentally taking the Debug/development policy.
set(THOR_MIN_CUDA_TOOLKIT_VERSION 13.3)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif ()

set(_thor_cuda_architectures_was_explicit OFF)
if (DEFINED THOR_CUDA_ARCHITECTURES AND NOT "${THOR_CUDA_ARCHITECTURES}" STREQUAL "")
    set(_thor_cuda_architectures_was_explicit ON)
endif ()

set(_thor_cmake_cuda_architectures_was_explicit OFF)
if (DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(_thor_cmake_cuda_architectures_was_explicit ON)
endif ()

string(TOUPPER "${CMAKE_BUILD_TYPE}" _thor_build_type_upper)
if (_thor_build_type_upper MATCHES "^(RELEASE|RELWITHDEBINFO|MINSIZEREL)$")
    set(_thor_default_cuda_architectures "120")
    set(_thor_default_cuda_architectures_description "sm_89 for NVIDIA L4/Ada and sm_120 for RTX 50-series / Blackwell")
else ()
    set(_thor_default_cuda_architectures "120")
    set(_thor_default_cuda_architectures_description "sm_120 for RTX 50-series / Blackwell")
endif ()

if (NOT _thor_python_kernel_wheel_sm STREQUAL "")
    # A kernel wheel's distribution identity is also its architecture contract.
    # Do not permit a stale cache entry or caller override to produce a wheel
    # whose filename/package name claims one SM while libThor.so contains another.
    if (_thor_cuda_architectures_was_explicit
            AND NOT "${THOR_CUDA_ARCHITECTURES}" STREQUAL "${_thor_python_kernel_wheel_sm}")
        message(FATAL_ERROR
                "${THOR_PYTHON_WHEEL_ARTIFACT} requires THOR_CUDA_ARCHITECTURES=${_thor_python_kernel_wheel_sm}, "
                "but the caller explicitly requested '${THOR_CUDA_ARCHITECTURES}'.")
    endif ()
    if (_thor_cmake_cuda_architectures_was_explicit
            AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "${_thor_python_kernel_wheel_sm}")
        message(FATAL_ERROR
                "${THOR_PYTHON_WHEEL_ARTIFACT} requires CMAKE_CUDA_ARCHITECTURES=${_thor_python_kernel_wheel_sm}, "
                "but the caller explicitly requested '${CMAKE_CUDA_ARCHITECTURES}'.")
    endif ()

    set(
            THOR_CUDA_ARCHITECTURES
            "${_thor_python_kernel_wheel_sm}"
            CACHE STRING
            "CUDA architectures for Thor AOT CUDA compilation."
            FORCE
    )
    set(CMAKE_CUDA_ARCHITECTURES "${_thor_python_kernel_wheel_sm}" CACHE STRING "CUDA architectures" FORCE)
    set(_thor_cuda_architecture_policy "${THOR_PYTHON_WHEEL_ARTIFACT} wheel artifact")
else ()
    set(
            THOR_CUDA_ARCHITECTURES
            "${_thor_default_cuda_architectures}"
            CACHE STRING
            "CUDA architectures for Thor AOT CUDA compilation. Defaults to ${_thor_default_cuda_architectures_description} for this build type."
    )

    if (NOT _thor_cmake_cuda_architectures_was_explicit)
        set(CMAKE_CUDA_ARCHITECTURES "${THOR_CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures" FORCE)
    endif ()

    if (_thor_cmake_cuda_architectures_was_explicit)
        set(_thor_cuda_architecture_policy "CMAKE_CUDA_ARCHITECTURES override")
    elseif (_thor_cuda_architectures_was_explicit)
        set(_thor_cuda_architecture_policy "THOR_CUDA_ARCHITECTURES override")
    else ()
        set(_thor_cuda_architecture_policy "${CMAKE_BUILD_TYPE} build-type default")
    endif ()
endif ()

set_property(
        CACHE THOR_CUDA_ARCHITECTURES
        PROPERTY STRINGS
        89
        120
        "89;120"
)

# Do not require /usr/local/cuda to be a valid symlink. Prefer an explicitly
# requested compiler, then CUDA_HOME/CUDA_PATH, then the install path of the
# Python stack's CUDA family (for example /usr/local/cuda-13.5), then
# /usr/local/cuda-13 and /usr/local/cuda, and finally PATH. Setting this before project() avoids CMake
# caching a stale /usr/local/cuda/bin/nvcc path.
if (NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
    set(_thor_nvcc_hints "")
    if (DEFINED ENV{CUDA_HOME} AND NOT "$ENV{CUDA_HOME}" STREQUAL "")
        list(APPEND _thor_nvcc_hints "$ENV{CUDA_HOME}/bin")
    endif ()
    if (DEFINED ENV{CUDA_PATH} AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
        list(APPEND _thor_nvcc_hints "$ENV{CUDA_PATH}/bin")
    endif ()
    if (THOR_CUDA_STACK STREQUAL "python")
        list(APPEND _thor_nvcc_hints "/usr/local/cuda-${THOR_PYTHON_CUDA_VERSION}/bin")
    endif ()
    list(APPEND _thor_nvcc_hints
            "/usr/local/cuda-13/bin"
            "/usr/local/cuda/bin"
    )

    find_program(_thor_detected_nvcc
            NAMES nvcc
            HINTS ${_thor_nvcc_hints}
            NO_DEFAULT_PATH
    )
    if (NOT _thor_detected_nvcc)
        find_program(_thor_detected_nvcc NAMES nvcc)
    endif ()
    if (_thor_detected_nvcc)
        set(CMAKE_CUDA_COMPILER "${_thor_detected_nvcc}" CACHE FILEPATH "CUDA compiler for Thor" FORCE)
    endif ()
endif ()

set(_thor_cuda_compiler_for_root "")
if (DEFINED CMAKE_CUDA_COMPILER AND CMAKE_CUDA_COMPILER)
    set(_thor_cuda_compiler_for_root "${CMAKE_CUDA_COMPILER}")
elseif (DEFINED ENV{CUDACXX} AND NOT "$ENV{CUDACXX}" STREQUAL "")
    set(_thor_cuda_compiler_for_root "$ENV{CUDACXX}")
endif ()

if (_thor_cuda_compiler_for_root)
    get_filename_component(_thor_cuda_bin_dir "${_thor_cuda_compiler_for_root}" DIRECTORY)
    get_filename_component(_thor_cuda_root_dir "${_thor_cuda_bin_dir}" DIRECTORY)
    if (EXISTS "${_thor_cuda_root_dir}/include/cuda.h")
        if (NOT DEFINED CUDAToolkit_ROOT OR "${CUDAToolkit_ROOT}" STREQUAL "")
            set(CUDAToolkit_ROOT "${_thor_cuda_root_dir}" CACHE PATH "CUDA Toolkit root for Thor" FORCE)
        endif ()
        if (NOT DEFINED CUDA_TOOLKIT_ROOT_DIR OR "${CUDA_TOOLKIT_ROOT_DIR}" STREQUAL "")
            set(CUDA_TOOLKIT_ROOT_DIR "${_thor_cuda_root_dir}" CACHE PATH "CUDA Toolkit root for legacy CMake find modules" FORCE)
        endif ()
    endif ()
endif ()

# Read THOR_VERSION from ThorVersion.h.in
file(READ "${CMAKE_SOURCE_DIR}/ThorVersion.h.in" _thor_version_header)

# 1) Full version string, e.g. "0.1.1.dev0"
string(
        REGEX MATCH
        "#define[ \t]+THOR_VERSION[ \t]+\"([^\"]*)\""
        _thor_version_match
        "${_thor_version_header}"
)

if (NOT _thor_version_match)
    message(FATAL_ERROR "Could not find THOR_VERSION in ThorVersion.h.in")
endif ()

set(THOR_VERSION_FULL "${CMAKE_MATCH_1}")  # e.g. "0.1.1.dev0"

# 2) Numeric prefix for CMake project version, e.g. "0.1.1"
string(
        REGEX MATCH
        "^[0-9]+(\\.[0-9]+)*"
        _thor_version_numeric_match
        "${THOR_VERSION_FULL}"
)

if (NOT _thor_version_numeric_match)
    message(FATAL_ERROR "THOR_VERSION must start with numeric semver, got ${THOR_VERSION_FULL}")
endif ()

set(THOR_VERSION_NUMERIC "${CMAKE_MATCH_0}")  # "0.1.1"

# 3) Use numeric for CMake's project version
project(Thor VERSION ${THOR_VERSION_NUMERIC} LANGUAGES C CXX CUDA)

# NVIDIA's CUDA C++23 support requires a sufficiently new host compiler. Fail
# during configuration rather than allowing nvcc to ignore --std=c++23 and
# later report misleading syntax errors from CUDA translation units.
function(thor_require_cxx23_host_compiler compiler_role compiler_id compiler_version compiler_path)
    if (compiler_id STREQUAL "GNU" AND compiler_version VERSION_LESS 14.0)
        message(FATAL_ERROR
                "Thor requires GCC 14+ for ${compiler_role} C++23 compilation, but found "
                "GNU ${compiler_version} at ${compiler_path}. Install gcc-14/g++-14 or pass "
                "-DCMAKE_CXX_COMPILER=/path/to/g++-14 and "
                "-DCMAKE_CUDA_HOST_COMPILER=/path/to/g++-14.")
    elseif (compiler_id MATCHES "^(Clang|AppleClang)$" AND compiler_version VERSION_LESS 18.0)
        message(FATAL_ERROR
                "Thor requires Clang 18+ for ${compiler_role} C++23 compilation, but found "
                "${compiler_id} ${compiler_version} at ${compiler_path}.")
    elseif (compiler_id STREQUAL "NVHPC" AND compiler_version VERSION_LESS 24.3)
        message(FATAL_ERROR
                "Thor requires NVHPC 24.3+ for ${compiler_role} C++23 compilation, but found "
                "NVHPC ${compiler_version} at ${compiler_path}.")
    endif ()
endfunction()

if (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    thor_require_cxx23_host_compiler(
            "CUDA host"
            "${CMAKE_CUDA_HOST_COMPILER_ID}"
            "${CMAKE_CUDA_HOST_COMPILER_VERSION}"
            "${CMAKE_CUDA_HOST_COMPILER}"
    )
endif ()

message(STATUS "Thor: host C compiler = ${CMAKE_C_COMPILER}")
message(STATUS "Thor: host C++ compiler = ${CMAKE_CXX_COMPILER} (${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})")
message(STATUS "Thor: CUDA host compiler = ${CMAKE_CUDA_HOST_COMPILER} (${CMAKE_CUDA_HOST_COMPILER_ID} ${CMAKE_CUDA_HOST_COMPILER_VERSION})")


# ============================================================
# Thor Python selection
# ============================================================
if (_thor_selected_python)
    set(Python_EXECUTABLE "${_thor_selected_python}" CACHE FILEPATH "Python executable for Thor bindings" FORCE)
    set(Python3_EXECUTABLE "${_thor_selected_python}" CACHE FILEPATH "Python3 executable for Thor/dependency CMake" FORCE)

    get_filename_component(_thor_python_prefix "${_thor_selected_python}" DIRECTORY)
    get_filename_component(_thor_python_prefix "${_thor_python_prefix}" DIRECTORY)

    set(Python_ROOT_DIR "${_thor_python_prefix}" CACHE PATH "Python root for Thor bindings" FORCE)
    set(Python3_ROOT_DIR "${_thor_python_prefix}" CACHE PATH "Python3 root for Thor/dependency CMake" FORCE)

    message(STATUS "Thor: selected Python = ${_thor_selected_python}")
endif ()

set(CMAKE_CXX_COMPILER_LAUNCHER ccache)
set(CMAKE_CUDA_COMPILER_LAUNCHER ccache)

# ============================================================
# CUDA / CompileIQ settings
# ============================================================
set(THOR_CUDA_CXX_STANDARD 23 CACHE STRING "C++ dialect used for CUDA translation units and NVRTC generated kernels")
set_property(CACHE THOR_CUDA_CXX_STANDARD PROPERTY STRINGS 23)

set(
        THOR_CUDA_COMPILEIQ_ACF
        ""
        CACHE FILEPATH
        "Optional NVIDIA CompileIQ Advanced Controls File (.acf) passed to nvcc/ptxas via --apply-controls for Thor AOT CUDA sources."
)

if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS THOR_MIN_CUDA_TOOLKIT_VERSION)
    message(FATAL_ERROR
            "Thor requires CUDA ${THOR_MIN_CUDA_TOOLKIT_VERSION}+ for C++23 CUDA, NVRTC bundled headers, and CompileIQ ACF support. "
            "Detected CUDA compiler ${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}.")
endif ()

# CMake 3.28 through 3.31 recognize CUDA_STANDARD 23 as a valid standard, but
# their NVIDIA compiler table stops at CUDA C++20. This is independent of the
# nvcc host compiler: GCC 14 makes nvcc accept --std=c++23, while this
# conditional mapping makes affected CMake versions emit the flag. Keep the
# mapping until the active CMake version supplies it itself.
if (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    if (NOT DEFINED CMAKE_CUDA23_STANDARD_COMPILE_OPTION)
        set(CMAKE_CUDA23_STANDARD_COMPILE_OPTION "-std=c++23")
    endif ()
    if (NOT DEFINED CMAKE_CUDA23_EXTENSION_COMPILE_OPTION)
        set(CMAKE_CUDA23_EXTENSION_COMPILE_OPTION "-std=c++23")
    endif ()
    if (NOT DEFINED CMAKE_CUDA_STANDARD_LATEST OR CMAKE_CUDA_STANDARD_LATEST LESS 23)
        set(CMAKE_CUDA_STANDARD_LATEST 23)
    endif ()
endif ()

if (THOR_CUDA_STACK STREQUAL "python")
    string(REPLACE "." ";" _thor_python_cuda_version_parts "${THOR_PYTHON_CUDA_VERSION}")
    list(GET _thor_python_cuda_version_parts 0 _thor_python_cuda_major)
    list(GET _thor_python_cuda_version_parts 1 _thor_python_cuda_minor)
    math(EXPR _thor_python_cuda_next_minor "${_thor_python_cuda_minor} + 1")
    set(_thor_python_cuda_next_version "${_thor_python_cuda_major}.${_thor_python_cuda_next_minor}")

    set(_thor_cuda_compiler_family_mismatch OFF)
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS THOR_PYTHON_CUDA_VERSION)
        set(_thor_cuda_compiler_family_mismatch ON)
    elseif (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL _thor_python_cuda_next_version)
        set(_thor_cuda_compiler_family_mismatch ON)
    endif ()

    if (_thor_cuda_compiler_family_mismatch)
        message(FATAL_ERROR
                "THOR_CUDA_STACK=python requires host nvcc to be from the same CUDA family as the Python wheel runtime. "
                "Python stack is ${THOR_PYTHON_CUDA_STACK_NAME} (${THOR_PYTHON_CUDA_VERSION}.x), "
                "but nvcc is ${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}. "
                "Install/use a matching host nvcc or pass -DTHOR_CUDA_STACK=host to opt out.")
    endif ()
endif ()

message(STATUS "Thor: CUDA compiler = ${CMAKE_CUDA_COMPILER}")
message(STATUS "Thor: CUDA compiler version = ${CMAKE_CUDA_COMPILER_VERSION}")
if (DEFINED SKBUILD_PROJECT_NAME)
    message(STATUS "Thor: Python wheel artifact = ${THOR_PYTHON_WHEEL_ARTIFACT}")
    if (_thor_python_release_wheel_bundle)
        message(STATUS "Thor: release-wheel native graph = shared host objects + sm89 + sm120")
    endif ()
endif ()
message(STATUS "Thor: CUDA architecture policy = ${_thor_cuda_architecture_policy}")
message(STATUS "Thor: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
if (THOR_CUDA_STACK STREQUAL "python")
    message(STATUS "Thor: CUDA user-space stack = ${THOR_PYTHON_CUDA_STACK_NAME} from ${_thor_selected_python}")
else ()
    message(STATUS "Thor: CUDA user-space stack = host CUDA toolkit")
endif ()

# ============================================================
# Global settings
# ============================================================
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Thor does not use C++ modules.  With newer CMake releases and GCC 14,
# automatic module dependency scanning can inject -fmodules-ts and
# P1689 dependency flags into ordinary non-module translation units, which is
# fragile under the manylinux/ccache toolchain and can fail before the real
# build starts.  Keep module scanning disabled unless Thor intentionally adopts
# C++ modules.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")

set(CMAKE_CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD})
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS ON)
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE}")

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# ============================================================
# Fast / multi-threaded linker selection
# ============================================================
set(THOR_LINKER "default" CACHE STRING "Linker to use: default, auto, mold, lld, gold, bfd")
set_property(CACHE THOR_LINKER PROPERTY STRINGS auto default mold lld gold bfd)

set(
        THOR_LINKER_THREADS
        ""
        CACHE STRING
        "Explicit linker thread count. Empty means use the selected linker's maximum/default thread count; for lld this uses all available hardware threads."
)

set(_thor_selected_linker "")
set(_thor_selected_linker_dir "")
set(_thor_selected_linker_path "")

# GCC's -fuse-ld=<name> does not run a binary named <name>; it looks for
# linker-driver names such as ld.mold or ld.lld.  Some installs provide only
# mold/lld, so create a private build-tree symlink with the name GCC expects.
function(_thor_prepare_fuse_linker linker_name linker_driver_name result_var)
    set(_prepared_path "")
    set(_prepared_dir "")

    find_program(_driver_path NAMES "${linker_driver_name}" NO_CACHE)
    if (_driver_path)
        get_filename_component(_prepared_dir "${_driver_path}" DIRECTORY)
        set(_prepared_path "${_driver_path}")
    else ()
        find_program(_plain_path NAMES "${linker_name}" NO_CACHE)
        if (_plain_path)
            set(_prepared_dir "${CMAKE_BINARY_DIR}/thor-linker-bin")
            set(_prepared_path "${_prepared_dir}/${linker_driver_name}")
            file(MAKE_DIRECTORY "${_prepared_dir}")
            file(REMOVE "${_prepared_path}")
            execute_process(
                    COMMAND "${CMAKE_COMMAND}" -E create_symlink "${_plain_path}" "${_prepared_path}"
                    RESULT_VARIABLE _symlink_result
            )
            if (NOT _symlink_result EQUAL 0)
                set(_prepared_path "")
                set(_prepared_dir "")
            endif ()
        endif ()
    endif ()

    set(${result_var} "${_prepared_path}" PARENT_SCOPE)
    set(${result_var}_DIR "${_prepared_dir}" PARENT_SCOPE)
endfunction()

if (THOR_LINKER STREQUAL "default" OR THOR_LINKER STREQUAL "")
    # Preserve the compiler driver's original behavior. Do not add -fuse-ld,
    # do not add -B, and do not try to force ld.bfd/gold/lld/mold.
    message(STATUS "Thor: using compiler default linker")
elseif (THOR_LINKER STREQUAL "auto")
    # Fast-linker auto mode is opt-in. Prefer mold, then lld, then gold;
    # if none are available, leave the compiler default linker unchanged.
    _thor_prepare_fuse_linker("mold" "ld.mold" _thor_mold_path)
    if (_thor_mold_path)
        set(_thor_selected_linker "mold")
        set(_thor_selected_linker_path "${_thor_mold_path}")
        set(_thor_selected_linker_dir "${_thor_mold_path_DIR}")
    else ()
        _thor_prepare_fuse_linker("lld" "ld.lld" _thor_lld_path)
        if (_thor_lld_path)
            set(_thor_selected_linker "lld")
            set(_thor_selected_linker_path "${_thor_lld_path}")
            set(_thor_selected_linker_dir "${_thor_lld_path_DIR}")
        else ()
            find_program(_thor_ld_gold NAMES ld.gold NO_CACHE)
            if (_thor_ld_gold)
                get_filename_component(_thor_selected_linker_dir "${_thor_ld_gold}" DIRECTORY)
                set(_thor_selected_linker "gold")
                set(_thor_selected_linker_path "${_thor_ld_gold}")
            else ()
                message(STATUS "Thor: no mold/lld/gold found; using compiler default linker")
            endif ()
        endif ()
    endif ()
elseif (THOR_LINKER STREQUAL "mold")
    _thor_prepare_fuse_linker("mold" "ld.mold" _thor_mold_path)
    if (NOT _thor_mold_path)
        message(FATAL_ERROR
                "THOR_LINKER=mold was requested, but neither ld.mold nor mold was found.\n"
                "Install mold, or configure with -DTHOR_LINKER=lld/default.")
    endif ()
    set(_thor_selected_linker "mold")
    set(_thor_selected_linker_path "${_thor_mold_path}")
    set(_thor_selected_linker_dir "${_thor_mold_path_DIR}")
elseif (THOR_LINKER STREQUAL "lld")
    _thor_prepare_fuse_linker("lld" "ld.lld" _thor_lld_path)
    if (NOT _thor_lld_path)
        message(FATAL_ERROR
                "THOR_LINKER=lld was requested, but neither ld.lld nor lld was found.\n"
                "Install lld, or configure with -DTHOR_LINKER=mold/default.")
    endif ()
    set(_thor_selected_linker "lld")
    set(_thor_selected_linker_path "${_thor_lld_path}")
    set(_thor_selected_linker_dir "${_thor_lld_path_DIR}")
elseif (THOR_LINKER STREQUAL "gold")
    find_program(_thor_ld_gold NAMES ld.gold NO_CACHE)
    if (NOT _thor_ld_gold)
        message(FATAL_ERROR "THOR_LINKER=gold was requested, but ld.gold was not found.")
    endif ()
    get_filename_component(_thor_selected_linker_dir "${_thor_ld_gold}" DIRECTORY)
    set(_thor_selected_linker "gold")
    set(_thor_selected_linker_path "${_thor_ld_gold}")
elseif (THOR_LINKER STREQUAL "bfd")
    find_program(_thor_ld_bfd NAMES ld.bfd NO_CACHE)
    if (_thor_ld_bfd)
        get_filename_component(_thor_selected_linker_dir "${_thor_ld_bfd}" DIRECTORY)
        set(_thor_selected_linker_path "${_thor_ld_bfd}")
    endif ()
    set(_thor_selected_linker "bfd")
else ()
    message(FATAL_ERROR "Invalid THOR_LINKER='${THOR_LINKER}'. Use auto, default, mold, lld, gold, or bfd.")
endif ()

if (_thor_selected_linker)
    if (_thor_selected_linker_path)
        message(STATUS "Thor: selected linker = ${_thor_selected_linker} (${_thor_selected_linker_path})")
    else ()
        message(STATUS "Thor: selected linker = ${_thor_selected_linker}")
    endif ()
endif ()

function(thor_apply_linker_settings target_name)
    if (NOT TARGET ${target_name})
        return()
    endif ()

    if (_thor_selected_linker)
        if (_thor_selected_linker_dir)
            # Help GCC find ld.mold/ld.lld/ld.gold even when it is not in GCC's
            # built-in linker search directory.
            target_link_options(${target_name} PRIVATE
                    "-B${_thor_selected_linker_dir}/"
            )
        endif ()

        target_link_options(${target_name} PRIVATE
                "-fuse-ld=${_thor_selected_linker}"
        )
    endif ()

    if (_thor_selected_linker STREQUAL "mold")
        if (THOR_LINKER_THREADS)
            target_link_options(${target_name} PRIVATE
                    "LINKER:--thread-count=${THOR_LINKER_THREADS}"
            )
        endif ()
    elseif (_thor_selected_linker STREQUAL "lld")
        # ld.lld uses all available hardware threads by default.  Do not pass
        # --threads=0 for "max" parallelism: lld expects a positive integer.
        # Leave THOR_LINKER_THREADS empty for the default/max behavior, or set
        # it to a positive integer to cap linker CPU usage.
        if (THOR_LINKER_THREADS)
            target_link_options(${target_name} PRIVATE
                    "LINKER:--threads=${THOR_LINKER_THREADS}"
            )
        endif ()
    elseif (_thor_selected_linker STREQUAL "gold")
        target_link_options(${target_name} PRIVATE
                "LINKER:--threads"
        )
        if (THOR_LINKER_THREADS)
            target_link_options(${target_name} PRIVATE
                    "LINKER:--thread-count=${THOR_LINKER_THREADS}"
            )
        endif ()
    elseif (_thor_selected_linker STREQUAL "bfd" AND THOR_LINKER_THREADS)
        message(WARNING
                "Thor: ld.bfd does not provide a general multi-threaded link option; "
                "THOR_LINKER_THREADS will be ignored."
        )
    endif ()
endfunction()

# ============================================================
# Release-only link-time optimization
# ============================================================
# Host C++ LTO is handled through CMake's IPO support so CMake can pick the
# correct compiler/linker flags for the active C++ toolchain. Keep this
# target-scoped rather than setting CMAKE_INTERPROCEDURAL_OPTIMIZATION globally
# so third-party FetchContent targets are not accidentally changed.
set(_thor_release_lto_configured FALSE)
if (CMAKE_CONFIGURATION_TYPES)
    set(_thor_release_lto_configured TRUE)
elseif (CMAKE_BUILD_TYPE STREQUAL "Release")
    set(_thor_release_lto_configured TRUE)
endif ()

if (_thor_release_lto_configured)
    include(CheckIPOSupported)
    check_ipo_supported(
            RESULT _thor_cxx_ipo_supported
            OUTPUT _thor_cxx_ipo_check_output
            LANGUAGES CXX
    )
    if (NOT _thor_cxx_ipo_supported)
        message(FATAL_ERROR
                "Thor Release builds require C++ IPO/LTO, but CMake reported that it is not supported by the current toolchain/linker:\n"
                "${_thor_cxx_ipo_check_output}")
    endif ()
endif ()

function(thor_enable_release_host_lto target_name)
    if (NOT TARGET ${target_name})
        return()
    endif ()

    # Release-only host-side C++ LTO. Debug and RelWithDebInfo remain unchanged.
    set_property(TARGET ${target_name} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endfunction()

function(thor_enable_release_no_semantic_interposition target_name)
    if (NOT TARGET ${target_name})
        return()
    endif ()

    # Release-only host-code optimization for ELF shared-library builds.  This
    # lets the compiler assume definitions within the current linkage unit are
    # not semantically replaced by another DSO definition at runtime.  Apply it
    # to C++ translation units directly and to CUDA translation units through
    # nvcc's host-compiler forwarding path.
    target_compile_options(${target_name} PRIVATE
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-fno-semantic-interposition>
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xcompiler=-fno-semantic-interposition>
    )

    # With IPO/LTO, keep the option visible to the host link/LTO step too.
    # HOST_LINK prevents the flag from being added to CUDA device-link commands.
    target_link_options(${target_name} PRIVATE
            $<$<CONFIG:Release>:$<HOST_LINK:-fno-semantic-interposition>>
    )
endfunction()

function(thor_enable_release_cuda_device_lto target_name)
    if (NOT TARGET ${target_name})
        return()
    endif ()

    # nvcc device LTO requires relocatable device code plus a device-link step.
    # CUDA_SEPARABLE_COMPILATION is target-wide in CMake, so for normal
    # single-config builds this is enabled only when the configured build type is
    # Release. Multi-config generators need the device-link path available for
    # the Release configuration, but the actual -dlto flags below are still
    # Release-only.
    if (CMAKE_CONFIGURATION_TYPES OR CMAKE_BUILD_TYPE STREQUAL "Release")
        set_property(TARGET ${target_name} PROPERTY CUDA_SEPARABLE_COMPILATION ON)
        set_property(TARGET ${target_name} PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif ()

    # CMake's INTERPROCEDURAL_OPTIMIZATION_RELEASE property owns the CUDA
    # device-LTO flags for this target.  In Release it emits both the
    # compile-side lto_<arch> code objects and the matching device-link -dlto.
    # Do not add another -dlto here: doing so duplicates the option on nvcc's
    # device-link command line.  Keep only Thor's nvlink parallelism controls.
    target_link_options(${target_name} PRIVATE
            "$<DEVICE_LINK:--threads=0>"
            "$<DEVICE_LINK:--split-compile=0>"
    )
endfunction()

function(thor_require_openmp_cxx)
    if (TARGET OpenMP::OpenMP_CXX)
        return()
    endif ()

    find_package(OpenMP QUIET COMPONENTS CXX)
    if (OpenMP_CXX_FOUND AND TARGET OpenMP::OpenMP_CXX)
        message(STATUS "Thor: OpenMP CXX = CMake OpenMP::OpenMP_CXX")
        return()
    endif ()

    # The PyPI manylinux CUDA build uses GCC through ccache wrappers.  Some
    # CMake/OpenMP combinations fail to infer OpenMP_CXX_LIB_NAMES even though
    # the GNU compiler driver can compile and link OpenMP correctly with
    # -fopenmp.  Do not run a second CMake probe here: the manylinux Dockerfile
    # already performs an explicit g++ -fopenmp smoke test, and CMake's
    # try_compile path can fail for the same introspection reasons as
    # FindOpenMP.  For GNU, make the compiler-driver contract explicit.
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        add_library(OpenMP::OpenMP_CXX INTERFACE IMPORTED)
        set_target_properties(OpenMP::OpenMP_CXX PROPERTIES
                INTERFACE_COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-fopenmp>"
                INTERFACE_LINK_OPTIONS "$<HOST_LINK:-fopenmp>"
        )
        message(STATUS "Thor: OpenMP CXX = explicit GNU -fopenmp")
        return()
    endif ()

    message(FATAL_ERROR
            "Thor requires C++ OpenMP, but CMake could not find OpenMP::OpenMP_CXX and the compiler is not GNU. "
            "For the manylinux CUDA image, the Dockerfile validates GNU OpenMP with `g++ -fopenmp` before wheel builds run; "
            "on AlmaLinux 8 the GNU OpenMP runtime is provided by the libgomp package.")
endfunction()

# ============================================================
# Automatic Git versioning
# ============================================================
set(
        THOR_GIT_VERSION_MODE
        "auto"
        CACHE STRING
        "Git version mode: auto embeds git describe output; unknown always embeds 'unknown' and does not track .git files."
)
set_property(CACHE THOR_GIT_VERSION_MODE PROPERTY STRINGS auto unknown)

if (THOR_GIT_VERSION_MODE STREQUAL "unknown")
    set(GIT_VERSION "unknown")
elseif (THOR_GIT_VERSION_MODE STREQUAL "auto")
    set(_thor_git_describe_result 1)
    find_package(Git QUIET)
    if (Git_FOUND)
        execute_process(
                COMMAND ${GIT_EXECUTABLE} describe --always --dirty --tags
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                OUTPUT_VARIABLE GIT_VERSION
                RESULT_VARIABLE _thor_git_describe_result
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE
        )
    endif ()

    if (NOT Git_FOUND OR NOT _thor_git_describe_result EQUAL 0 OR GIT_VERSION STREQUAL "")
        set(GIT_VERSION "unknown")
    endif ()

    if (EXISTS "${CMAKE_SOURCE_DIR}/.git/HEAD")
        # Reconfigure only when embedding a real git version. Development builds
        # can use -DTHOR_GIT_VERSION_MODE=unknown to keep generated/ThorVersion.h
        # stable across commits, pushes, dirty-state changes, and index updates.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                "${CMAKE_SOURCE_DIR}/.git/HEAD"
                "${CMAKE_SOURCE_DIR}/.git/index"
                "${CMAKE_SOURCE_DIR}/.git/packed-refs"
        )

        file(READ "${CMAKE_SOURCE_DIR}/.git/HEAD" _git_head LIMIT 200)
        if (_git_head MATCHES "^ref: (.+)$")
            set(_git_ref "${CMAKE_SOURCE_DIR}/.git/${CMAKE_MATCH_1}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_git_ref}")
        endif ()
    endif ()
else ()
    message(FATAL_ERROR "Invalid THOR_GIT_VERSION_MODE='${THOR_GIT_VERSION_MODE}'. Use auto or unknown.")
endif ()

message(STATUS "Git version (${THOR_GIT_VERSION_MODE}): ${GIT_VERSION}")

configure_file(
        ${CMAKE_SOURCE_DIR}/ThorVersion.h.in
        ${CMAKE_BINARY_DIR}/generated/ThorVersion.h
        @ONLY
)

# ============================================================
# Source files
# ============================================================
file(GLOB_RECURSE THOR_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/Utilities/**/*.cpp"
        "${CMAKE_SOURCE_DIR}/Utilities/**/*.cu"
        "${CMAKE_SOURCE_DIR}/DeepLearning/**/*.cpp"
        "${CMAKE_SOURCE_DIR}/DeepLearning/**/*.cu"
        #        "${CMAKE_SOURCE_DIR}/Demos/**/*.cpp"
        #        "${CMAKE_SOURCE_DIR}/Demos/**/*.cu"
)

# A header's text embedded in the library for NVRTC: generated/<generated>.cpp defines <namespace>::kHeaderSource,
# declared in <source_header>, and EquationCompiler::compileToLtoIr hands it to every JIT program. JIT kernels include
# the same text as the compiled ones. Reconfigures when the header changes.
function(thor_embed_jit_header header source_header namespace generated)
    set(_path "${CMAKE_SOURCE_DIR}/${header}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
    file(READ "${_path}" THOR_JIT_HEADER_TEXT)
    if (THOR_JIT_HEADER_TEXT MATCHES "\\)THOR_JIT_HEADER\"")
        message(FATAL_ERROR "${header} contains the raw-string delimiter used to embed it.")
    endif ()
    file(CONFIGURE
            OUTPUT "${CMAKE_BINARY_DIR}/generated/${generated}.cpp"
            CONTENT "// Generated by CMake from ${header}: its text, for NVRTC. Do not edit.\n#include \"${CMAKE_SOURCE_DIR}/${source_header}\"\n\nnamespace ${namespace} {\n\nconst char kHeaderSource[] = R\"THOR_JIT_HEADER(@THOR_JIT_HEADER_TEXT@)THOR_JIT_HEADER\";\n\n}  // namespace ${namespace}\n"
            @ONLY
    )
    set(THOR_SOURCES ${THOR_SOURCES} "${CMAKE_BINARY_DIR}/generated/${generated}.cpp" PARENT_SCOPE)
endfunction()

# Rounding.h (Utilities/Common/RoundingSource.h): the rounding rules, "thor/Rounding.h" in JIT kernels.
thor_embed_jit_header(Utilities/Common/Rounding.h Utilities/Common/RoundingSource.h thor::rounding ThorRoundingHeaderSource)
# DeviceMath.h (Utilities/Common/DeviceMathSource.h): Thor's device math functions, "thor/Math.h" in JIT kernels.
thor_embed_jit_header(Utilities/Common/DeviceMath.h Utilities/Common/DeviceMathSource.h thor::math ThorDeviceMathHeaderSource)
# LayerNormForwardKernels.cuh: the row norms' forward kernels, annotated for the kernel stitcher
# (Utilities/Expression/AnnotatedKernels.h). LayerNormForward.cpp takes them out of the text.
thor_embed_jit_header(Utilities/TensorOperations/DeepLearning/LayerNormForwardKernels.cuh
        Utilities/TensorOperations/DeepLearning/LayerNormForwardText.h thor::normforward ThorLayerNormForwardKernels)
# PackedLayerNormBackwardKernels.cuh: their backward kernels, which PackedLayerNormBackwardKernel.cpp takes the same way.
thor_embed_jit_header(Utilities/Expression/PackedLayerNormBackwardKernels.cuh
        Utilities/Expression/PackedLayerNormBackwardText.h thor::normbackward ThorNormBackwardKernels)
# ChannelSlots.cuh: a channels-last tensor's slots, the text in front of the pooling and the upsampling kernels' text
# (ChannelSlotKernels.cpp).
thor_embed_jit_header(Utilities/TensorOperations/DeepLearning/ChannelSlots.cuh
        Utilities/TensorOperations/DeepLearning/ChannelSlotsText.h thor::channelslots ThorChannelSlots)
# UpsamplingKernels.cuh: nearest upsampling at ranks 1 to 3, forward and backward. UpsamplingKernels.cpp takes them.
thor_embed_jit_header(Utilities/TensorOperations/DeepLearning/UpsamplingKernels.cuh
        Utilities/TensorOperations/DeepLearning/UpsamplingKernelsText.h thor::upsampling ThorUpsamplingKernels)
# PoolingKernels.cuh: max and average pooling at ranks 1 to 3, forward and backward. PoolingKernels.cpp takes them out of
# the text.
thor_embed_jit_header(Utilities/TensorOperations/DeepLearning/PoolingKernels.cuh
        Utilities/TensorOperations/DeepLearning/PoolingKernelsText.h thor::pooling ThorPoolingKernels)
# BatchNormKernels.cuh: the batch, instance and group normalization kernels, which BatchNormKernels.cpp and
# Utilities/Expression/BatchNormEpilogueKernels.cpp (those with an activation) take the same way.
thor_embed_jit_header(Utilities/TensorOperations/DeepLearning/BatchNormKernels.cuh
        Utilities/TensorOperations/DeepLearning/BatchNormKernelsText.h thor::batchnorm ThorBatchNormKernels)
# KRValueKernels.cuh: the R / KR reducers' value kernels. The library compiles them too (KR.cu); FusableKRSum.cpp takes
# them out of the text where what makes a reduction's input is fused into it.
thor_embed_jit_header(Utilities/TensorOperations/Reduction/Kernels/KRValueKernels.cuh
        Utilities/TensorOperations/Reduction/Kernels/KRValueText.h thor::krvalue ThorKRValueKernels)
# JoinedReductionKernels.cuh: several separate runs of reduced axes in one pass. JoinedReduction.cpp takes its kernel.
thor_embed_jit_header(Utilities/TensorOperations/Reduction/Kernels/JoinedReductionKernels.cuh
        Utilities/TensorOperations/Reduction/Kernels/JoinedReductionText.h thor::joinedreduction ThorJoinedReductionKernels)

# cuDNN frontend specializes nlohmann::adl_serializer<float> (floats as hex strings). A source that includes it compiles
# nlohmann in its own ABI namespace, so its nlohmann symbols cannot replace the rest of Thor's at link time (see
# Utilities/Common/CudnnFrontendInclude.h). Every source that includes cuDNN frontend does so through that header; this
# gives each one that includes it directly NLOHMANN_JSON_NAMESPACE_NO_VERSION=1, and refuses a direct
# #include <cudnn_frontend.h>.
function(thor_isolate_cudnn_frontend_json)
    foreach (_thor_source IN LISTS ARGN)
        if (NOT _thor_source MATCHES "\\.(cpp|cc|cu)$")
            continue()
        endif ()
        if (IS_ABSOLUTE "${_thor_source}")
            set(_thor_source_path "${_thor_source}")
        else ()
            set(_thor_source_path "${CMAKE_SOURCE_DIR}/${_thor_source}")
        endif ()
        if (NOT EXISTS "${_thor_source_path}")
            continue()
        endif ()
        file(STRINGS "${_thor_source_path}" _thor_cudnn_frontend_includes
                REGEX "^[ \t]*#[ \t]*include[ \t]*[<\"](cudnn_frontend\\.h|Utilities/Common/CudnnFrontendInclude\\.h)[>\"]")
        if (_thor_cudnn_frontend_includes MATCHES "cudnn_frontend\\.h")
            message(FATAL_ERROR "${_thor_source} includes <cudnn_frontend.h> directly; include "
                    "\"Utilities/Common/CudnnFrontendInclude.h\" instead.")
        endif ()
        if (_thor_cudnn_frontend_includes)
            set_property(SOURCE "${_thor_source}" APPEND PROPERTY COMPILE_DEFINITIONS NLOHMANN_JSON_NAMESPACE_NO_VERSION=1)
        endif ()
    endforeach ()
endfunction()
thor_isolate_cudnn_frontend_json(${THOR_SOURCES})

# The reducer's and the scan kernel's CUDA translation units are intentionally
# compiled as self-contained CUDA objects: no relocatable device code/separable
# compilation and no CUDA device LTO. They have no cross-translation-unit device
# dependencies, and keeping these kernels out of RDC preserves the code
# generation they were measured with (compiled with RDC and device LTO they
# regress, FP8 E5M2 most; benchmarks/reducer_compile_contract.py checks it).
# The set is every .cu directly in Scan/ and every .cu anywhere under Reduction/,
# and the two radix sorts (below).
file(GLOB THOR_SELF_CONTAINED_CUDA_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Scan/*.cu"
)
file(GLOB_RECURSE _thor_reduction_cuda_sources CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/*.cu"
)
list(APPEND THOR_SELF_CONTAINED_CUDA_SOURCES ${_thor_reduction_cuda_sources})
unset(_thor_reduction_cuda_sources)
# The radix sorts have no cross-translation-unit device dependencies either.
# Under device LTO the code of RadixSort.cu's pass kernels changed from one
# build of the library to another with their source untouched: the 512-pair
# kernels at 64 registers in some builds and 59 or 60 in others, the sort 1.3%
# to 6.5% slower in the second kind at every size (sort_1629.csv against
# sort_gate_1630.csv and sort_gate_1631.csv; taking the one-block sort out of
# the LTO set alone did not bring the first kind back). Compiled self-contained,
# a sort's code depends on its own file only and is made once, not at every link.
list(APPEND THOR_SELF_CONTAINED_CUDA_SOURCES
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Sort/RadixSort.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Sort/RadixSortOneBlock.cu"
)
# The cross-entropy losses on logits (sparse and dense labels) have no cross-translation-unit device dependencies
# either, and under device LTO their kernels' code moved the same way: when kernels of their own were added to both
# files (the probabilities output, templates the existing kernels do not instantiate), the existing kernels changed
# with them, the sparse 16-bit one-vector kernel from 40 registers to 64 (four 256-thread blocks an SM where it had
# six) and FP16 8192 x 256 training 12.8% slower; the dense ones gained stack frames.
list(APPEND THOR_SELF_CONTAINED_CUDA_SOURCES
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Loss/SparseCategoricalCrossEntropyWithLogitsLoss.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Loss/CategoricalCrossEntropyWithLogitsLoss.cu"
)
# The batched dot product (a matmul of a row by a column) has no cross-translation-unit device dependencies either; it
# is compiled self-contained from the start, so its code depends on its own file only.
list(APPEND THOR_SELF_CONTAINED_CUDA_SOURCES
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/GpuMatrixMultiply/BatchedDot.cu"
)
# TAKE_ALONG_AXIS's gradient has no cross-translation-unit device dependencies either (its device code is its own
# and three headers': LowPrecisionFloat.h, Rounding.h, ElementConverter.h). It is compiled self-contained from patch
# 2020, while its paths are being set from census rows: its code then depends on its own file only, and its object
# holds its SASS (under device LTO the object holds NVVM IR, and the code is made at each link of the library). Not
# measured both ways: the censuses up to the fifth (log 96) ran it under device LTO.
list(APPEND THOR_SELF_CONTAINED_CUDA_SOURCES
        "${CMAKE_SOURCE_DIR}/Utilities/Expression/TakeAlongAxisBackwardKernel.cu"
)
# The kernels that scale the operands of an FP16 filter gradient: no cross-translation-unit device dependencies either, and
# self-contained from the start.
list(APPEND THOR_SELF_CONTAINED_CUDA_SOURCES
        "${CMAKE_SOURCE_DIR}/Utilities/Expression/ScaledFp16.cu"
)
if (NOT THOR_SELF_CONTAINED_CUDA_SOURCES)
    message(FATAL_ERROR "Thor self-contained CUDA source set is empty")
endif ()
# A .cu in a subdirectory of Scan/ would fall out of the set into the ordinary
# (RDC, device LTO) build without notice: stop instead.
file(GLOB_RECURSE _thor_reducer_cuda_tree CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Scan/*.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/*.cu"
)
foreach (_thor_reducer_cuda_source IN LISTS _thor_reducer_cuda_tree)
    if (NOT _thor_reducer_cuda_source IN_LIST THOR_SELF_CONTAINED_CUDA_SOURCES)
        message(FATAL_ERROR "Reducer CUDA source outside the self-contained set "
                "(move it to Scan/ or Reduction/): ${_thor_reducer_cuda_source}")
    endif ()
endforeach ()
unset(_thor_reducer_cuda_tree)
foreach (_thor_self_contained_cuda_source IN LISTS THOR_SELF_CONTAINED_CUDA_SOURCES)
    if (NOT EXISTS "${_thor_self_contained_cuda_source}")
        message(FATAL_ERROR "Thor CUDA source selected for self-contained compilation is missing: ${_thor_self_contained_cuda_source}")
    endif ()
endforeach ()
# Line tables for the ragged kernels (every dtype's object) and StridedR's, so Nsight Compute attributes instructions
# to source lines. -lineinfo adds debug sections only; the generated code does not change.
set_source_files_properties(
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedKRFp8.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedKRF16.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedKRFp32.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKFp8.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKFp8Narrow.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKF16.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKF16Narrow.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKFp32.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKFp32Narrow.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedFinish.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedKRArgFp8.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedKRArgF16.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedKRArgFp32.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedFinishArg.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedFinishArgFp32.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKArgFp8.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKArgF16.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedFinishArgWide.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedRKArgFp32.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Ragged/RaggedFinishArgPairWide.cu"
        "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Kernels/StridedR.cu"
        PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>"
)

# ============================================================
# Create shared library / release-wheel native graph
# ============================================================
# Ordinary source builds retain the historical single Thor target. The public
# thor-cuda wheel build uses a CMake-native release graph instead: host C++
# objects are compiled once, CUDA objects are compiled once per supported SM,
# and the two backend DSOs are linked from those shared host objects. Thor is
# the sm120 backend so the existing _thor -> Thor link remains unchanged.
if (_thor_python_release_wheel_bundle)
    set(THOR_HOST_SOURCES "")
    set(THOR_CUDA_SOURCES "")
    foreach (_thor_source IN LISTS THOR_SOURCES)
        if (_thor_source MATCHES "\\.cu$")
            list(APPEND THOR_CUDA_SOURCES "${_thor_source}")
        else ()
            list(APPEND THOR_HOST_SOURCES "${_thor_source}")
        endif ()
    endforeach ()
    list(REMOVE_ITEM THOR_CUDA_SOURCES ${THOR_SELF_CONTAINED_CUDA_SOURCES})

    add_library(ThorHostObjects OBJECT ${THOR_HOST_SOURCES})
    add_library(ThorCudaSm89Objects OBJECT ${THOR_CUDA_SOURCES})
    add_library(ThorCudaSm120Objects OBJECT ${THOR_CUDA_SOURCES})
    add_library(ThorSelfContainedCudaSm89Objects OBJECT ${THOR_SELF_CONTAINED_CUDA_SOURCES})
    add_library(ThorSelfContainedCudaSm120Objects OBJECT ${THOR_SELF_CONTAINED_CUDA_SOURCES})

    set_target_properties(ThorHostObjects PROPERTIES
            CXX_STANDARD 23
            POSITION_INDEPENDENT_CODE ON
    )
    set_target_properties(ThorCudaSm89Objects PROPERTIES
            CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
            CUDA_ARCHITECTURES 89
            CUDA_SEPARABLE_COMPILATION ON
            POSITION_INDEPENDENT_CODE ON
    )
    set_target_properties(ThorCudaSm120Objects PROPERTIES
            CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
            CUDA_ARCHITECTURES 120
            CUDA_SEPARABLE_COMPILATION ON
            POSITION_INDEPENDENT_CODE ON
    )
    set_target_properties(ThorSelfContainedCudaSm89Objects PROPERTIES
            CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
            CUDA_ARCHITECTURES 89
            CUDA_SEPARABLE_COMPILATION OFF
            POSITION_INDEPENDENT_CODE ON
            INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE
    )
    set_target_properties(ThorSelfContainedCudaSm120Objects PROPERTIES
            CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
            CUDA_ARCHITECTURES 120
            CUDA_SEPARABLE_COMPILATION OFF
            POSITION_INDEPENDENT_CODE ON
            INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE
    )

    set(_thor_sm120_backend_objects
            $<TARGET_OBJECTS:ThorHostObjects>
            $<TARGET_OBJECTS:ThorCudaSm120Objects>
            $<TARGET_OBJECTS:ThorSelfContainedCudaSm120Objects>
    )
    set(_thor_sm89_backend_objects
            $<TARGET_OBJECTS:ThorHostObjects>
            $<TARGET_OBJECTS:ThorCudaSm89Objects>
            $<TARGET_OBJECTS:ThorSelfContainedCudaSm89Objects>
    )

    add_library(Thor SHARED ${_thor_sm120_backend_objects})
    add_library(ThorKernelSm89 SHARED ${_thor_sm89_backend_objects})
    unset(_thor_sm120_backend_objects)
    unset(_thor_sm89_backend_objects)
    set_target_properties(ThorKernelSm89 PROPERTIES
            OUTPUT_NAME Thor
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/wheel_backends/sm89"
    )
else ()
    list(REMOVE_ITEM THOR_SOURCES ${THOR_SELF_CONTAINED_CUDA_SOURCES})
    add_library(ThorSelfContainedCudaObjects OBJECT ${THOR_SELF_CONTAINED_CUDA_SOURCES})
    set_target_properties(ThorSelfContainedCudaObjects PROPERTIES
            CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
            CUDA_SEPARABLE_COMPILATION OFF
            POSITION_INDEPENDENT_CODE ON
            INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE
    )

    #add_library(Thor STATIC ${THOR_SOURCES})
    add_library(Thor SHARED
            ${THOR_SOURCES}
            $<TARGET_OBJECTS:ThorSelfContainedCudaObjects>
    )
endif ()

set_target_properties(Thor PROPERTIES
        CXX_STANDARD 23
        CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
        BUILD_RPATH "\$ORIGIN"
        INSTALL_RPATH "\$ORIGIN"
)
if (_thor_python_release_wheel_bundle)
    set_target_properties(Thor PROPERTIES CUDA_ARCHITECTURES 120)
    set_target_properties(ThorKernelSm89 PROPERTIES
            CXX_STANDARD 23
            CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
            CUDA_ARCHITECTURES 89
            BUILD_RPATH "\$ORIGIN"
            INSTALL_RPATH "\$ORIGIN"
            LINKER_LANGUAGE CXX
    )
endif ()
if (THOR_CUDA_STACK STREQUAL "python")
    set_property(TARGET Thor PROPERTY CUDA_RUNTIME_LIBRARY None)
    set_property(TARGET Thor APPEND PROPERTY BUILD_RPATH "${THOR_CUDA_RUNTIME_LIBRARY_DIRS}")
    if (_thor_python_release_wheel_bundle)
        set_property(TARGET ThorCudaSm89Objects PROPERTY CUDA_RUNTIME_LIBRARY None)
        set_property(TARGET ThorCudaSm120Objects PROPERTY CUDA_RUNTIME_LIBRARY None)
        set_property(TARGET ThorKernelSm89 PROPERTY CUDA_RUNTIME_LIBRARY None)
        set_property(TARGET ThorKernelSm89 APPEND PROPERTY BUILD_RPATH "${THOR_CUDA_RUNTIME_LIBRARY_DIRS}")
    endif ()
endif ()

target_include_directories(Thor
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:include>
)

target_compile_features(Thor PUBLIC cxx_std_23)

# ============================================================
# Compiler and linker flags (replacing Makefile logic)
# ============================================================
# Common flags
target_compile_options(Thor PRIVATE
        -fPIC
        -Wall
        $<$<COMPILE_LANGUAGE:CXX>:-Werror>
        -Wdeprecated
)
target_link_options(Thor PRIVATE
        "LINKER:--no-as-needed"
)
thor_apply_linker_settings(Thor)
thor_enable_release_host_lto(Thor)
thor_enable_release_no_semantic_interposition(Thor)
thor_enable_release_cuda_device_lto(Thor)

# OpenMP
thor_require_openmp_cxx()
target_link_libraries(Thor PRIVATE OpenMP::OpenMP_CXX)

# ============================================================
# CPU backend dependency surface
# ============================================================
# Milestone 1 keeps CUDA as a required backend while adding the CPU dependency
# surface needed for a limited inference-oriented backend.  oneDNN/DNNL is
# intentionally the only new backend dependency here: it covers FullyConnected
# via inner_product/matmul and leaves simple expression/loss kernels free to use
# Thor-owned C++/OpenMP loops until the CPU backend grows.
if (THOR_ENABLE_CPU_BACKEND)
    include(FetchContent)

    if (THOR_ONEDNN_CPU_RUNTIME STREQUAL "SYCL" AND NOT THOR_ONEDNN_GPU_RUNTIME STREQUAL "SYCL")
        message(FATAL_ERROR
                "Thor requested THOR_ONEDNN_CPU_RUNTIME=SYCL, but oneDNN requires ONEDNN_GPU_RUNTIME=SYCL with that CPU runtime. "
                "Thor's default is THOR_ONEDNN_CPU_RUNTIME=OMP and THOR_ONEDNN_GPU_RUNTIME=NONE. "
                "Use OMP for the CPU backend unless you intentionally want a full SYCL oneDNN build.")
    endif ()

    function(thor_resolve_onednn_target result_var)
        set(_thor_onednn_target "")
        foreach (_candidate IN ITEMS DNNL::dnnl dnnl::dnnl dnnl DNNL)
            if (TARGET ${_candidate})
                set(_thor_onednn_target ${_candidate})
                break()
            endif ()
        endforeach ()

        if (NOT _thor_onednn_target)
            message(FATAL_ERROR "Thor CPU backend is enabled, but no known oneDNN/DNNL CMake target was found.")
        endif ()

        set(${result_var} ${_thor_onednn_target} PARENT_SCOPE)
    endfunction()

    if (THOR_CPU_BACKEND_USE_SYSTEM_ONEDNN)
        find_package(DNNL CONFIG QUIET)
        if (NOT DNNL_FOUND)
            find_package(dnnl CONFIG REQUIRED)
        endif ()
        thor_resolve_onednn_target(THOR_ONEDNN_TARGET)
        message(STATUS "Thor: CPU backend dependency = system oneDNN target ${THOR_ONEDNN_TARGET}")
    else ()
        set(ONEDNN_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
        set(ONEDNN_CPU_RUNTIME ${THOR_ONEDNN_CPU_RUNTIME} CACHE STRING "" FORCE)
        set(ONEDNN_GPU_RUNTIME ${THOR_ONEDNN_GPU_RUNTIME} CACHE STRING "" FORCE)
        set(ONEDNN_BLAS_VENDOR NONE CACHE STRING "" FORCE)
        set(ONEDNN_BUILD_GRAPH OFF CACHE BOOL "" FORCE)
        set(ONEDNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(ONEDNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(ONEDNN_BUILD_DOC OFF CACHE BOOL "" FORCE)
        set(ONEDNN_ENABLE_WORKLOAD INFERENCE CACHE STRING "" FORCE)
        set(ONEDNN_ENABLE_PRIMITIVE "${THOR_ONEDNN_ENABLE_PRIMITIVES}" CACHE STRING "" FORCE)

        FetchContent_Declare(
                onednn
                GIT_REPOSITORY https://github.com/uxlfoundation/oneDNN.git
                GIT_TAG ${THOR_ONEDNN_GIT_TAG}
                GIT_SHALLOW TRUE
                SYSTEM
                EXCLUDE_FROM_ALL
        )
        FetchContent_MakeAvailable(onednn)

        thor_resolve_onednn_target(THOR_ONEDNN_TARGET)
        message(STATUS "Thor: CPU backend dependency = FetchContent oneDNN ${THOR_ONEDNN_GIT_TAG} target ${THOR_ONEDNN_TARGET}")
        message(STATUS "Thor: oneDNN CPU runtime = ${THOR_ONEDNN_CPU_RUNTIME}")
        message(STATUS "Thor: oneDNN GPU runtime = ${THOR_ONEDNN_GPU_RUNTIME}")
        message(STATUS "Thor: oneDNN enabled primitives = ${THOR_ONEDNN_ENABLE_PRIMITIVES}")
    endif ()

    target_link_libraries(Thor PRIVATE ${THOR_ONEDNN_TARGET})
    target_compile_definitions(Thor PUBLIC THOR_ENABLE_CPU_BACKEND=1)
else ()
    target_compile_definitions(Thor PUBLIC THOR_ENABLE_CPU_BACKEND=0)
    message(STATUS "Thor: CPU backend dependency support disabled")
endif ()

find_package(CUDAToolkit ${THOR_MIN_CUDA_TOOLKIT_VERSION} REQUIRED)
find_package(OpenSSL REQUIRED)

if (THOR_CUDA_STACK STREQUAL "python")
    foreach (_thor_required_python_cuda_path IN ITEMS
            "${THOR_CUDA_INCLUDE_DIR}/cuda.h"
            "${THOR_CUDA_CCCL_INCLUDE_DIR}/cub/cub.cuh"
            "${THOR_CUDNN_INCLUDE_DIR}/cudnn.h"
            "${THOR_CUDNN_FRONTEND_INCLUDE_DIR}/cudnn_frontend.h"
            "${THOR_CUDART_LIBRARY}"
            "${THOR_NVRTC_BUILTINS_LIBRARY}"
            "${THOR_NVRTC_LIBRARY}"
            "${THOR_CUBLAS_LIBRARY}"
            "${THOR_CUBLASLT_LIBRARY}"
            "${THOR_CUDNN_LIBRARY}"
    )
        if (NOT EXISTS "${_thor_required_python_cuda_path}")
            message(FATAL_ERROR "Thor Python CUDA stack path is missing: ${_thor_required_python_cuda_path}")
        endif ()
    endforeach ()

    set(THOR_PYTHON_CUDA_RUNTIME_INCLUDE_DIR "${THOR_CUDA_INCLUDE_DIR}" CACHE PATH "Validated Python CUDA runtime wheel include directory" FORCE)
    set(THOR_PYTHON_CUDA_RUNTIME_CCCL_INCLUDE_DIR "${THOR_CUDA_CCCL_INCLUDE_DIR}" CACHE PATH "Validated Python CUDA CCCL wheel include directory" FORCE)

    # AOT/source compilation still uses the host CUDA Toolkit headers that match
    # host nvcc. Runtime NVRTC JIT does not use these include paths; it uses
    # libnvrtc-builtins bundled headers through --use-bundled-headers.
    list(GET CUDAToolkit_INCLUDE_DIRS 0 THOR_CUDA_TOOLKIT_INCLUDE_DIR)
    cmake_path(ABSOLUTE_PATH THOR_CUDA_TOOLKIT_INCLUDE_DIR NORMALIZE)
    if (NOT EXISTS "${THOR_CUDA_TOOLKIT_INCLUDE_DIR}/cuda.h")
        message(FATAL_ERROR "Host CUDA Toolkit include directory is invalid: ${THOR_CUDA_TOOLKIT_INCLUDE_DIR}")
    endif ()

    set(THOR_CUDA_INCLUDE_DIR "${THOR_CUDA_TOOLKIT_INCLUDE_DIR}" CACHE PATH "Host CUDA Toolkit include directory used for AOT compilation" FORCE)
    if (EXISTS "${THOR_CUDA_TOOLKIT_INCLUDE_DIR}/cccl/cub/cub.cuh")
        set(THOR_CUDA_CCCL_INCLUDE_DIR "${THOR_CUDA_TOOLKIT_INCLUDE_DIR}/cccl" CACHE PATH "Host CUDA CCCL/CUB include directory used for AOT compilation" FORCE)
    else ()
        set(THOR_CUDA_CCCL_INCLUDE_DIR "${THOR_CUDA_TOOLKIT_INCLUDE_DIR}" CACHE PATH "Host CUDA CCCL/CUB include directory used for AOT compilation" FORCE)
    endif ()

    set(THOR_NVRTC_BUNDLED_HEADERS_DIR
            "${CMAKE_BINARY_DIR}/generated/thor_nvrtc_bundled_headers/cuda-${THOR_PYTHON_CUDA_VERSION}"
            CACHE PATH
            "Directory where NVRTC should install/use bundled CUDA headers for source-tree JIT"
            FORCE)

    set(THOR_CUDA_INCLUDE_DIRS
            "${THOR_CUDA_INCLUDE_DIR}"
            "${THOR_CUDA_CCCL_INCLUDE_DIR}"
            "${THOR_CUDNN_INCLUDE_DIR}"
            "${THOR_CUDNN_FRONTEND_INCLUDE_DIR}"
    )

    message(STATUS "Thor: CUDA runtime wheel include = ${THOR_PYTHON_CUDA_RUNTIME_INCLUDE_DIR}")
    message(STATUS "Thor: CUDA runtime wheel CCCL include = ${THOR_PYTHON_CUDA_RUNTIME_CCCL_INCLUDE_DIR}")
    message(STATUS "Thor: host CUDA include for AOT = ${THOR_CUDA_INCLUDE_DIR}")
    message(STATUS "Thor: host CUDA CCCL include for AOT = ${THOR_CUDA_CCCL_INCLUDE_DIR}")
    message(STATUS "Thor: NVRTC bundled headers cache = ${THOR_NVRTC_BUNDLED_HEADERS_DIR}")
    message(STATUS "Thor: cuDNN include = ${THOR_CUDNN_INCLUDE_DIR}")
    message(STATUS "Thor: cuDNN Frontend include = ${THOR_CUDNN_FRONTEND_INCLUDE_DIR}")
    message(STATUS "Thor: CUDA runtime libraries = ${THOR_CUDA_RUNTIME_LIBRARY_DIRS}")
else ()
    # Main CUDA headers directory for things like cuda.h.
    # CUDAToolkit_INCLUDE_DIRS is a list; take the primary include dir and
    # normalize it so CMake never treats it as relative.
    list(GET CUDAToolkit_INCLUDE_DIRS 0 THOR_CUDA_INCLUDE_DIR)
    cmake_path(ABSOLUTE_PATH THOR_CUDA_INCLUDE_DIR NORMALIZE)

    if (NOT EXISTS "${THOR_CUDA_INCLUDE_DIR}/cuda.h")
        message(FATAL_ERROR
                "Resolved CUDA include dir is invalid: ${THOR_CUDA_INCLUDE_DIR}")
    endif ()

    set(THOR_CUDA_LINK_LIBRARIES
            CUDA::cudart
            CUDA::cublas
            CUDA::cublasLt
            CUDA::nvrtc
    )

    # Find cuDNN without hard-coding platform-specific library directories.
    # Prefer the detected CUDA toolkit library locations, then fall back to the
    # normal system library search path.
    find_library(THOR_CUDNN_LIBRARY
            NAMES cudnn
            HINTS
            "${CUDAToolkit_LIBRARY_DIR}"
            "${CUDAToolkit_TARGET_DIR}/lib"
            "${CUDAToolkit_TARGET_DIR}/lib64"
    )
    if (NOT THOR_CUDNN_LIBRARY)
        find_library(THOR_CUDNN_LIBRARY NAMES cudnn REQUIRED)
    endif ()

    list(APPEND THOR_CUDA_LINK_LIBRARIES "${THOR_CUDNN_LIBRARY}")

    # CCCL provides the CUB headers. CUDA 13 wheels normally use the unified
    # nvidia/cu13/include tree, but older/split wheel layouts may use
    # nvidia/cuda_cccl/include. Default to the main CUDA include dir, then prefer
    # an explicitly configured or discoverable CCCL include root when available.
    set(THOR_CUDA_CCCL_INCLUDE_DIR "${THOR_CUDA_INCLUDE_DIR}" CACHE PATH "CUDA CCCL/CUB include directory")

    if (DEFINED ENV{THOR_CUDA_CCCL_INCLUDE_DIR} AND NOT "$ENV{THOR_CUDA_CCCL_INCLUDE_DIR}" STREQUAL "")
        set(THOR_CUDA_CCCL_INCLUDE_DIR "$ENV{THOR_CUDA_CCCL_INCLUDE_DIR}" CACHE PATH "CUDA CCCL/CUB include directory" FORCE)
    elseif (DEFINED Python3_EXECUTABLE AND Python3_EXECUTABLE)
        execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c
                "import sysconfig
from pathlib import Path
site = Path(sysconfig.get_paths()['platlib'])
candidates = [site / 'nvidia' / 'cu13' / 'include', site / 'nvidia' / 'cuda_cccl' / 'include']
print(next((str(c) for c in candidates if (c / 'cub' / 'cub.cuh').exists()), ''))"
                OUTPUT_VARIABLE _thor_python_cccl_include_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if (_thor_python_cccl_include_dir)
            set(THOR_CUDA_CCCL_INCLUDE_DIR "${_thor_python_cccl_include_dir}" CACHE PATH "CUDA CCCL/CUB include directory" FORCE)
        endif ()
    endif ()

    set(THOR_CUDA_INCLUDE_DIRS
            ${CUDAToolkit_INCLUDE_DIRS}
            "${THOR_CUDA_CCCL_INCLUDE_DIR}"
    )

    # cuDNN Frontend headers can be supplied explicitly or discovered from the
    # selected Python interpreter for host-stack developer builds.
    set(THOR_CUDNN_FRONTEND_INCLUDE_DIR "" CACHE PATH "cuDNN Frontend include directory")

    if (DEFINED ENV{THOR_CUDNN_FRONTEND_INCLUDE_DIR} AND NOT "$ENV{THOR_CUDNN_FRONTEND_INCLUDE_DIR}" STREQUAL "")
        set(THOR_CUDNN_FRONTEND_INCLUDE_DIR "$ENV{THOR_CUDNN_FRONTEND_INCLUDE_DIR}" CACHE PATH "cuDNN Frontend include directory" FORCE)
    endif ()

    if (NOT THOR_CUDNN_FRONTEND_INCLUDE_DIR)
        execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c
                "import importlib.metadata as md
from pathlib import Path
try:
    dist = md.distribution('nvidia-cudnn-frontend')
    hits = [Path(dist.locate_file(f)).parent for f in (dist.files or []) if f.name == 'cudnn_frontend.h']
    print(hits[0] if hits else '')
except Exception:
    print('')"
                OUTPUT_VARIABLE THOR_CUDNN_FRONTEND_INCLUDE_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE
        )
    endif ()

    if (NOT THOR_CUDNN_FRONTEND_INCLUDE_DIR OR NOT EXISTS "${THOR_CUDNN_FRONTEND_INCLUDE_DIR}/cudnn_frontend.h")
        message(FATAL_ERROR
                "Thor attention requires nvidia-cudnn-frontend and cudnn_frontend.h. "
                "Set THOR_CUDNN_FRONTEND_INCLUDE_DIR or install nvidia-cudnn-frontend into ${Python3_EXECUTABLE}.")
    endif ()

    list(APPEND THOR_CUDA_INCLUDE_DIRS "${THOR_CUDNN_FRONTEND_INCLUDE_DIR}")
    message(STATUS "Thor: cuDNN Frontend include = ${THOR_CUDNN_FRONTEND_INCLUDE_DIR}")
endif ()

target_link_libraries(Thor PRIVATE
        OpenSSL::Crypto
        ${THOR_CUDA_LINK_LIBRARIES}
)

# CUDA and cuDNN headers are required by Thor's public headers while building
# from the source tree, but Python-stack mode resolves them inside the project
# .venv.  Do not put those absolute .venv paths in Thor's install/export
# interface; CMake rejects source-prefixed install interfaces and an installed
# consumer should resolve its own CUDA stack.
foreach (_thor_cuda_include_dir IN LISTS THOR_CUDA_INCLUDE_DIRS)
    target_include_directories(Thor SYSTEM PUBLIC
            $<BUILD_INTERFACE:${_thor_cuda_include_dir}>
    )
endforeach ()

target_compile_definitions(Thor PRIVATE
        THOR_CUDA_INCLUDE_DIR="${THOR_CUDA_INCLUDE_DIR}"
        THOR_CUDA_CCCL_INCLUDE_DIR="${THOR_CUDA_CCCL_INCLUDE_DIR}"
        THOR_NVRTC_BUNDLED_HEADERS_DIR="${THOR_NVRTC_BUNDLED_HEADERS_DIR}"
)

# Per-configuration flags
target_compile_options(Thor PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3 -ggdb -fsanitize=undefined>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

target_compile_definitions(Thor PUBLIC
        $<$<CONFIG:Release>:THOR_RELEASE GDK_NVDIRECT _FILE_OFFSET_BITS=64>
        $<$<CONFIG:RelWithDebInfo>:THOR_RELEASE GDK_NVDIRECT _FILE_OFFSET_BITS=64>
        $<$<CONFIG:Debug>:THOR_DEBUG GDK_NVDIRECT _FILE_OFFSET_BITS=64> # _GLIBCXX_DEBUG
)

# CUDA-specific extra flags
set(_thor_cuda_compile_options
        $<$<COMPILE_LANGUAGE:CUDA>:--Werror all-warnings>
)

if (THOR_CUDA_COMPILEIQ_ACF)
    cmake_path(ABSOLUTE_PATH THOR_CUDA_COMPILEIQ_ACF NORMALIZE)
    if (NOT EXISTS "${THOR_CUDA_COMPILEIQ_ACF}")
        message(FATAL_ERROR "THOR_CUDA_COMPILEIQ_ACF does not exist: ${THOR_CUDA_COMPILEIQ_ACF}")
    endif ()
    message(STATUS "Thor: applying CompileIQ ACF to AOT CUDA compilation: ${THOR_CUDA_COMPILEIQ_ACF}")
    list(APPEND _thor_cuda_compile_options
            $<$<COMPILE_LANGUAGE:CUDA>:--apply-controls=${THOR_CUDA_COMPILEIQ_ACF}>
    )
else ()
    message(STATUS "Thor: CompileIQ ACF not configured; pass -DTHOR_CUDA_COMPILEIQ_ACF=/path/to/file.acf after tuning to enable it for AOT CUDA sources")
endif ()

target_compile_options(Thor PRIVATE ${_thor_cuda_compile_options})

option(THOR_ENABLE_SANITIZERS "Enable ASan/UBSan in Debug builds" OFF)
if (THOR_ENABLE_SANITIZERS)
    add_compile_options(
            $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:-fsanitize=address,undefined>
            $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:-fno-omit-frame-pointer>
    )
    add_link_options(
            $<$<CONFIG:Debug>:-fsanitize=address,undefined>
            $<$<CONFIG:Debug>:-fno-omit-frame-pointer>
    )
endif ()

# Tar file support
find_package(LibArchive REQUIRED)
target_link_libraries(Thor PRIVATE LibArchive::LibArchive)

find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED IMPORTED_TARGET liburing)
target_link_libraries(Thor PRIVATE PkgConfig::LIBURING)


# ============================================================
# Dependencies: nlohmann/json, pthread, dl
# ============================================================
find_package(nlohmann_json 3 CONFIG REQUIRED)
target_link_libraries(Thor PUBLIC nlohmann_json::nlohmann_json)

# Link dependencies
#
# CudaDrivertApi.h contains inline dlopen/dlsym helpers.  Targets that compile
# code including that header (for example thor_tests under LTO) need libdl on
# their own link line, not only on libThor's private link line.  Keep the
# dependency portable via CMAKE_DL_LIBS and publish it through Thor's usage
# requirements.
target_link_libraries(Thor
        PRIVATE
        pthread
        PUBLIC
        ${CMAKE_DL_LIBS}
)


# ============================================================
# GoogleTest
# ============================================================
include(FetchContent)
FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
enable_testing()

# For fast CRC (REQUIRE zlib-ng native API)
include(FetchContent)
include(CheckCXXSourceCompiles)

FetchContent_Declare(zlibng
        GIT_REPOSITORY https://github.com/zlib-ng/zlib-ng.git
        GIT_TAG stable
)

# zlib-ng options (set BEFORE MakeAvailable)
set(ZLIB_COMPAT OFF CACHE BOOL "" FORCE)        # want <zlib-ng.h> + zng_* API
set(ZLIB_ENABLE_TESTS OFF CACHE BOOL "" FORCE)

# Important for manylinux wheels: avoid libz-ng.so.2 / ZLIB_NG_2.0.0 dynamic dependency.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# Compile the CLMUL/VPCLMUL codepaths (runtime dispatch still happens)
set(WITH_PCLMULQDQ ON CACHE BOOL "" FORCE)
set(WITH_VPCLMULQDQ ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(zlibng)

# Find the actual target name exported by zlib-ng
set(ZLIBNG_TARGET "")
foreach (tgt IN ITEMS
        zlibstatic-ng
        zlibstatic
        zlib-ng::zlib-ng-static
        zlib-ng::zlib-ng
        zlib-ng
)
    if (TARGET ${tgt})
        set(ZLIBNG_TARGET ${tgt})
        break()
    endif ()
endforeach ()

get_target_property(_zng_type ${ZLIBNG_TARGET} TYPE)
message(STATUS "Thor: using zlib-ng target ${ZLIBNG_TARGET} of type ${_zng_type}")

if (_zng_type STREQUAL "SHARED_LIBRARY")
    message(FATAL_ERROR
            "Thor wheel builds must not link shared zlib-ng because auditwheel rejects ZLIB_NG_* "
            "symbol versions. Use a static zlib-ng target instead.")
endif ()

# ---- Hard guarantee at CONFIGURE time (compile-only checks, no linking to CMake targets) ----
# zlib-ng.h is often generated into the zlib-ng *build* dir, so include both.
set(THOR_ZLIBNG_INCLUDE_DIRS
        "${zlibng_BINARY_DIR}"
        "${zlibng_SOURCE_DIR}"
)

set(CMAKE_REQUIRED_INCLUDES "${THOR_ZLIBNG_INCLUDE_DIRS}")

# 1) Ensure this really is zlib-ng (recommended compile-time distinguisher)
check_cxx_source_compiles([=[
  #include <zlib-ng.h>
  #ifndef ZLIBNG_VERSION
  #error "Not zlib-ng"
  #endif
  int main() { return 0; }
]=] THOR_ZLIBNG_HEADER_OK)

if (NOT THOR_ZLIBNG_HEADER_OK)
    message(FATAL_ERROR
            "zlib-ng requirement failed: <zlib-ng.h> not from zlib-ng (ZLIBNG_VERSION missing). "
            "Check include paths; we expect zlib-ng from FetchContent.")
endif ()

# 2) Prefer zng_crc32_z (size_t len). If not present, accept zng_crc32.
check_cxx_source_compiles([=[
  #include <zlib-ng.h>
  #include <cstddef>
  #include <cstdint>
  #ifndef ZLIBNG_VERSION
  #error "Not zlib-ng"
  #endif
  using r = decltype(zng_crc32_z((uint32_t)0, (const uint8_t*)0, (size_t)0));
  int main() { return 0; }
]=] THOR_ZLIBNG_HAS_CRC32_Z)

if (NOT THOR_ZLIBNG_HAS_CRC32_Z)
    check_cxx_source_compiles([=[
    #include <zlib-ng.h>
    #include <cstdint>
    #ifndef ZLIBNG_VERSION
    #error "Not zlib-ng"
    #endif
    using r = decltype(zng_crc32((uint32_t)0, (const uint8_t*)0, (unsigned)0));
    int main() { return 0; }
  ]=] THOR_ZLIBNG_HAS_CRC32)
endif ()

if (NOT THOR_ZLIBNG_HAS_CRC32_Z AND NOT THOR_ZLIBNG_HAS_CRC32)
    message(FATAL_ERROR
            "zlib-ng requirement failed: header is zlib-ng, but neither zng_crc32_z nor zng_crc32 is declared.")
endif ()

# Convert to 0/1 for C/C++ preprocessor
set(THOR_ZLIBNG_HAS_CRC32_Z_INT 0)
if (THOR_ZLIBNG_HAS_CRC32_Z)
    set(THOR_ZLIBNG_HAS_CRC32_Z_INT 1)
endif ()

target_link_libraries(Thor PRIVATE ${ZLIBNG_TARGET})

target_include_directories(Thor PRIVATE ${THOR_ZLIBNG_INCLUDE_DIRS})

# Hard compile-time contract + feature flag
target_compile_definitions(Thor PRIVATE
        THOR_REQUIRE_ZLIBNG=1
        THOR_ZLIBNG_HAS_CRC32_Z=${THOR_ZLIBNG_HAS_CRC32_Z_INT}
)

# Object libraries intentionally reuse the exact compile contract accumulated on
# Thor above. The ThorSelfContainedCuda*Objects targets differ only in that their
# device code is self-contained: separable compilation/RDC and Release IPO/device
# LTO are disabled.
function(thor_copy_target_property source_target destination_target property_name)
    get_target_property(_thor_property_value ${source_target} ${property_name})
    if (NOT _thor_property_value STREQUAL "_thor_property_value-NOTFOUND")
        set_property(TARGET ${destination_target} PROPERTY ${property_name} "${_thor_property_value}")
    endif ()
endfunction()

set(_thor_compile_contract_object_targets "")
if (_thor_python_release_wheel_bundle)
    list(APPEND _thor_compile_contract_object_targets
            ThorHostObjects
            ThorCudaSm89Objects
            ThorCudaSm120Objects
            ThorSelfContainedCudaSm89Objects
            ThorSelfContainedCudaSm120Objects
    )
else ()
    list(APPEND _thor_compile_contract_object_targets ThorSelfContainedCudaObjects)
endif ()

foreach (_thor_object_target IN LISTS _thor_compile_contract_object_targets)
    foreach (_thor_compile_property IN ITEMS
            INCLUDE_DIRECTORIES
            COMPILE_DEFINITIONS
            COMPILE_OPTIONS
            COMPILE_FEATURES
            LINK_LIBRARIES
    )
        thor_copy_target_property(Thor ${_thor_object_target} ${_thor_compile_property})
    endforeach ()

    # Copying INCLUDE_DIRECTORIES loses the SYSTEM classification Thor has for
    # CUDA/cuDNN headers. Reapply it so third-party warnings are not promoted by
    # Thor's -Werror policy.
    if (THOR_CUDA_INCLUDE_DIRS)
        target_include_directories(${_thor_object_target} SYSTEM PRIVATE
                ${THOR_CUDA_INCLUDE_DIRS}
        )
    endif ()

    if (THOR_CUDA_STACK STREQUAL "python")
        set_property(TARGET ${_thor_object_target} PROPERTY CUDA_RUNTIME_LIBRARY None)
    endif ()
endforeach ()
unset(_thor_compile_contract_object_targets)

if (_thor_python_release_wheel_bundle)
    set_property(TARGET ThorHostObjects PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    set_property(TARGET ThorCudaSm89Objects PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    set_property(TARGET ThorCudaSm120Objects PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    set_property(TARGET ThorSelfContainedCudaSm89Objects PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE)
    set_property(TARGET ThorSelfContainedCudaSm120Objects PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE)

    # Thor itself is the sm120 backend used to resolve _thor at build time. The
    # sm89 backend must have an identical host/runtime link contract while using
    # its independently compiled sm89 CUDA objects.
    foreach (_thor_link_property IN ITEMS LINK_LIBRARIES LINK_OPTIONS LINK_DIRECTORIES)
        thor_copy_target_property(Thor ThorKernelSm89 ${_thor_link_property})
    endforeach ()
    set_property(TARGET ThorKernelSm89 PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    if (CMAKE_CONFIGURATION_TYPES OR CMAKE_BUILD_TYPE STREQUAL "Release")
        set_property(TARGET Thor PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        set_property(TARGET ThorKernelSm89 PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif ()
else ()
    set_property(TARGET ThorSelfContainedCudaObjects PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE)
endif ()

file(GLOB_RECURSE TEST_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/test/*.cpp"
        "${CMAKE_SOURCE_DIR}/test/*.cu"
)
thor_isolate_cudnn_frontend_json(${TEST_SOURCES})
add_executable(thor_tests ${TEST_SOURCES})
thor_apply_linker_settings(thor_tests)
thor_enable_release_host_lto(thor_tests)
thor_enable_release_no_semantic_interposition(thor_tests)
target_link_libraries(thor_tests PRIVATE Thor GTest::gtest_main ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_tests PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_tests PRIVATE PkgConfig::LIBURING)   # FIXME: I think I can remove this once UringDirect.cpp
include(GoogleTest)
gtest_discover_tests(thor_tests)

# Slow, GPU-backed regressions that reproduce production artifact-I/O failure
# modes stay disabled in the ordinary test suite, but are mandatory for release
# qualification. THOR_RELEASE_ARTIFACT_IO_GATE=1 turns unavailable CUDA/io_uring
# prerequisites into failures rather than skips so this target cannot pass
# without exercising the production paths it is intended to gate.
set(THOR_RELEASE_ARTIFACT_IO_GTEST_FILTER
        "*TarWriterReaderBackendRegression.PreservesModelArtifactPayloadCrcsInArchiveOrder*:
*TarWriterReaderBackendRegression.DISABLED_PreservesModelArtifactPayloadCrcsInNetworkLikeReadOrder*:
*TarWriterReaderBackendRegression.DISABLED_PreservesModelArtifactPayloadCrcsWhenLargeEntriesShareOneShard*:
TarWriterReaderProductionGeometryRegression.DISABLED_UringWriterPreservesObservedLayer9282OffsetAndSize:
*TrainingRunsEnsembleArtifactIoBackendRegression.DISABLED_SaveEnsembleThenLoadAndPlacePreservesGpuBackedParameterPayloadCrcs*:
TrainingRunsEnsembleArtifactShortIoRegression.DISABLED_ShortUringWriteDuringSaveEnsembleStillLoadsAndPlaces:
TrainingRunsEnsembleArtifactShortIoRegression.DISABLED_ShortUringReadDuringImmediateLoadAndPlaceStillSucceeds")
string(REPLACE "\n" "" THOR_RELEASE_ARTIFACT_IO_GTEST_FILTER "${THOR_RELEASE_ARTIFACT_IO_GTEST_FILTER}")

add_custom_target(check-release-artifact-io
        COMMAND ${CMAKE_COMMAND} -E env
        "THOR_RELEASE_ARTIFACT_IO_GATE=1"
        $<TARGET_FILE:thor_tests>
        --gtest_color=yes
        --gtest_also_run_disabled_tests
        "--gtest_filter=${THOR_RELEASE_ARTIFACT_IO_GTEST_FILTER}"
        DEPENDS thor_tests
        USES_TERMINAL
        COMMENT "Thor: running release-gating production artifact-I/O regressions"
        VERBATIM
)

# Backend ownership qualification gate. Shared-handle tests and migrated local-state
# tests stay in their natural test files; this target gathers those tests
# into one release gate and repeatedly shuffles them to exercise control-block
# churn and cross-test resource teardown. The disabled preflight makes a
# missing CUDA device a hard failure for this gate instead of allowing the
# GPU-backed Stream tests to skip and the gate to pass vacuously.
set(THOR_RELEASE_SHARED_OWNERSHIP_GTEST_FILTER
        "SharedOwnership.*:
SharedOwnershipReleaseQualification.DISABLED_ReleaseGateRequiresCudaDevice:
Event.DefaultEventIsUninitializedWithZeroIdentity:
Event.CopiesAndMovesShareOneEventIdentity:
Event.IndependentlyCreatedEventsHaveDistinctIdentities:
Event.DistinctHandlesMayCopyAndDestroyOneEventConcurrently:
StreamSharedOwnership.*:
CublasKernelLocalOwnership.*:
CublasLtEpiloguePlanOwnership.*:
TensorSharedOwnership.*")
string(REPLACE "\n" "" THOR_RELEASE_SHARED_OWNERSHIP_GTEST_FILTER "${THOR_RELEASE_SHARED_OWNERSHIP_GTEST_FILTER}")

add_custom_target(check-release-shared-ownership
        COMMAND ${CMAKE_COMMAND} -E env
        "THOR_RELEASE_SHARED_OWNERSHIP_GATE=1"
        $<TARGET_FILE:thor_tests>
        --gtest_color=yes
        --gtest_also_run_disabled_tests
        --gtest_shuffle
        --gtest_repeat=5
        "--gtest_filter=${THOR_RELEASE_SHARED_OWNERSHIP_GTEST_FILTER}"
        DEPENDS thor_tests
        USES_TERMINAL
        COMMENT "Thor: running release-gating shared-ownership qualification"
        VERBATIM
)

# Expression materialization/broadcast production gate. This intentionally
# gathers the structural contract tests, runtime output-ownership checks and explicit
# dense/ragged broadcast tests into one qualification target. The disabled preflight prevents a GPU-less
# machine from passing the gate merely because CUDA-backed tests skipped.
set(THOR_MATERIALIZATION_BROADCAST_GTEST_FILTER
        "MaterializationBroadcastProductionGate.*:
AutoDiff.MaterializationPolicy*:
EquationCompiler.OutputStorageContractMatchingDTypeAddsNoCompilerLocalCast:
EquationCompiler.OutputStorageContractMismatchAddsCompilerLocalCastWithoutMutatingExpression:
EquationCompiler.OutputStorageContractFollowsBackingStorageDTypeThroughAlias:
AutoDiff.TerminalDTypeMaterializationUsesCompilerLocalCastInsteadOfZeroAdd:
AutoDiff.MatchingTerminalDTypeNeedsNeitherZeroAddNorCompilerLocalCast:
AutoDiff.DuplicateNamedGradientsShareMathematicalNodeAndRequestDistinctStorage:
AutoDiff.ConditionalDuplicateGradientOwnershipIsPromotedAcrossBranches:
ExpressionGraphConditionalOps.ConditionalBackwardPublishesGradientStorageDtypeAcrossMissingInputBranches:
ExpressionOutputMaterialization.*:
BroadcastToExpression.*:
SqueezeAxes.*:
ExpressionConvenienceOps.DotProductBackwardProducesExpectedGradients:
ExpressionConvenienceOps.StridedViewBackwardComposesWithBroadcastChildWithoutMaterialization:
ExpressionConvenienceOps.MultipleStridedViewBackwardNodesSharingBroadcastChildFuseWithoutCodegenNameCollisions:
ExpressionConvenienceOps.StridedViewBackwardBroadcastChildHonorsRuntimeStridedInputLayout:
EinsumLayer.BackwardExpandsSingletonAndTargetOnlyAxes:
EinsumLayer.BackwardRestoresForwardReducedTargetOnlyAxis:
EinsumLayer.BackwardReducesEquationBroadcastBackToSingletonOperandExtent:
RaggedExpression.BroadcastParameterGradientReducesOnlyAuthoritativePackedRows:
RaggedExpression.SegmentSumAndMeanAutodiffLowerThroughSegmentedBroadcast")
string(REPLACE "\n" "" THOR_MATERIALIZATION_BROADCAST_GTEST_FILTER "${THOR_MATERIALIZATION_BROADCAST_GTEST_FILTER}")

add_custom_target(check-materialization-broadcast-cpp
        COMMAND $<TARGET_FILE:thor_tests>
        --gtest_color=yes
        --gtest_also_run_disabled_tests
        "--gtest_filter=${THOR_MATERIALIZATION_BROADCAST_GTEST_FILTER}"
        DEPENDS thor_tests
        USES_TERMINAL
        COMMENT "Thor: running the C++ materialization/broadcast production gate"
        VERBATIM
)

# Rank-1 ragged support contract qualification. This gathers the canonical boundary,
# public API, partition-preservation, poisoned-tail, changing-runtime-extent,
# save/load/clone, mixed-attention and representative backward regressions into
# one executable contract gate. The disabled preflight prevents a GPU-less
# machine from passing because constituent CUDA tests skipped. It gathers the
# shipped rank-1 ragged surface here rather than duplicating its numerical tests.
set(THOR_RAGGED_SUPPORT_CONTRACT_GTEST_FILTER
        "RaggedSupportContract.*:
RaggedTensorApi.*:
RaggedNetworkInputApi.*:
RaggedNetworkOutputApi.*:
RaggedTransformerCompleteness.*:
Activations.ShapePreservingBuildersInferRaggedFromInputAndPreserveOffsets:
Activations.RaggedSoftmax*:
CudnnRaggedSoftmaxDescriptor.*:
CudnnRaggedSoftmaxExecution.*:
GatedLinearUnits.Ragged*:
FullyConnectedApi.Ragged*:
EmbeddingApi.Ragged*:
EmbeddingRaggedRuntimeTest.*:
UtilityApiLayers.RaggedRMSNorm*:
UtilityApiLayers.RaggedLayerNorm*:
UtilityApiLayers.RaggedAdaptiveLayerNorm*:
UtilityApiLayers.RaggedStopGradient*:
UtilityApiLayers.RaggedScaleGradient*:
UtilityApiLayers.RaggedReshape*:
UtilityApiLayers.RaggedFlatten*:
UtilityApiLayers.RaggedTranspose*:
UtilityApiLayers.RaggedFiniteCheck*:
FiniteCheck.Ragged*:
UtilityApiLayers.RaggedDropOut*:
DropOut.Ragged*:
UtilityApiLayers.RaggedConcatenate*:
UtilityApiLayers.RaggedSplit*:
UtilityApiLayers.RaggedSequenceConcatenate*:
RaggedSequenceConcatenate.*:
UtilityApiLayers.RaggedSequenceSlice*:
RaggedSequenceSlice.*:
UtilityApiLayers.RaggedGather*:
RaggedGather.*:
UtilityApiLayers.RaggedDenseAdapters*:
RaggedDenseAdapters.*:
UtilityApiLayers.TypeConverterRagged*:
SegmentedReductionApi.*:
SegmentedPrimitiveApi.*:
RaggedCustomLayer.*:
AttentionApi.*Ragged*:
CudnnMixedRaggedAttention.*:
CtcRaggedArchitecture.*:
RaggedCtcEndToEnd.*:
TrainingRunsResult.Save*Ragged*:
RaggedConvolution1dPublicIntegration.*:
RaggedMAEApi.*:
RaggedMseAndMeanPowerError.*:
RaggedHuberSmoothL1Mape.*:
RaggedQuantileExpectileAsymmetricPower.*:
RaggedBinaryClassificationLoss.*:
RaggedPoissonGammaTweedie.*:
RaggedGaussianLaplaceNll.*:
RaggedStudentTNegativeBinomial.*:
RaggedCategoricalCrossEntropy.*:
RaggedSparseCategoricalCrossEntropy.*:
RaggedCustomLoss.*:
RaggedLossShaper.*:
SparseCategoricalCrossEntropyWithLogits.Ragged*:
SparseCategoricalCrossEntropyWithLogitsLoss.Ragged*:
ReductionMetricApi.RaggedSumAndMeanBuildWithDistinctAggregationContracts:
ReductionMetricApi.PlacedRaggedSumAndMeanExposeActiveScalarStatisticsForBothOffsetWidths:
ReductionMetricApi.RaggedMinAndMaxBuildWithExtremaAggregationContracts:
ReductionMetricApi.RaggedExtremaIgnoreEmptyRowsAndPublishNoContributionForAllEmptyBatch:
ReductionMetricApi.WeightedMeanBuildsFromSamePartitionRaggedValuesAndWeights:
ReductionMetricApi.RaggedWeightedMeanUsesActivePrefixAndClampsPartialTail:
ReductionMetricApi.WeightedMeanRejectsDifferentRaggedPartitions:
ReductionMetricApi.UnaryMetricsRejectUnsupportedStorageDTypes:
ReductionMetricApi.WeightedMeanRejectsUnsupportedStorageDTypes:
RaggedAccuracyApi.*:
RaggedAccuracy.*:
RaggedWeightedReduction.*:
MetricEpochAccumulator*.*:
RaggedExpression.SegmentSumAndMeanAutodiffLowerThroughSegmentedBroadcast:
RaggedExpression.OrdinarySoftmax*:
RaggedExpression.TrailingTranspose*:
RaggedExpression.*Segment*Softmax*")
string(REPLACE "\n" "" THOR_RAGGED_SUPPORT_CONTRACT_GTEST_FILTER "${THOR_RAGGED_SUPPORT_CONTRACT_GTEST_FILTER}")

add_custom_target(check-ragged-support-contract
        COMMAND ${CMAKE_COMMAND} -E env
        "THOR_RAGGED_SUPPORT_GATE=1"
        $<TARGET_FILE:thor_tests>
        --gtest_color=yes
        --gtest_also_run_disabled_tests
        "--gtest_filter=${THOR_RAGGED_SUPPORT_CONTRACT_GTEST_FILTER}"
        DEPENDS thor_tests
        USES_TERMINAL
        COMMENT "Thor: running final rank-1 ragged support qualification"
        VERBATIM
)

# Per-configuration flags
target_compile_definitions(thor_tests PRIVATE
        THOR_GTEST
        SOURCE_DIR="$<SHELL_PATH:${CMAKE_SOURCE_DIR}>"
        THOR_BUILD_DIR="$<SHELL_PATH:${CMAKE_BINARY_DIR}>"
)

target_compile_options(thor_tests PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RelWithDebInfo>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-O3>
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0;-ggdb>"
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0;-g>"
)

add_executable(thor_embedding_sparse_backward_profile EXCLUDE_FROM_ALL
        benchmarks/EmbeddingSparseBackwardProfile.cpp
)
thor_apply_linker_settings(thor_embedding_sparse_backward_profile)
thor_enable_release_host_lto(thor_embedding_sparse_backward_profile)
thor_enable_release_no_semantic_interposition(thor_embedding_sparse_backward_profile)
target_link_libraries(thor_embedding_sparse_backward_profile PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_embedding_sparse_backward_profile PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_embedding_sparse_backward_profile PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_embedding_sparse_backward_profile PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# Thor's scan kernels (SegmentedScan, ScanMinMaxBackward) in TB/s by row count.
add_executable(thor_scan_benchmark EXCLUDE_FROM_ALL
        benchmarks/ScanBenchmark.cpp
)
thor_apply_linker_settings(thor_scan_benchmark)
target_link_libraries(thor_scan_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_scan_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_scan_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_scan_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# The public-layer SDPA benchmark: actual GPU execution of the placed layer and matched event timing. Separate from the
# expression-only Python performance tests.
add_executable(thor_sdpa_public_layer_benchmark EXCLUDE_FROM_ALL
        benchmarks/SdpaPublicLayerPerformanceBenchmark.cpp
        # The training backward uses the test-only gradient rivet; it
        # is not a production layer and needs its API vtable definitions.
        test/DeepLearning/Api/Helpers/GradientRivet.cpp
)
thor_apply_linker_settings(thor_sdpa_public_layer_benchmark)
thor_enable_release_host_lto(thor_sdpa_public_layer_benchmark)
thor_enable_release_no_semantic_interposition(thor_sdpa_public_layer_benchmark)
target_link_libraries(thor_sdpa_public_layer_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_sdpa_public_layer_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_sdpa_public_layer_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_sdpa_public_layer_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# Residency/materialization benchmark contains a small CUDA cache-eviction kernel even
# though the source keeps the requested .cpp name. Compile this translation unit as CUDA.
set_source_files_properties(benchmarks/ResidencyMaterializationBenchmark.cpp PROPERTIES LANGUAGE CUDA)
add_executable(thor_residency_materialization_benchmark EXCLUDE_FROM_ALL
        benchmarks/ResidencyMaterializationBenchmark.cpp
)
thor_apply_linker_settings(thor_residency_materialization_benchmark)
# Do not apply host-only IPO to a CUDA translation unit; see the type-converter benchmark below.
thor_enable_release_no_semantic_interposition(thor_residency_materialization_benchmark)
target_link_libraries(thor_residency_materialization_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_residency_materialization_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_residency_materialization_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_residency_materialization_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

# Thor's radix sort against cub::DeviceRadixSort (the benchmark calls CUB, so it compiles as CUDA).
set_source_files_properties(benchmarks/SortBenchmark.cpp PROPERTIES LANGUAGE CUDA)
add_executable(thor_sort_benchmark EXCLUDE_FROM_ALL
        benchmarks/SortBenchmark.cpp
)
thor_apply_linker_settings(thor_sort_benchmark)
thor_enable_release_no_semantic_interposition(thor_sort_benchmark)
target_link_libraries(thor_sort_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_sort_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_sort_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_sort_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

# Packed (ragged) LayerNorm backward against cuDNN's dense LayerNorm backward and a copy (host code only).
add_executable(thor_packed_layernorm_backward_benchmark EXCLUDE_FROM_ALL
        benchmarks/PackedLayerNormBackwardBenchmark.cpp
)
thor_apply_linker_settings(thor_packed_layernorm_backward_benchmark)
thor_enable_release_host_lto(thor_packed_layernorm_backward_benchmark)
thor_enable_release_no_semantic_interposition(thor_packed_layernorm_backward_benchmark)
target_link_libraries(thor_packed_layernorm_backward_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_packed_layernorm_backward_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_packed_layernorm_backward_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_packed_layernorm_backward_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Fanout backward sum (launchSum, TensorFanout's gradient sum) against a copy (host code only).
add_executable(thor_fanout_sum_benchmark EXCLUDE_FROM_ALL
        benchmarks/FanoutSumBenchmark.cpp
)
thor_apply_linker_settings(thor_fanout_sum_benchmark)
thor_enable_release_host_lto(thor_fanout_sum_benchmark)
thor_enable_release_no_semantic_interposition(thor_fanout_sum_benchmark)
target_link_libraries(thor_fanout_sum_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_fanout_sum_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fanout_sum_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fanout_sum_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Segmented broadcast (launchSegmentedBroadcast, the backward of segmented sum / mean) against a memset of the same
# output (host code only).
add_executable(thor_segmented_broadcast_benchmark EXCLUDE_FROM_ALL
        benchmarks/SegmentedBroadcastBenchmark.cpp
)
thor_apply_linker_settings(thor_segmented_broadcast_benchmark)
thor_enable_release_host_lto(thor_segmented_broadcast_benchmark)
thor_enable_release_no_semantic_interposition(thor_segmented_broadcast_benchmark)
target_link_libraries(thor_segmented_broadcast_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_segmented_broadcast_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_segmented_broadcast_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_segmented_broadcast_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Ragged sequence-axis slice (launchRaggedSequenceSliceValues / Backward, the RaggedSequenceSlice layer) against a device
# copy (host code only).
add_executable(thor_ragged_sequence_slice_benchmark EXCLUDE_FROM_ALL
        benchmarks/RaggedSequenceSliceBenchmark.cpp
)
thor_apply_linker_settings(thor_ragged_sequence_slice_benchmark)
thor_enable_release_host_lto(thor_ragged_sequence_slice_benchmark)
thor_enable_release_no_semantic_interposition(thor_ragged_sequence_slice_benchmark)
target_link_libraries(thor_ragged_sequence_slice_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_ragged_sequence_slice_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_ragged_sequence_slice_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_ragged_sequence_slice_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Dense <-> ragged adapters (raggedFromDense / raggedToDense, the PaddedDenseToRagged and RaggedToPaddedDense layers)
# against a device copy (host code only).
add_executable(thor_ragged_dense_adapter_benchmark EXCLUDE_FROM_ALL
        benchmarks/RaggedDenseAdapterBenchmark.cpp
)
thor_apply_linker_settings(thor_ragged_dense_adapter_benchmark)
thor_enable_release_host_lto(thor_ragged_dense_adapter_benchmark)
thor_enable_release_no_semantic_interposition(thor_ragged_dense_adapter_benchmark)
target_link_libraries(thor_ragged_dense_adapter_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_ragged_dense_adapter_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_ragged_dense_adapter_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_ragged_dense_adapter_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Ragged attention written in a CustomLayer (RaggedExpression::scaledDotProductAttention) against the
# ScaledDotProductAttention layer: forward time and output, self and cross attention (host code only).
add_executable(thor_ragged_attention_custom_layer_benchmark EXCLUDE_FROM_ALL
        benchmarks/RaggedAttentionCustomLayerBenchmark.cpp
)
thor_apply_linker_settings(thor_ragged_attention_custom_layer_benchmark)
thor_enable_release_host_lto(thor_ragged_attention_custom_layer_benchmark)
thor_enable_release_no_semantic_interposition(thor_ragged_attention_custom_layer_benchmark)
target_link_libraries(thor_ragged_attention_custom_layer_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_ragged_attention_custom_layer_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_ragged_attention_custom_layer_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_ragged_attention_custom_layer_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# The scalar-bound parameter constraint (launchClampParameter) against a device copy.
add_executable(thor_parameter_constraint_benchmark EXCLUDE_FROM_ALL
        benchmarks/ParameterConstraintBenchmark.cu
)
thor_apply_linker_settings(thor_parameter_constraint_benchmark)
# A CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_parameter_constraint_benchmark)
target_link_libraries(thor_parameter_constraint_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_parameter_constraint_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_parameter_constraint_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_parameter_constraint_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

# The GPU finite check (launchFiniteCheck) against the kernel it replaced and a device copy.
add_executable(thor_finite_check_benchmark EXCLUDE_FROM_ALL
        benchmarks/FiniteCheckBenchmark.cu
)
thor_apply_linker_settings(thor_finite_check_benchmark)
# A CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_finite_check_benchmark)
target_link_libraries(thor_finite_check_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_finite_check_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_finite_check_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_finite_check_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

# Training batches a second on a very small network, below the Trainer: the CUDA launch floor, the stamp's host submit
# cost, and the GPU's own time per batch (gated), so the limit can be named.
add_executable(thor_small_network_step_benchmark EXCLUDE_FROM_ALL
        benchmarks/SmallNetworkStepBenchmark.cpp
        benchmarks/SmallNetworkStepBenchmarkKernels.cu
)
thor_apply_linker_settings(thor_small_network_step_benchmark)
# Has a CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_small_network_step_benchmark)
target_link_libraries(thor_small_network_step_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES} ${CMAKE_DL_LIBS})
target_link_libraries(thor_small_network_step_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_small_network_step_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_small_network_step_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Convolution blocks (MobileNetV2, ConvNeXt, ResNet-50) as placed BF16 networks: a step's and a forward's GPU time
# (gated), each layer's plans, and the block without its norm layers; --engines: the blocks' 1x1 shapes on Convolution2d,
# cuBLASLt BF16 and block-scaled FP8; --norms: cuDNN's batch normalization by itself at the blocks' shapes.
add_executable(thor_conv_block_benchmark EXCLUDE_FROM_ALL
        benchmarks/ConvBlockBenchmark.cpp
        benchmarks/SmallNetworkStepBenchmarkKernels.cu
        # The rivet that makes a block's first layer compute dX is a test-only API layer.
        test/DeepLearning/Api/Helpers/GradientRivet.cpp
)
thor_apply_linker_settings(thor_conv_block_benchmark)
# Has a CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_conv_block_benchmark)
target_link_libraries(thor_conv_block_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES} ${CMAKE_DL_LIBS})
target_link_libraries(thor_conv_block_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_conv_block_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_conv_block_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# A loss's training step by itself as a placed network (the loss, its gradient and its reported loss), the GPU's time
# a batch (gated): the before / after measurement of the loss dtype and fused-reduction work (follow-up plan item 7).
add_executable(thor_loss_step_benchmark EXCLUDE_FROM_ALL
        benchmarks/LossStepBenchmark.cpp
        benchmarks/SmallNetworkStepBenchmarkKernels.cu
        # The rivet that keeps the loss's gradient is a test-only API layer.
        test/DeepLearning/Api/Helpers/GradientRivet.cpp
)
thor_apply_linker_settings(thor_loss_step_benchmark)
# Has a CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_loss_step_benchmark)
target_link_libraries(thor_loss_step_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES} ${CMAKE_DL_LIBS})
target_link_libraries(thor_loss_step_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_loss_step_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_loss_step_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Kernels fused across the layers of a placed network (Network::setKernelFusionEnabled) against the same network placed
# without: residual convolution blocks and chains of pointwise layers, a batch's GPU time (gated) and what fusing adds to
# placement.
add_executable(thor_network_fusion_benchmark EXCLUDE_FROM_ALL
        benchmarks/NetworkFusionBenchmark.cpp
        benchmarks/SmallNetworkStepBenchmarkKernels.cu
        # The rivet that makes the first layer compute dX is a test-only API layer.
        test/DeepLearning/Api/Helpers/GradientRivet.cpp
)
thor_apply_linker_settings(thor_network_fusion_benchmark)
# Has a CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_network_fusion_benchmark)
target_link_libraries(thor_network_fusion_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES} ${CMAKE_DL_LIBS})
target_link_libraries(thor_network_fusion_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_network_fusion_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_network_fusion_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Transformer blocks (pre-norm: RMSNorm + SwiGLU, LayerNorm + GELU) as placed networks in BF16, with the residuals as Add
# layers, and in block-scaled FP8: a step's and a forward's GPU time (gated), each layer's plans, and each stage by itself.
add_executable(thor_transformer_block_benchmark EXCLUDE_FROM_ALL
        benchmarks/TransformerBlockBenchmark.cpp
        benchmarks/SmallNetworkStepBenchmarkKernels.cu
        # The rivet that makes the first block compute its input's gradient is a test-only API layer.
        test/DeepLearning/Api/Helpers/GradientRivet.cpp
)
thor_apply_linker_settings(thor_transformer_block_benchmark)
# Has a CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_transformer_block_benchmark)
target_link_libraries(thor_transformer_block_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES} ${CMAKE_DL_LIBS})
target_link_libraries(thor_transformer_block_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_transformer_block_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_transformer_block_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Rounding.h over all 2^32 FP32 inputs (host, compiled and JIT kernels, every target, both rounding modes). Too long
# for thor_tests, which runs a sample of the same check (test/Utilities/Common/RoundingKernelTest.cu).
add_executable(thor_rounding_exhaustive_test EXCLUDE_FROM_ALL
        benchmarks/RoundingExhaustiveTest.cu
        test/Utilities/Common/RoundingJitCompile.cpp
)
thor_apply_linker_settings(thor_rounding_exhaustive_test)
thor_enable_release_no_semantic_interposition(thor_rounding_exhaustive_test)
target_link_libraries(thor_rounding_exhaustive_test PRIVATE Thor GTest::gtest_main ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_rounding_exhaustive_test PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_rounding_exhaustive_test PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_rounding_exhaustive_test PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# The dense optimizer update (Optimizer::updateWeights) on 16-bit weights: BF16 weights (stochastic rounding)
# against FP16 weights (rounding to nearest), the same bytes (host code only).
add_executable(thor_optimizer_update_benchmark EXCLUDE_FROM_ALL
        benchmarks/OptimizerUpdateBenchmark.cpp
)
thor_apply_linker_settings(thor_optimizer_update_benchmark)
thor_enable_release_host_lto(thor_optimizer_update_benchmark)
thor_enable_release_no_semantic_interposition(thor_optimizer_update_benchmark)
target_link_libraries(thor_optimizer_update_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_optimizer_update_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_optimizer_update_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_optimizer_update_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# What Utilities/Common/Rounding.h ("thor/Rounding.h") costs a JIT compile, and emitted fused kernels' compile times
# for scale (host code only).
add_executable(thor_rounding_jit_compile_benchmark EXCLUDE_FROM_ALL
        benchmarks/RoundingJitCompileBenchmark.cpp
)
thor_apply_linker_settings(thor_rounding_jit_compile_benchmark)
thor_enable_release_host_lto(thor_rounding_jit_compile_benchmark)
thor_enable_release_no_semantic_interposition(thor_rounding_jit_compile_benchmark)
target_link_libraries(thor_rounding_jit_compile_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_rounding_jit_compile_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_rounding_jit_compile_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_rounding_jit_compile_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Sparse categorical cross-entropy with logits (the language-model loss) against a copy and cuDNN's softmax (host
# code only).
add_executable(thor_sparse_cross_entropy_benchmark EXCLUDE_FROM_ALL
        benchmarks/SparseCrossEntropyBenchmark.cpp
)
thor_apply_linker_settings(thor_sparse_cross_entropy_benchmark)
thor_enable_release_host_lto(thor_sparse_cross_entropy_benchmark)
thor_enable_release_no_semantic_interposition(thor_sparse_cross_entropy_benchmark)
target_link_libraries(thor_sparse_cross_entropy_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_sparse_cross_entropy_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_sparse_cross_entropy_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_sparse_cross_entropy_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Categorical cross-entropy with dense labels: the fused loss on the logits (CategoricalCrossEntropy's), against cuDNN's
# softmax and a device copy (host code only).
add_executable(thor_cross_entropy_benchmark EXCLUDE_FROM_ALL
        benchmarks/CrossEntropyBenchmark.cpp
)
thor_apply_linker_settings(thor_cross_entropy_benchmark)
thor_enable_release_host_lto(thor_cross_entropy_benchmark)
thor_enable_release_no_semantic_interposition(thor_cross_entropy_benchmark)
target_link_libraries(thor_cross_entropy_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_cross_entropy_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_cross_entropy_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_cross_entropy_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
)

# Concatenate benchmark contains a small CUDA cache-eviction kernel while keeping
# the requested .cpp filename. Compile the translation unit as CUDA.
set_source_files_properties(benchmarks/ConcatenateBenchmark.cpp PROPERTIES LANGUAGE CUDA)
add_executable(thor_concatenate_benchmark EXCLUDE_FROM_ALL
        benchmarks/ConcatenateBenchmark.cpp
)
thor_apply_linker_settings(thor_concatenate_benchmark)
thor_enable_release_no_semantic_interposition(thor_concatenate_benchmark)
target_link_libraries(thor_concatenate_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_concatenate_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_concatenate_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_concatenate_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

# Ragged primitive benchmark contains a small CUDA cache-eviction kernel while keeping
# the requested .cpp filename. Compile the translation unit as CUDA.
set_source_files_properties(benchmarks/RaggedPrimitiveBenchmark.cpp PROPERTIES LANGUAGE CUDA)
add_executable(thor_ragged_primitive_benchmark EXCLUDE_FROM_ALL
        benchmarks/RaggedPrimitiveBenchmark.cpp
)
thor_apply_linker_settings(thor_ragged_primitive_benchmark)
thor_enable_release_no_semantic_interposition(thor_ragged_primitive_benchmark)
target_link_libraries(thor_ragged_primitive_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_ragged_primitive_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_ragged_primitive_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_ragged_primitive_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

add_executable(thor_type_converter_benchmark EXCLUDE_FROM_ALL
        benchmarks/TypeConverterBenchmark.cu
)
thor_apply_linker_settings(thor_type_converter_benchmark)
# This target contains a CUDA translation unit. Do not apply Thor's host-only IPO
# helper here because target-wide IPO would also enable CUDA device LTO without
# the matching device-link configuration.
thor_enable_release_no_semantic_interposition(thor_type_converter_benchmark)
target_link_libraries(thor_type_converter_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_type_converter_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_type_converter_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_type_converter_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

# The FP8 RK cold-L2 census and ranker training sweep (benchmarks/FP8_RETAINED_COLD_L2_SWEEP.md): the production
# physical launches and FP32 continuations.
add_executable(thor_fp8_retained_cold_l2_sweep EXCLUDE_FROM_ALL
        benchmarks/Fp8RetainedColdL2Sweep.cpp)
thor_apply_linker_settings(thor_fp8_retained_cold_l2_sweep)
target_link_libraries(thor_fp8_retained_cold_l2_sweep PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_fp8_retained_cold_l2_sweep PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# FP8 R / KR production audit against line rate (cold L2 per sample).
add_executable(thor_fp8_dense_site_audit EXCLUDE_FROM_ALL
        benchmarks/Fp8DenseSiteAudit.cpp)
thor_apply_linker_settings(thor_fp8_dense_site_audit)
target_link_libraries(thor_fp8_dense_site_audit PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_fp8_dense_site_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# R / KR training sweep: every KR shape (the production list and its neighbours) at seeded random and grid sites,
# interleaved cold-L2 timing (the KR counterpart of thor_fp8_retained_cold_l2_sweep --training).
add_executable(thor_fp8_kr_training_sweep EXCLUDE_FROM_ALL
        benchmarks/Fp8KRTrainingSweep.cpp)
thor_apply_linker_settings(thor_fp8_kr_training_sweep)
target_link_libraries(thor_fp8_kr_training_sweep PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_fp8_kr_training_sweep PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Production stamps of any dtype at dense R / KR / RK sites, timed cold against the copy curve (TB/s): the baseline
# and before / after check of a change to a dtype's kernels or selection (Reduction/README.md, section 8).
add_executable(thor_dense_production_audit EXCLUDE_FROM_ALL
        benchmarks/DenseProductionAudit.cpp)
thor_apply_linker_settings(thor_dense_production_audit)
target_link_libraries(thor_dense_production_audit PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_dense_production_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Several separate runs of reduced axes: one joined pass (Joined/JoinedReduction.h) against a pass a run and what the bytes
# cost to move (TB/s, cold L2), and which of them the reducer takes.
add_executable(thor_joined_reduction_benchmark EXCLUDE_FROM_ALL
        benchmarks/JoinedReductionBenchmark.cpp)
thor_apply_linker_settings(thor_joined_reduction_benchmark)
target_link_libraries(thor_joined_reduction_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_joined_reduction_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Production SegmentedReducer / SegmentedArgReducer stamps under every distribution of segment lengths, timed cold
# against the copy curve (TB/s).
add_executable(thor_ragged_reduction_audit EXCLUDE_FROM_ALL
        benchmarks/RaggedReductionAudit.cpp)
thor_apply_linker_settings(thor_ragged_reduction_audit)
target_link_libraries(thor_ragged_reduction_audit PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_ragged_reduction_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Production Reducer stamps of non-dense views (cases A-H; the refused ones as the two parts a caller runs), timed
# cold against the copy curve and the dense stamp of the same bytes or a gather reference kernel.
add_executable(thor_view_reduction_audit EXCLUDE_FROM_ALL
        benchmarks/ViewReductionAudit.cu)
thor_apply_linker_settings(thor_view_reduction_audit)
set_target_properties(thor_view_reduction_audit PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_link_libraries(thor_view_reduction_audit PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_view_reduction_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Thor's dense copy of strided spans per layout class (benchmarks/DenseCopyAudit.cu, dense_copy_audit.py).
add_executable(thor_dense_copy_audit EXCLUDE_FROM_ALL
        benchmarks/DenseCopyAudit.cu)
thor_apply_linker_settings(thor_dense_copy_audit)
set_target_properties(thor_dense_copy_audit PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_link_libraries(thor_dense_copy_audit PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_dense_copy_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Fused-expression census contains a small CUDA cache-eviction kernel while
# executing production Thor fused kernels for all timed work.  Keep the target
# out of the default build, like the other performance census executables.
set_source_files_properties(benchmarks/FusedKernelCensus.cpp PROPERTIES LANGUAGE CUDA)
add_executable(thor_fused_kernel_census EXCLUDE_FROM_ALL
        benchmarks/FusedKernelCensus.cpp
)
thor_apply_linker_settings(thor_fused_kernel_census)
thor_enable_release_no_semantic_interposition(thor_fused_kernel_census)
target_link_libraries(thor_fused_kernel_census PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
# FusedKernelCensus queries attributes of the NVRTC-loaded CUfunction via
# the CUDA driver API (cuFuncGetAttribute/cuGetError*).  libcudart does
# not provide those symbols, so link the driver import target explicitly.
# Keep this benchmark-local rather than adding the driver to Thor's common
# CUDA link set, which would unnecessarily affect library/wheel consumers.
target_link_libraries(thor_fused_kernel_census PRIVATE CUDA::cuda_driver)
target_link_libraries(thor_fused_kernel_census PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fused_kernel_census PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fused_kernel_census PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        # Benchmark-only cache-control code stays optimized in Debug; the timed
        # kernels themselves come from the Thor library configuration.
        $<$<CONFIG:Debug>:-O3>
)

add_executable(thor_einsum_benchmark EXCLUDE_FROM_ALL
        benchmarks/EinsumBenchmark.cpp
)
thor_apply_linker_settings(thor_einsum_benchmark)
thor_enable_release_host_lto(thor_einsum_benchmark)
thor_enable_release_no_semantic_interposition(thor_einsum_benchmark)
target_link_libraries(thor_einsum_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_einsum_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_einsum_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_einsum_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_expression_einsum_benchmark EXCLUDE_FROM_ALL
        benchmarks/ExpressionEinsumBenchmark.cpp
)
thor_apply_linker_settings(thor_expression_einsum_benchmark)
thor_enable_release_host_lto(thor_expression_einsum_benchmark)
thor_enable_release_no_semantic_interposition(thor_expression_einsum_benchmark)
target_link_libraries(thor_expression_einsum_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_expression_einsum_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_expression_einsum_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_expression_einsum_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_gemm_selection_benchmark EXCLUDE_FROM_ALL
        benchmarks/GemmSelectionBenchmark.cpp
)
thor_apply_linker_settings(thor_gemm_selection_benchmark)
target_link_libraries(thor_gemm_selection_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_gemm_selection_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_gemm_selection_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_gemm_selection_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_convolution_selection_benchmark EXCLUDE_FROM_ALL
        benchmarks/ConvolutionSelectionBenchmark.cpp
)
thor_apply_linker_settings(thor_convolution_selection_benchmark)
target_link_libraries(thor_convolution_selection_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_convolution_selection_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_convolution_selection_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_convolution_selection_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_attention_selection_benchmark EXCLUDE_FROM_ALL
        benchmarks/AttentionSelectionBenchmark.cpp
)
thor_apply_linker_settings(thor_attention_selection_benchmark)
target_link_libraries(thor_attention_selection_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_attention_selection_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_attention_selection_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_attention_selection_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_library_support_probe EXCLUDE_FROM_ALL
        benchmarks/LibrarySupportProbe.cpp
)
thor_isolate_cudnn_frontend_json(benchmarks/LibrarySupportProbe.cpp)
thor_apply_linker_settings(thor_library_support_probe)
target_link_libraries(thor_library_support_probe PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_library_support_probe PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_library_support_probe PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_library_support_probe PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_expression_split_benchmark EXCLUDE_FROM_ALL
        benchmarks/ExpressionSplitBenchmark.cpp
)
thor_apply_linker_settings(thor_expression_split_benchmark)
target_link_libraries(thor_expression_split_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_expression_split_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_expression_split_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_expression_split_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_dropout_benchmark EXCLUDE_FROM_ALL
        benchmarks/DropOutBenchmark.cpp
)
thor_apply_linker_settings(thor_dropout_benchmark)
target_link_libraries(thor_dropout_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_dropout_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_dropout_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_dropout_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# What pooling costs on cuDNN's legacy pooling API (as the Pooling layer called it), on Thor's pooling kernels and as the
# expression the layer stamps, against what its bytes cost to move, at public models' pooling shapes.
add_executable(thor_pooling_benchmark EXCLUDE_FROM_ALL
        benchmarks/PoolingBenchmark.cpp
        benchmarks/PoolingPrototypeKernels.cu
)
thor_apply_linker_settings(thor_pooling_benchmark)
# A CUDA translation unit: no host-only IPO (it would enable CUDA device LTO without the device-link configuration).
thor_enable_release_no_semantic_interposition(thor_pooling_benchmark)
target_link_libraries(thor_pooling_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_pooling_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_pooling_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_pooling_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
)

# What a nearest upsampling by whole factors costs as the expressions the tree has (a broadcast between two reshapes, and
# its gradient on the reducer), against what its bytes cost to move: the measurement in front of an Upsample layer.
add_executable(thor_upsampling_benchmark EXCLUDE_FROM_ALL
        benchmarks/UpsamplingBenchmark.cpp
)
thor_apply_linker_settings(thor_upsampling_benchmark)
target_link_libraries(thor_upsampling_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_upsampling_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_upsampling_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_upsampling_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# Places networks and says what fusing their kernels across layers saves, and what keeps the others apart. Runs none.
add_executable(thor_fusion_census EXCLUDE_FROM_ALL
        benchmarks/FusionCensusBenchmark.cpp
)
thor_apply_linker_settings(thor_fusion_census)
target_link_libraries(thor_fusion_census PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_fusion_census PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fusion_census PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fusion_census PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_conv1d_benchmark EXCLUDE_FROM_ALL
        benchmarks/Convolution1dBenchmark.cpp
)
thor_apply_linker_settings(thor_conv1d_benchmark)
target_link_libraries(thor_conv1d_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_conv1d_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_conv1d_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_conv1d_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# The NCW and the channels-last direct conv1d kernels side by side, on the same rows in one run.
add_executable(thor_conv1d_kernel_compare EXCLUDE_FROM_ALL
        benchmarks/Conv1dKernelComparison.cpp
)
thor_apply_linker_settings(thor_conv1d_kernel_compare)
target_link_libraries(thor_conv1d_kernel_compare PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_conv1d_kernel_compare PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_conv1d_kernel_compare PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_conv1d_kernel_compare PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# The direct depthwise kernels of rank 2 and 3, kernel by kernel, on the production benchmark's depthwise shapes.
add_executable(thor_convnd_kernel_benchmark EXCLUDE_FROM_ALL
        benchmarks/ConvNdKernelBenchmark.cpp
)
thor_apply_linker_settings(thor_convnd_kernel_benchmark)
target_link_libraries(thor_convnd_kernel_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_convnd_kernel_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_convnd_kernel_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_convnd_kernel_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# Thor's norm kernels (LayerNorm, RMSNorm, AdaptiveLayerNorm, BatchNorm, InstanceNorm) over a wide sweep of shapes and
# types, each pass against the device's copy rate at the same tensor size, to find the weak points. Measures only.
add_executable(thor_norm_sweep_benchmark EXCLUDE_FROM_ALL
        benchmarks/NormSweepBenchmark.cpp
)
thor_apply_linker_settings(thor_norm_sweep_benchmark)
thor_enable_release_no_semantic_interposition(thor_norm_sweep_benchmark)
target_link_libraries(thor_norm_sweep_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_norm_sweep_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_norm_sweep_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_norm_sweep_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# The kernel stitcher on the direct convolutions: the operations after one (activation, batch normalization, a skip add)
# fused into its kernel or not, against the convolution and then Thor's kernels for the rest.
add_executable(thor_fused_convolution_benchmark EXCLUDE_FROM_ALL
        benchmarks/FusedConvolutionBenchmark.cpp
)
thor_apply_linker_settings(thor_fused_convolution_benchmark)
target_link_libraries(thor_fused_convolution_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_fused_convolution_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fused_convolution_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fused_convolution_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# What fusing a reducer with the pointwise kernel before it could give (element-wise losses, metrics), on kernels of the
# benchmark's own, against the expression's kernel and then Thor's Reducer.
add_executable(thor_fused_reduction_benchmark EXCLUDE_FROM_ALL
        benchmarks/FusedReductionBenchmark.cpp
)
thor_apply_linker_settings(thor_fused_reduction_benchmark)
target_link_libraries(thor_fused_reduction_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_fused_reduction_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fused_reduction_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fused_reduction_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# The block-quantizing epilogue (FP8 by the block of 32 with a scale a block, for the FP8 GEMMs) beside what moving its
# bytes costs.
add_executable(thor_fp8_block_store_benchmark EXCLUDE_FROM_ALL
        benchmarks/Fp8BlockStoreBenchmark.cpp
)
thor_apply_linker_settings(thor_fp8_block_store_benchmark)
target_link_libraries(thor_fp8_block_store_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_fp8_block_store_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fp8_block_store_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fp8_block_store_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# FP16 GEMMs under tensor-wide, delayed scales (Utilities/Expression/Fp16TensorScale.h): the operand's store beside what
# moving its bytes costs, the GEMM beside BF16's and TF32's, and each precision's error.
add_executable(thor_fp16_tensor_scale_benchmark EXCLUDE_FROM_ALL
        benchmarks/Fp16TensorScaleBenchmark.cpp
)
thor_apply_linker_settings(thor_fp16_tensor_scale_benchmark)
target_link_libraries(thor_fp16_tensor_scale_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_fp16_tensor_scale_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fp16_tensor_scale_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fp16_tensor_scale_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# Thor's normal CDF (thor/Math.h) against CUDA's normcdff: accuracy over every FP32 input, and GELU's cost with each.
add_executable(thor_normcdf_benchmark EXCLUDE_FROM_ALL
        benchmarks/NormalCdfBenchmark.cpp
)
thor_apply_linker_settings(thor_normcdf_benchmark)
target_link_libraries(thor_normcdf_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_normcdf_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_normcdf_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_normcdf_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# Whether the device's packed FP32 multiply-add (PTX fma.rn.f32x2) compiles, and its rate against the scalar one's.
add_executable(thor_packed_fp32_probe EXCLUDE_FROM_ALL
        benchmarks/PackedFp32Probe.cpp
)
thor_apply_linker_settings(thor_packed_fp32_probe)
target_link_libraries(thor_packed_fp32_probe PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_packed_fp32_probe PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_packed_fp32_probe PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_packed_fp32_probe PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# A standalone reproducer for NVIDIA: cuDNN's FP8 attention forward asked for an ALiBi mask, against CPU references with
# and without ALiBi. It uses only CUDA, cuDNN and cuDNN Frontend (no Thor), so the source can be sent on its own.
add_executable(thor_cudnn_fp8_alibi_repro EXCLUDE_FROM_ALL
        benchmarks/nvidia_repro/CudnnFp8AlibiRepro.cpp
)
thor_apply_linker_settings(thor_cudnn_fp8_alibi_repro)
target_compile_features(thor_cudnn_fp8_alibi_repro PRIVATE cxx_std_20)
target_include_directories(thor_cudnn_fp8_alibi_repro SYSTEM PRIVATE ${THOR_CUDA_INCLUDE_DIRS})
target_link_libraries(thor_cudnn_fp8_alibi_repro PRIVATE
        ${THOR_CUDA_LINK_LIBRARIES} nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
target_compile_options(thor_cudnn_fp8_alibi_repro PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# A standalone reproducer for NVIDIA: cuDNN's FP16 attention forward and backward with an additive bias broadcast over
# any of [B, H, Sq, Skv], in FP16 or FP32, packed / zero-stride / dense, with every dBias form, against a CPU reference.
add_executable(thor_cudnn_bias_broadcast_repro EXCLUDE_FROM_ALL
        benchmarks/nvidia_repro/CudnnBiasBroadcastRepro.cpp
)
thor_apply_linker_settings(thor_cudnn_bias_broadcast_repro)
target_compile_features(thor_cudnn_bias_broadcast_repro PRIVATE cxx_std_20)
target_include_directories(thor_cudnn_bias_broadcast_repro SYSTEM PRIVATE ${THOR_CUDA_INCLUDE_DIRS})
target_link_libraries(thor_cudnn_bias_broadcast_repro PRIVATE
        ${THOR_CUDA_LINK_LIBRARIES} nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
target_compile_options(thor_cudnn_bias_broadcast_repro PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# The Convolution1d/2d/3d layers as production stamps them: placed networks per row, their own plans timed cold.
add_executable(thor_conv_production_benchmark EXCLUDE_FROM_ALL
        benchmarks/ConvolutionProductionBenchmark.cpp
        # The rivets that make the layer compute dX are test-only API layers.
        test/DeepLearning/Api/Helpers/GradientRivet.cpp
)
thor_apply_linker_settings(thor_conv_production_benchmark)
target_link_libraries(thor_conv_production_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_conv_production_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_conv_production_benchmark PRIVATE PkgConfig::LIBURING)
# The ragged rows feed their row offsets through StampedNetwork's test accessor, as thor_tests does.
target_compile_definitions(thor_conv_production_benchmark PRIVATE THOR_GTEST)
target_compile_options(thor_conv_production_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# The convolutional layers of public models (benchmarks/PublicModels.h), each as its network runs it against the least time
# its work could take, ranked by what the gaps are of each model.
add_executable(thor_model_gap_benchmark EXCLUDE_FROM_ALL
        benchmarks/ModelGapBenchmark.cpp
        # The rivets that make the layer compute dX are test-only API layers.
        test/DeepLearning/Api/Helpers/GradientRivet.cpp
)
thor_apply_linker_settings(thor_model_gap_benchmark)
target_link_libraries(thor_model_gap_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_model_gap_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_model_gap_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_model_gap_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# Two FullyConnected layers, BF16 against block-scaled FP8 (self-quantizing, with stored copies, FP8 forward only).
add_executable(thor_fp8_fc_benchmark EXCLUDE_FROM_ALL
        benchmarks/Fp8FullyConnectedBenchmark.cpp
)
thor_apply_linker_settings(thor_fp8_fc_benchmark)
target_link_libraries(thor_fp8_fc_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_fp8_fc_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_fp8_fc_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_fp8_fc_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_einsum_exact_planner_benchmark EXCLUDE_FROM_ALL
        benchmarks/EinsumExactPlannerBenchmark.cpp
)
thor_apply_linker_settings(thor_einsum_exact_planner_benchmark)
thor_enable_release_host_lto(thor_einsum_exact_planner_benchmark)
thor_enable_release_no_semantic_interposition(thor_einsum_exact_planner_benchmark)
target_link_libraries(thor_einsum_exact_planner_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_einsum_exact_planner_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_einsum_exact_planner_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_einsum_exact_planner_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_einsum_planner_scalability_benchmark EXCLUDE_FROM_ALL
        benchmarks/EinsumPlannerScalabilityBenchmark.cpp
)
thor_apply_linker_settings(thor_einsum_planner_scalability_benchmark)
thor_enable_release_host_lto(thor_einsum_planner_scalability_benchmark)
thor_enable_release_no_semantic_interposition(thor_einsum_planner_scalability_benchmark)
target_link_libraries(thor_einsum_planner_scalability_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_einsum_planner_scalability_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_einsum_planner_scalability_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_einsum_planner_scalability_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_einsum_multi_operand_execution_benchmark EXCLUDE_FROM_ALL
        benchmarks/EinsumMultiOperandExecutionBenchmark.cpp
)
thor_apply_linker_settings(thor_einsum_multi_operand_execution_benchmark)
thor_enable_release_host_lto(thor_einsum_multi_operand_execution_benchmark)
thor_enable_release_no_semantic_interposition(thor_einsum_multi_operand_execution_benchmark)
target_link_libraries(thor_einsum_multi_operand_execution_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_einsum_multi_operand_execution_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_einsum_multi_operand_execution_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_einsum_multi_operand_execution_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

add_executable(thor_einsum_primitive_cost_benchmark EXCLUDE_FROM_ALL
        benchmarks/EinsumPrimitiveCostCalibrationBenchmark.cpp
)
thor_apply_linker_settings(thor_einsum_primitive_cost_benchmark)
thor_enable_release_host_lto(thor_einsum_primitive_cost_benchmark)
thor_enable_release_no_semantic_interposition(thor_einsum_primitive_cost_benchmark)
target_link_libraries(thor_einsum_primitive_cost_benchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_link_libraries(thor_einsum_primitive_cost_benchmark PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(thor_einsum_primitive_cost_benchmark PRIVATE PkgConfig::LIBURING)
target_compile_options(thor_einsum_primitive_cost_benchmark PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
        $<$<CONFIG:Debug>:-O0 -ggdb>
)

# ============================================================
# Install & Export for find_package()
# ============================================================
if (NOT DEFINED SKBUILD_PROJECT_NAME)
    install(TARGETS Thor
            EXPORT ThorTargets
            LIBRARY DESTINATION lib
            ARCHIVE DESTINATION lib
            RUNTIME DESTINATION bin
            INCLUDES DESTINATION include
    )
    install(FILES
            "${CMAKE_BINARY_DIR}/generated/Thor.h"
            "${CMAKE_BINARY_DIR}/generated/ThorVersion.h"
            DESTINATION include
    )

    install(EXPORT ThorTargets
            FILE ThorTargets.cmake
            NAMESPACE Thor::
            DESTINATION lib/cmake/Thor
    )

    install(FILES
            ${CMAKE_BINARY_DIR}/ThorConfig.cmake
            ${CMAKE_BINARY_DIR}/ThorConfigVersion.cmake
            DESTINATION lib/cmake/Thor
    )
elseif (NOT _thor_python_kernel_wheel_sm STREQUAL "")
    # Kernel distributions intentionally carry a complete single-SM libThor.so.
    # Keeping the existing Thor ABI intact makes this first packaging split a
    # distribution/install change rather than a CUDA plugin refactor.
    install(TARGETS Thor
            LIBRARY DESTINATION "thor_cuda_kernels/sm${_thor_python_kernel_wheel_sm}"
            COMPONENT thor_cuda_kernel_backend
    )
endif ()

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
        ${CMAKE_BINARY_DIR}/ThorConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY AnyNewerVersion
)

configure_package_config_file(
        ${CMAKE_SOURCE_DIR}/cmake/ThorConfig.cmake.in
        ${CMAKE_BINARY_DIR}/ThorConfig.cmake
        INSTALL_DESTINATION lib/cmake/Thor
)

include(CheckCXXCompilerFlag)

check_cxx_compiler_flag("-msse4.2" HAS_MSSE42)
if (HAS_MSSE42)
    set_source_files_properties(
            Utilities/TarFile/Crc32c.cpp
            PROPERTIES COMPILE_OPTIONS "-msse4.2"
    )
endif ()

# ============================================================
# Build the header generation tool
# ============================================================
add_executable(createMasterHeader buildTools/createMasterHeader.cpp)
set_target_properties(createMasterHeader PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/buildTools
)

# ============================================================
# Generate headerlist.txt
# ============================================================
# The umbrella header depends only on the set of public headers, not on every
# C++/CUDA source file.  Keeping headerlist.txt as a configure-time file avoids
# rewriting generated/Thor.h after ordinary .cpp/.cu edits, which otherwise
# causes broad rebuilds of files that include Thor.h.
# The generated umbrella header is rooted exclusively in Thor's supported
# application-facing API tree. Implementation and Utilities headers may still
# be transitively required by individual API headers until their PIMPL/internal
# migrations are complete, but merely adding an internal header must never make
# it a top-level Thor.h export.
set(THOR_PUBLIC_HEADER_ROOTS
        "${CMAKE_SOURCE_DIR}/DeepLearning/Api"
)

set(THOR_PUBLIC_HEADERS "")
foreach (_thor_public_header_root IN LISTS THOR_PUBLIC_HEADER_ROOTS)
    file(GLOB_RECURSE _thor_public_root_headers CONFIGURE_DEPENDS
            "${_thor_public_header_root}/*.h"
    )
    list(APPEND THOR_PUBLIC_HEADERS ${_thor_public_root_headers})
endforeach ()
list(REMOVE_DUPLICATES THOR_PUBLIC_HEADERS)

set(_thor_headerlist_entries "")
foreach (_thor_header IN LISTS THOR_PUBLIC_HEADERS)
    file(RELATIVE_PATH _thor_rel_header "${CMAKE_SOURCE_DIR}" "${_thor_header}")
    list(APPEND _thor_headerlist_entries "./${_thor_rel_header}")
endforeach ()
list(SORT _thor_headerlist_entries)

set(_thor_headerlist_contents "")
foreach (_thor_header IN LISTS _thor_headerlist_entries)
    string(APPEND _thor_headerlist_contents "${_thor_header}\n")
endforeach ()

set(_thor_headerlist_path "${CMAKE_BINARY_DIR}/headerlist.txt")
set(_thor_write_headerlist TRUE)
if (EXISTS "${_thor_headerlist_path}")
    file(READ "${_thor_headerlist_path}" _thor_existing_headerlist)
    if (_thor_existing_headerlist STREQUAL _thor_headerlist_contents)
        set(_thor_write_headerlist FALSE)
    endif ()
endif ()

if (_thor_write_headerlist)
    file(WRITE "${_thor_headerlist_path}" "${_thor_headerlist_contents}")
endif ()

# ============================================================
# Generate Thor.h from headerlist.txt
# ============================================================
add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/generated/Thor.h
        COMMAND ${CMAKE_BINARY_DIR}/buildTools/createMasterHeader ${CMAKE_BINARY_DIR}/headerlist.txt
        DEPENDS createMasterHeader ${CMAKE_BINARY_DIR}/headerlist.txt
        COMMENT "Generating Thor.h from header list"
)

add_custom_target(ThorHeader ALL DEPENDS ${CMAKE_BINARY_DIR}/generated/Thor.h)
add_dependencies(Thor ThorHeader)
if (_thor_python_release_wheel_bundle)
    add_dependencies(ThorHostObjects ThorHeader)
    add_dependencies(ThorCudaSm89Objects ThorHeader)
    add_dependencies(ThorCudaSm120Objects ThorHeader)
    add_dependencies(ThorKernelSm89 ThorHeader)
endif ()

# Compile the public umbrella header from an install-shaped include directory.
# This target deliberately does not inherit Thor's source-tree include path.
# Thor.h directly exports only THOR_PUBLIC_HEADERS, but many API declarations
# still have transitive header dependencies elsewhere under DeepLearning and
# Utilities. Preserve those relative paths in the staged include tree exactly
# as a real header installation must do; staging a dependency does not make it
# a top-level Thor.h export.
set(THOR_INSTALLED_CONSUMER_INCLUDE_DIR
        "${CMAKE_BINARY_DIR}/installed-public-api-consumer/include")
set(THOR_INSTALLED_CONSUMER_HEADER_STAMP
        "${THOR_INSTALLED_CONSUMER_INCLUDE_DIR}/.headers-staged")
set(THOR_INSTALLED_CONSUMER_STAGE_SCRIPT
        "${CMAKE_SOURCE_DIR}/test/InstalledConsumer/StageThorHeaders.cmake")

file(GLOB_RECURSE THOR_INSTALLED_CONSUMER_DEPENDENCY_HEADERS CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/DeepLearning/*.h"
        "${CMAKE_SOURCE_DIR}/Utilities/*.h"
)
list(REMOVE_DUPLICATES THOR_INSTALLED_CONSUMER_DEPENDENCY_HEADERS)
list(SORT THOR_INSTALLED_CONSUMER_DEPENDENCY_HEADERS)

# Header content changes are covered by the direct dependencies below. Keep a
# separate manifest so adding or removing a header also invalidates the staged
# tree and removes any stale copied path.
set(_thor_installed_consumer_dependency_list_contents "")
foreach (_thor_header IN LISTS THOR_INSTALLED_CONSUMER_DEPENDENCY_HEADERS)
    file(RELATIVE_PATH _thor_rel_header "${CMAKE_SOURCE_DIR}" "${_thor_header}")
    string(APPEND _thor_installed_consumer_dependency_list_contents
            "${_thor_rel_header}\n")
endforeach ()
set(THOR_INSTALLED_CONSUMER_DEPENDENCY_LIST
        "${CMAKE_BINARY_DIR}/installed-public-api-consumer/header-dependencies.txt")
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/installed-public-api-consumer")
set(_thor_write_installed_consumer_dependency_list TRUE)
if (EXISTS "${THOR_INSTALLED_CONSUMER_DEPENDENCY_LIST}")
    file(READ "${THOR_INSTALLED_CONSUMER_DEPENDENCY_LIST}"
            _thor_existing_installed_consumer_dependency_list)
    if (_thor_existing_installed_consumer_dependency_list STREQUAL
            _thor_installed_consumer_dependency_list_contents)
        set(_thor_write_installed_consumer_dependency_list FALSE)
    endif ()
endif ()
if (_thor_write_installed_consumer_dependency_list)
    file(WRITE "${THOR_INSTALLED_CONSUMER_DEPENDENCY_LIST}"
            "${_thor_installed_consumer_dependency_list_contents}")
endif ()

add_custom_command(
        OUTPUT ${THOR_INSTALLED_CONSUMER_HEADER_STAMP}
        COMMAND ${CMAKE_COMMAND}
        -DTHOR_SOURCE_DIR=${CMAKE_SOURCE_DIR}
        -DTHOR_DESTINATION_DIR=${THOR_INSTALLED_CONSUMER_INCLUDE_DIR}
        -DTHOR_GENERATED_HEADER=${CMAKE_BINARY_DIR}/generated/Thor.h
        -DTHOR_VERSION_HEADER=${CMAKE_BINARY_DIR}/generated/ThorVersion.h
        -DTHOR_STAMP=${THOR_INSTALLED_CONSUMER_HEADER_STAMP}
        -P ${THOR_INSTALLED_CONSUMER_STAGE_SCRIPT}
        DEPENDS
        ${CMAKE_BINARY_DIR}/generated/Thor.h
        ${CMAKE_BINARY_DIR}/generated/ThorVersion.h
        ${THOR_INSTALLED_CONSUMER_DEPENDENCY_HEADERS}
        ${THOR_INSTALLED_CONSUMER_DEPENDENCY_LIST}
        ${THOR_INSTALLED_CONSUMER_STAGE_SCRIPT}
        COMMENT "Staging Thor headers for installed-consumer compile test"
        VERBATIM
)
add_custom_target(ThorInstalledConsumerHeaders ALL
        DEPENDS ${THOR_INSTALLED_CONSUMER_HEADER_STAMP}
)
add_library(thor_installed_public_api_consumer OBJECT
        test/InstalledConsumer/ThorPublicApiConsumer.cc
)
add_dependencies(thor_installed_public_api_consumer ThorInstalledConsumerHeaders)
target_include_directories(thor_installed_public_api_consumer PRIVATE
        ${THOR_INSTALLED_CONSUMER_INCLUDE_DIR}
)
foreach (_thor_cuda_include_dir IN LISTS THOR_CUDA_INCLUDE_DIRS)
    target_include_directories(thor_installed_public_api_consumer SYSTEM PRIVATE
            ${_thor_cuda_include_dir}
    )
endforeach ()
target_link_libraries(thor_installed_public_api_consumer PRIVATE
        OpenMP::OpenMP_CXX
        OpenSSL::Crypto
        LibArchive::LibArchive
        PkgConfig::LIBURING
        nlohmann_json::nlohmann_json
)
if (THOR_ONEDNN_TARGET)
    target_link_libraries(thor_installed_public_api_consumer PRIVATE
            ${THOR_ONEDNN_TARGET}
    )
endif ()
if (ZLIBNG_TARGET)
    target_link_libraries(thor_installed_public_api_consumer PRIVATE
            ${ZLIBNG_TARGET}
    )
endif ()
target_compile_definitions(thor_installed_public_api_consumer PRIVATE
        THOR_ENABLE_CPU_BACKEND=$<BOOL:${THOR_ENABLE_CPU_BACKEND}>
        $<$<CONFIG:Release>:THOR_RELEASE GDK_NVDIRECT _FILE_OFFSET_BITS=64>
        $<$<CONFIG:RelWithDebInfo>:THOR_RELEASE GDK_NVDIRECT _FILE_OFFSET_BITS=64>
        $<$<CONFIG:Debug>:THOR_DEBUG GDK_NVDIRECT _FILE_OFFSET_BITS=64>
)


option(THOR_BUILD_PYTHON "Build Python bindings" ON)
if (THOR_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

    execute_process(
            COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
            OUTPUT_VARIABLE nanobind_ROOT
            RESULT_VARIABLE _thor_nanobind_result
            ERROR_VARIABLE _thor_nanobind_error
            OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    if (NOT _thor_nanobind_result EQUAL 0)
        message(FATAL_ERROR
                "Failed to locate nanobind using Python executable:\n"
                "  ${Python_EXECUTABLE}\n"
                "stderr:\n"
                "${_thor_nanobind_error}\n"
                "Install nanobind into that Python environment."
        )
    endif ()

    list(APPEND CMAKE_PREFIX_PATH "${nanobind_ROOT}")
    find_package(nanobind CONFIG REQUIRED)

    add_subdirectory(bindings/python)

    if (TARGET thor_py_deps AND NOT DEFINED SKBUILD_PROJECT_NAME)
        add_dependencies(Thor thor_py_deps)
    endif ()
endif ()

# A normal `python -m build --wheel` of thor-cuda is Thor's complete wheel
# release build. CMake packages the two architecture backends from the same
# native object graph used to link _thor, so no SM is compiled a second time.
if (_thor_python_release_wheel_bundle)
    set(_thor_wheel_output_dir "$ENV{THOR_WHEEL_OUTPUT_DIR}")
    set(_thor_wheel_platform_tag "$ENV{THOR_WHEEL_PLATFORM_TAG}")
    if (_thor_wheel_output_dir STREQUAL "")
        message(FATAL_ERROR
                "thor-cuda release-wheel builds require THOR_WHEEL_OUTPUT_DIR from the Thor PEP 517 backend.")
    endif ()
    if (_thor_wheel_platform_tag STREQUAL "")
        message(FATAL_ERROR
                "thor-cuda release-wheel builds require THOR_WHEEL_PLATFORM_TAG from the Thor PEP 517 backend.")
    endif ()

    set(_thor_kernel_wheel_pack_script "${CMAKE_SOURCE_DIR}/cmake/PackThorKernelWheel.cmake")

    function(thor_add_kernel_sidecar_wheel sm backend_target distribution_name description)
        add_custom_target(thor_kernel_wheel_sm${sm}
                COMMAND ${CMAKE_COMMAND}
                -DTHOR_KERNEL_LIBRARY=$<TARGET_FILE:${backend_target}>
                -DTHOR_KERNEL_SM=${sm}
                -DTHOR_KERNEL_DISTRIBUTION=${distribution_name}
                -DTHOR_KERNEL_VERSION=${THOR_VERSION_FULL}
                -DTHOR_KERNEL_DESCRIPTION=${description}
                -DTHOR_WHEEL_PLATFORM_TAG=${_thor_wheel_platform_tag}
                -DTHOR_WHEEL_OUTPUT_DIR=${_thor_wheel_output_dir}
                -DTHOR_WHEEL_STAGE_ROOT=${CMAKE_BINARY_DIR}/kernel_wheel_stage
                -DTHOR_PYTHON_EXECUTABLE=${Python_EXECUTABLE}
                -DTHOR_LICENSE_FILE=${CMAKE_SOURCE_DIR}/LICENSE
                -P ${_thor_kernel_wheel_pack_script}
                DEPENDS ${backend_target} ${_thor_kernel_wheel_pack_script} ${CMAKE_SOURCE_DIR}/LICENSE
                COMMENT "Thor: packaging ${distribution_name} from the shared release-wheel build"
                VERBATIM
        )
    endfunction()

    thor_add_kernel_sidecar_wheel(
            89
            ThorKernelSm89
            thor-cuda-kernels-sm89
            "Thor CUDA native backend for NVIDIA sm_89 GPUs"
    )
    thor_add_kernel_sidecar_wheel(
            120
            Thor
            thor-cuda-kernels-sm120
            "Thor CUDA native backend for NVIDIA sm_120 GPUs"
    )

    # Pipeline architecture builds without ever compiling two SMs at once.
    # The next SM's CUDA compilation is released as soon as the previous SM's
    # CUDA objects (and the shared host objects needed by its backend) are
    # complete.  At that point the previous backend can device-link/link and
    # package its wheel while the next SM compiles in parallel:
    #
    #   stage 0: shared host + CUDA compile sm89
    #   stage 1: link/package sm89  ||  CUDA compile sm120
    #   stage 2: link/package sm120 ||  CUDA compile next SM (when added)
    #
    # A file-level completion stamp is intentional here.  Ninja's target-level
    # add_dependencies() ordering is weaker for source compilation, so making
    # the stamp depend on the actual object files provides the hard compile
    # barrier required to keep two SM CUDA compilations from overlapping.
    function(thor_pipeline_cuda_compile_after previous_sm previous_cuda_target next_sm next_cuda_target)
        set(_thor_compile_complete_stamp
                "${CMAKE_BINARY_DIR}/wheel_pipeline/sm${previous_sm}_compile_complete.stamp")
        add_custom_command(
                OUTPUT "${_thor_compile_complete_stamp}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/wheel_pipeline"
                COMMAND ${CMAKE_COMMAND} -E touch "${_thor_compile_complete_stamp}"
                DEPENDS
                $<TARGET_OBJECTS:ThorHostObjects>
                $<TARGET_OBJECTS:${previous_cuda_target}>
                COMMAND_EXPAND_LISTS
                COMMENT "Thor: sm${previous_sm} CUDA compile complete; releasing sm${next_sm} CUDA compile"
                VERBATIM
        )
        add_custom_target(thor_cuda_sm${previous_sm}_compile_complete
                DEPENDS "${_thor_compile_complete_stamp}")
        add_dependencies(${next_cuda_target} thor_cuda_sm${previous_sm}_compile_complete)
    endfunction()

    thor_pipeline_cuda_compile_after(89 ThorCudaSm89Objects 120 ThorCudaSm120Objects)

    # The compile barrier above is deliberately weaker than the stage barrier
    # below.  sm120 CUDA source compilation may overlap the complete sm89
    # backend tail (device-link, host link, and wheel packaging), but the sm120
    # backend itself must not begin its device-link/link until that previous
    # stage is fully complete.  Attaching the dependency to the final backend
    # target, rather than ThorCudaSm120Objects, keeps sm120 compilation free to
    # run while serializing the memory-heavy device-link operations.
    function(thor_pipeline_backend_after_wheel previous_sm previous_wheel_target next_sm next_backend_target)
        if (NOT TARGET ${previous_wheel_target})
            message(FATAL_ERROR
                    "Thor wheel pipeline: missing sm${previous_sm} wheel target '${previous_wheel_target}'")
        endif ()
        if (NOT TARGET ${next_backend_target})
            message(FATAL_ERROR
                    "Thor wheel pipeline: missing sm${next_sm} backend target '${next_backend_target}'")
        endif ()
        add_dependencies(${next_backend_target} ${previous_wheel_target})
    endfunction()

    thor_pipeline_backend_after_wheel(89 thor_kernel_wheel_sm89 120 Thor)

    set(_thor_release_wheel_dependencies
            _thor
            thor_kernel_wheel_sm89
            thor_kernel_wheel_sm120
    )
    if (TARGET thor_py_stubs_all)
        list(APPEND _thor_release_wheel_dependencies thor_py_stubs_all)
    endif ()
    add_custom_target(thor_release_wheels
            DEPENDS ${_thor_release_wheel_dependencies}
            COMMENT "Thor: complete wheel release set (thor-cuda + sm89 + sm120)"
    )

    # Auditwheel repair and publication happen after scikit-build-core has
    # finished creating the public thor-cuda wheel.  The PEP 517 build tree
    # is configured with tools from an isolated temporary environment, so it
    # is intentionally not reused for post-build release operations.  Invoke
    # cmake/ThorWheelRelease.cmake from the source tree instead.
endif ()

# For convenience, rebuild the python bindings before rebuilding the c++ tests
# when this configuration actually contains the Python extension. Kernel-wheel
# builds intentionally set THOR_BUILD_PYTHON=OFF and therefore have no _thor.
if (TARGET _thor)
    add_dependencies(thor_tests _thor)
endif ()

# Full materialization/broadcast gate: the C++ qualification above plus the ProductTransformer
# ragged FFN/encoder placement diagnostics that originally exposed the
# materialization/shape-boundary regression. Run pytest against the build-tree
# package so this target verifies the freshly built bindings rather than an
# unrelated installed wheel.
if (THOR_PYTHON_TESTS)
    add_custom_target(check-materialization-broadcast
            COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${CMAKE_BINARY_DIR}/bindings/python"
            "${Python_EXECUTABLE}" -m pytest -q
            "${CMAKE_SOURCE_DIR}/bindings/python/test/core/training/test_product_transformer_diagnostics.py"
            -k "test_product_transformer_ragged_ffn_fused_fc_postop_places_for_training or test_product_transformer_ragged_encoder_block_with_fused_residual_dropout_places_for_training"
            DEPENDS check-materialization-broadcast-cpp _thor
            USES_TERMINAL
            COMMENT "Thor: running the full materialization/broadcast gate including ProductTransformer diagnostics"
            VERBATIM
    )
else ()
    add_custom_target(check-materialization-broadcast
            DEPENDS check-materialization-broadcast-cpp
            COMMENT "Thor: running the materialization/broadcast gate (Python diagnostics disabled)"
    )
endif ()

# Optional, explicitly requested size probe for the four FP8 mode-local selector
# inventories.  Its generated translation units, objects and archive live entirely
# in the build directory.  It never changes Thor/ThorSelfContainedCudaObjects and is not ALL.
option(THOR_ENABLE_FP8_SELECTED_INVENTORY_SIZE_TARGET
       "Expose isolated compile target for FP8 selector-reachable first-stage kernel sizes" ON)
if (THOR_ENABLE_FP8_SELECTED_INVENTORY_SIZE_TARGET AND NOT _thor_python_release_wheel_bundle)
    find_program(_thor_fp8_inventory_python NAMES python3 REQUIRED)
    set(_thor_fp8_inventory_dir "${CMAKE_BINARY_DIR}/fp8-selected-inventory")
    set(_thor_fp8_inventory_script "${CMAKE_SOURCE_DIR}/benchmarks/fp8_selected_inventory_size.py")
    set(_thor_fp8_inventory_sources
            "${_thor_fp8_inventory_dir}/narrow.cu"
            "${_thor_fp8_inventory_dir}/onewindow.cu"
            "${_thor_fp8_inventory_dir}/aligned.cu"
            "${_thor_fp8_inventory_dir}/rotated.cu"
    )
    add_custom_command(
            OUTPUT ${_thor_fp8_inventory_sources} "${_thor_fp8_inventory_dir}/expected.json"
            COMMAND "${_thor_fp8_inventory_python}" "${_thor_fp8_inventory_script}"
                    generate --source "${CMAKE_SOURCE_DIR}" --out "${_thor_fp8_inventory_dir}"
            DEPENDS "${_thor_fp8_inventory_script}"
                    "${CMAKE_SOURCE_DIR}/benchmarks/fp8_accepted_pruning.csv"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Kernels/RKDeepRSmallK.cu"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Kernels/RKOneWindow.cu"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Kernels/RKAlignedK.cu"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Kernels/RKRuntimeK.cu"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/RK/Fp8/Fp8OneWindowSelector.h"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/RK/Fp8/Fp8DeepRSmallKSelector.h"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/RK/Fp8/Fp8AlignedKSelector.h"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/RK/Fp8/Fp8RuntimeKSelector.h"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/Rankers/Fp8GeometryRankerModel.h"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/RK/Fp8/Fp8RKSelector.h"
                    "${CMAKE_SOURCE_DIR}/Utilities/TensorOperations/Reduction/RK/Fp8/Fp8RKProductionCandidates.h"
            COMMENT "Generate isolated selector-reachable FP8 CUDA kernels"
            VERBATIM
    )
    add_library(thor_fp8_selected_inventory_objects OBJECT ${_thor_fp8_inventory_sources})
    set_target_properties(thor_fp8_selected_inventory_objects PROPERTIES
            EXCLUDE_FROM_ALL TRUE
            CUDA_STANDARD ${THOR_CUDA_CXX_STANDARD}
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
            CUDA_SEPARABLE_COMPILATION OFF
            POSITION_INDEPENDENT_CODE ON
            INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE
    )
    foreach (_prop IN ITEMS INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FEATURES)
        thor_copy_target_property(Thor thor_fp8_selected_inventory_objects ${_prop})
    endforeach ()
    # This measurement-only target extracts kernel definitions from larger CUDA
    # translation units and intentionally leaves many unrelated helpers unused.
    # Suppress NVCC's unused-entity diagnostic only here; Thor and all other
    # warnings-as-errors settings remain unchanged. This does not affect codegen.
    target_compile_options(thor_fp8_selected_inventory_objects PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=177>)
    if (THOR_CUDA_INCLUDE_DIRS)
        target_include_directories(thor_fp8_selected_inventory_objects SYSTEM PRIVATE ${THOR_CUDA_INCLUDE_DIRS})
    endif ()
    if (THOR_CUDA_STACK STREQUAL "python")
        set_property(TARGET thor_fp8_selected_inventory_objects PROPERTY CUDA_RUNTIME_LIBRARY None)
    endif ()
    add_library(thor_fp8_selected_inventory_archive STATIC
            $<TARGET_OBJECTS:thor_fp8_selected_inventory_objects>)
    set_target_properties(thor_fp8_selected_inventory_archive PROPERTIES
            EXCLUDE_FROM_ALL TRUE
            LINKER_LANGUAGE CXX
            ARCHIVE_OUTPUT_DIRECTORY "${_thor_fp8_inventory_dir}")
    add_custom_target(thor_fp8_selected_inventory_size
            COMMAND "${_thor_fp8_inventory_python}" "${_thor_fp8_inventory_script}"
                    analyze --archive "$<TARGET_FILE:thor_fp8_selected_inventory_archive>"
                    --out "${_thor_fp8_inventory_dir}/report"
                    --objects $<TARGET_OBJECTS:thor_fp8_selected_inventory_objects>
            DEPENDS thor_fp8_selected_inventory_archive
            COMMAND_EXPAND_LISTS VERBATIM
            COMMENT "Measure only compiled selector-reachable FP8 kernel device symbols"
    )

endif ()

# Standalone FP8 ARG key microbenchmark (load roofline vs packed-key ARG update) and SASS probe. Excluded from
# normal builds; contributes no kernel to the Thor library.
add_executable(thor_fp8_arg_key_microbenchmark EXCLUDE_FROM_ALL
        benchmarks/Fp8ArgKeyMicrobenchmark.cu)
thor_apply_linker_settings(thor_fp8_arg_key_microbenchmark)
set_target_properties(thor_fp8_arg_key_microbenchmark PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_link_libraries(thor_fp8_arg_key_microbenchmark PRIVATE Thor ${THOR_CUDA_LINK_LIBRARIES})
target_include_directories(thor_fp8_arg_key_microbenchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
