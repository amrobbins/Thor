cmake_minimum_required(VERSION 3.28)

# ---- Options ----
option(THOR_PYTHON_TESTS "Enable Python binding tests (pytest)" ON)
option(THOR_PYTHON_STUBS "Generate typing stubs via nanobind_add_stub()" ON)

# A normal source-tree build can keep the checked-in documentation stub snapshot
# synchronized automatically. Isolated scikit-build wheel builds deliberately do
# not mutate the source tree; the wheel itself still receives the generated stubs.
set(_thor_python_sync_docs_stubs_default OFF)
if (NOT DEFINED SKBUILD_PROJECT_NAME AND EXISTS "${CMAKE_SOURCE_DIR}/tools/docs/sync_api_stubs.py")
    set(_thor_python_sync_docs_stubs_default ON)
endif ()
option(THOR_PYTHON_SYNC_DOC_STUBS
        "Keep docs/_api_stubs/thor-stubs synchronized with generated Python stubs during source-tree builds"
        ${_thor_python_sync_docs_stubs_default}
)
unset(_thor_python_sync_docs_stubs_default)

# If ON (and not building under scikit-build-core), `cmake --build .` will also copy into the venv.
option(THOR_PYTHON_AUTO_INSTALL "Auto-install bindings into the project venv as part of the default build" ON)

# ---- Python interpreter (parent/root should have set Python3_EXECUTABLE to your .venv python) ----
#set(Python3_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "Mirror selected Python executable" FORCE)

# Determine site-packages paths for the chosen interpreter
execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_paths()['platlib'])"
        OUTPUT_VARIABLE THOR_PY_PLATLIB
        OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
        OUTPUT_VARIABLE THOR_PY_PURELIB
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "Thor: venv platlib = ${THOR_PY_PLATLIB}")
message(STATUS "Thor: venv purelib = ${THOR_PY_PURELIB}")

set(THOR_PY_PKG_NAME "thor")
set(THOR_PY_PKG_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/${THOR_PY_PKG_NAME}")
set(THOR_PY_PKG_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/${THOR_PY_PKG_NAME}")
set(THOR_PY_VENV_DIR "${THOR_PY_PLATLIB}/${THOR_PY_PKG_NAME}")
set(THOR_NSYS_LAUNCHER_PKG_NAME "thor_nsys_profile")
set(THOR_NSYS_LAUNCHER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/${THOR_NSYS_LAUNCHER_PKG_NAME}")
set(THOR_NSYS_LAUNCHER_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/${THOR_NSYS_LAUNCHER_PKG_NAME}")
set(THOR_NSYS_LAUNCHER_VENV_DIR "${THOR_PY_PURELIB}/${THOR_NSYS_LAUNCHER_PKG_NAME}")

# Distinguish local CMake installs from split-wheel runtime installs without
# requiring callers to set THOR_CUDA_BOOTSTRAP_SOURCE_TREE=1. The marker lives
# only in build/venv package trees, never in the checked-in package sources or
# the wheel install rules below.
set(_thor_py_dev_marker "${THOR_PY_PKG_BUILD_DIR}/.thor_source_tree_install")
set(_thor_py_dev_marker_install_command "")
if (NOT DEFINED SKBUILD_PROJECT_NAME)
    file(MAKE_DIRECTORY "${THOR_PY_PKG_BUILD_DIR}")
    file(WRITE "${_thor_py_dev_marker}" "Thor local CMake development install\n")
    set(_thor_py_dev_marker_install_command
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_thor_py_dev_marker}" "${THOR_PY_VENV_DIR}/.thor_source_tree_install"
    )
endif ()

file(GLOB_RECURSE THOR_PY_PKG_FILES CONFIGURE_DEPENDS
        "${THOR_PY_PKG_SRC_DIR}/*.py"
        "${THOR_PY_PKG_SRC_DIR}/py.typed"
        "${THOR_NSYS_LAUNCHER_SRC_DIR}/*.py"
)

# ---- Sync Python package into the build tree (so the built extension lives inside a real package dir) ----
add_custom_command(
        OUTPUT "${THOR_PY_PKG_BUILD_DIR}/.thor_pkg_sync.stamp"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_PY_PKG_BUILD_DIR}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_NSYS_LAUNCHER_BUILD_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${THOR_PY_PKG_SRC_DIR}" "${THOR_PY_PKG_BUILD_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${THOR_NSYS_LAUNCHER_SRC_DIR}" "${THOR_NSYS_LAUNCHER_BUILD_DIR}"
        COMMAND ${CMAKE_COMMAND} -E touch "${THOR_PY_PKG_BUILD_DIR}/.thor_pkg_sync.stamp"
        DEPENDS
        ${THOR_PY_PKG_FILES}
        COMMENT "Thor: syncing python package sources into build tree"
)
add_custom_target(thor_py_pkg_sync DEPENDS "${THOR_PY_PKG_BUILD_DIR}/.thor_pkg_sync.stamp")

# Runtime NVRTC JIT uses libnvrtc-builtins bundled headers installed into a
# writable cache directory at import/compile time. No CUDA Toolkit header tree is
# copied into the Python package or wheel.
add_custom_target(thor_py_nvrtc_headers)
add_dependencies(thor_py_nvrtc_headers thor_py_pkg_sync)

# ---- Collect all binding sources (C++ only) ----
file(GLOB_RECURSE THOR_PY_BIND_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

# ---- Build native extension: thor/_thor*.so ----
# NB_MODULE name in C++ must match this target name. :contentReference[oaicite:6]{index=6}
nanobind_add_module(_thor
        NB_STATIC
        ${THOR_PY_BIND_SOURCES}
)
thor_enable_release_host_lto(_thor)
thor_enable_release_no_semantic_interposition(_thor)
#target_link_options(_thor PRIVATE "LINKER:-rpath,\$ORIGIN")
# A source-tree install keeps the historical convenience copy of libThor.so next
# to the Python extension. Wheel builds no longer do: the public thor-cuda wheel
# contains the Python API/_thor extension, while libThor.so is delivered by the
# architecture-specific kernel distributions.
if (NOT DEFINED SKBUILD_PROJECT_NAME)
    install(TARGETS Thor
            LIBRARY DESTINATION thor
    )
elseif (NOT THOR_PYTHON_WHEEL_ARTIFACT STREQUAL "thor-cuda")
    message(FATAL_ERROR
            "bindings/python may only be configured for the thor-cuda wheel artifact; "
            "kernel wheel artifacts must build with THOR_BUILD_PYTHON=OFF.")
endif ()

add_dependencies(_thor thor_py_pkg_sync thor_py_nvrtc_headers)

target_link_libraries(_thor PRIVATE Thor)
target_compile_features(_thor PRIVATE cxx_std_23)

if (COMMAND thor_apply_linker_settings)
    thor_apply_linker_settings(_thor)
endif ()

# Put the built extension inside the build-tree package dir: <bin>/bindings/python/thor/_thor*.so
set_target_properties(_thor PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${THOR_PY_PKG_BUILD_DIR}"
        BUILD_RPATH "\$ORIGIN"
        INSTALL_RPATH "\$ORIGIN"
)

set(THOR_PYTHON_PACKAGE_DIR "thor")

# Install the zlib-ng runtime shared library next to the extension/libThor.so
get_target_property(_zng_type ${ZLIBNG_TARGET} TYPE)
if (_zng_type STREQUAL "SHARED_LIBRARY")
    install(TARGETS ${ZLIBNG_TARGET}
            LIBRARY DESTINATION ${THOR_PYTHON_PACKAGE_DIR}
            COMPONENT thor_cuda_python_wheel
    )
endif ()

target_include_directories(_thor PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)


# ---- venv install target: copy package + extension into .venv site-packages ----
# The extension links against libThor.so and uses $ORIGIN to find it. Keep the
# native library in the local venv in sync with _thor: an older adjacent copy
# may satisfy DT_NEEDED yet lack newer C++ symbols (e.g. Layer's vtable).
# Wheel builds use their separate install/package graph, not this dev target.
if (THOR_PYTHON_AUTO_INSTALL AND NOT DEFINED SKBUILD_PROJECT_NAME)
    add_custom_target(thor_py_install ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_PY_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_NSYS_LAUNCHER_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${THOR_PY_PKG_SRC_DIR}" "${THOR_PY_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${THOR_NSYS_LAUNCHER_SRC_DIR}" "${THOR_NSYS_LAUNCHER_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Thor>" "${THOR_PY_VENV_DIR}/"
            COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:_thor>" "${THOR_PY_VENV_DIR}/"
            ${_thor_py_dev_marker_install_command}
            DEPENDS _thor
            COMMENT "Thor: installing Python package + native extension into venv"
    )
else ()
    add_custom_target(thor_py_install
            COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_PY_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_NSYS_LAUNCHER_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${THOR_PY_PKG_SRC_DIR}" "${THOR_PY_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${THOR_NSYS_LAUNCHER_SRC_DIR}" "${THOR_NSYS_LAUNCHER_VENV_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Thor>" "${THOR_PY_VENV_DIR}/"
            COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:_thor>" "${THOR_PY_VENV_DIR}/"
            ${_thor_py_dev_marker_install_command}
            DEPENDS _thor
            COMMENT "Thor: installing Python package + native extension into venv"
    )
endif ()

# ---- Python deps from pyproject.toml, with a stamp file ----
# This is a local-development convenience target.  Do not run it from an
# isolated PEP 517/scikit-build wheel build: the backend has already installed
# the build requirements and dynamic runtime requirements, and the isolated
# interpreter is not guaranteed to expose `python -m pip` during the native
# build step.
set(_thor_python_install_deps_default ON)
if (DEFINED SKBUILD_PROJECT_NAME)
    set(_thor_python_install_deps_default OFF)
endif ()
option(THOR_PYTHON_INSTALL_DEPS
        "Install Python project/dev dependencies into the selected local interpreter before local tests"
        ${_thor_python_install_deps_default}
)

if (THOR_PYTHON_INSTALL_DEPS)
    set(THOR_PYPROJECT_TOML "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml")
    set(THOR_PY_DEPS_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/install_py_deps.py")
    set(THOR_PY_DEPS_STAMP "${CMAKE_CURRENT_BINARY_DIR}/thor_py_deps.stamp")

    # Generate a small helper script at configure time (no quoting issues at build time)
    file(WRITE "${THOR_PY_DEPS_SCRIPT}" [=[
import sys
import pathlib
import subprocess

try:
    import tomllib  # py3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # fallback if ever needed

def main() -> int:
    pyproject = pathlib.Path(sys.argv[1]).resolve()
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))

    deps = list(data.get("project", {}).get("dependencies", []))
    deps += list(data.get("project", {}).get("optional-dependencies", {}).get("dev", []))

    # Ensure pip tooling is current
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "pip", "setuptools", "wheel"])

    # Install deps (no build/install of the package itself)
    if deps:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *deps])

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
]=])

    add_custom_command(
            OUTPUT "${THOR_PY_DEPS_STAMP}"
            COMMAND "${Python_EXECUTABLE}" "${THOR_PY_DEPS_SCRIPT}" "${THOR_PYPROJECT_TOML}"
            COMMAND "${CMAKE_COMMAND}" -E touch "${THOR_PY_DEPS_STAMP}"
            DEPENDS "${THOR_PYPROJECT_TOML}"
            COMMENT "Thor: installing Python deps from pyproject.toml (dependencies + dev) into venv"
            VERBATIM
    )

    add_custom_target(thor_py_deps
            DEPENDS "${THOR_PY_DEPS_STAMP}"
    )
else ()
    add_custom_target(thor_py_deps
            COMMAND ${CMAKE_COMMAND} -E echo "Thor: skipping local Python dependency installation"
            VERBATIM
    )
endif ()

# ---- Stub generation ----
# Generates build-tree: <bin>/bindings/python/thor/_thor.pyi and py.typed marker if requested. :contentReference[oaicite:7]{index=7}
if (THOR_PYTHON_STUBS)
    nanobind_add_stub(
            thor_py_stub
            MODULE thor._thor
            OUTPUT "${THOR_PY_PKG_BUILD_DIR}/_thor.pyi"
            MARKER_FILE "${THOR_PY_PKG_BUILD_DIR}/py.typed"
            PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
            DEPENDS _thor
    )
    add_dependencies(thor_py_stub thor_py_pkg_sync)

    add_custom_target(thor_py_stub_install
            COMMAND ${CMAKE_COMMAND} -E copy "${THOR_PY_PKG_BUILD_DIR}/_thor.pyi" "${THOR_PY_VENV_DIR}/_thor.pyi"
            COMMAND ${CMAKE_COMMAND} -E copy "${THOR_PY_PKG_BUILD_DIR}/py.typed" "${THOR_PY_VENV_DIR}/py.typed"
            COMMAND ${CMAKE_COMMAND} -E copy "${THOR_PY_PKG_BUILD_DIR}/__init__.pyi" "${THOR_PY_VENV_DIR}/__init__.pyi"
            DEPENDS thor_py_stub
            COMMENT "Thor: installing generated stubs into venv"
    )

    # Generate stubs for the public wrapper modules so IDEs see thor.layers.*, etc.
    set(THOR_PY_PUBLIC_SUBMODULES activations constraints initializers layers losses metrics optimizers parameters physical random runtime training)
    set(THOR_PY_PUBLIC_NESTED_SUBMODULES
            losses.classification
            losses.detection
            losses.distribution
            losses.gan
            losses.metric_learning
            losses.ranking
            losses.segmentation
    )

    set(_thor_public_stub_targets "")
    foreach (_sm IN LISTS THOR_PY_PUBLIC_SUBMODULES)
        nanobind_add_stub(
                thor_py_stub_${_sm}
                MODULE thor.${_sm}
                OUTPUT "${THOR_PY_PKG_BUILD_DIR}/${_sm}/__init__.pyi"
                PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
                DEPENDS _thor
        )
        add_dependencies(thor_py_stub_${_sm} thor_py_pkg_sync)
        list(APPEND _thor_public_stub_targets thor_py_stub_${_sm})
    endforeach ()

    set(_thor_public_nested_stub_targets "")
    foreach (_sm IN LISTS THOR_PY_PUBLIC_NESTED_SUBMODULES)
        string(REPLACE "." "_" _sm_target "${_sm}")
        string(REPLACE "." "/" _sm_path "${_sm}")
        nanobind_add_stub(
                thor_py_stub_${_sm_target}
                MODULE thor.${_sm}
                OUTPUT "${THOR_PY_PKG_BUILD_DIR}/${_sm_path}/__init__.pyi"
                PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
                DEPENDS _thor
        )
        add_dependencies(thor_py_stub_${_sm_target} thor_py_pkg_sync)
        list(APPEND _thor_public_nested_stub_targets thor_py_stub_${_sm_target})
    endforeach ()

    # Install those wrapper stubs into the venv
    add_custom_target(thor_py_public_stub_install
            COMMAND ${CMAKE_COMMAND} -E echo "Thor: installing public submodule stubs into venv"
            DEPENDS ${_thor_public_stub_targets} ${_thor_public_nested_stub_targets}
    )

    foreach (_sm IN LISTS THOR_PY_PUBLIC_SUBMODULES)
        add_custom_command(TARGET thor_py_public_stub_install POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_PY_VENV_DIR}/${_sm}"
                COMMAND ${CMAKE_COMMAND} -E copy
                "${THOR_PY_PKG_BUILD_DIR}/${_sm}/__init__.pyi"
                "${THOR_PY_VENV_DIR}/${_sm}/__init__.pyi"
        )
    endforeach ()

    foreach (_sm IN LISTS THOR_PY_PUBLIC_NESTED_SUBMODULES)
        string(REPLACE "." "/" _sm_path "${_sm}")
        add_custom_command(TARGET thor_py_public_stub_install POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "${THOR_PY_VENV_DIR}/${_sm_path}"
                COMMAND ${CMAKE_COMMAND} -E copy
                "${THOR_PY_PKG_BUILD_DIR}/${_sm_path}/__init__.pyi"
                "${THOR_PY_VENV_DIR}/${_sm_path}/__init__.pyi"
        )
    endforeach ()

    nanobind_add_stub(
            thor_py_stub_thor
            MODULE thor
            OUTPUT "${THOR_PY_PKG_BUILD_DIR}/__init__.pyi"
            PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}"
            DEPENDS _thor
    )
    add_dependencies(thor_py_stub_thor thor_py_pkg_sync)

    # And make the main stub install depend on it
    add_dependencies(thor_py_stub_install thor_py_stub_thor)
    add_dependencies(thor_py_stub_install thor_py_public_stub_install)
    add_dependencies(thor_py_install thor_py_stub_install)

    # Aggregate target so we can easily depend on "all stubs"
    add_custom_target(thor_py_stubs_all
            DEPENDS
            thor_py_stub
            thor_py_stub_thor
            ${_thor_public_stub_targets}
            ${_thor_public_nested_stub_targets}
    )

    # Export the exact nanobind-generated public stub tree into the checked-in
    # documentation metadata snapshot. This target never imports Thor itself; it
    # runs only after nanobind has already generated every public .pyi file.
    set(THOR_DOCS_API_STUB_SYNC_SCRIPT "${CMAKE_SOURCE_DIR}/tools/docs/sync_api_stubs.py")
    set(THOR_DOCS_API_REFERENCE_GENERATOR "${CMAKE_SOURCE_DIR}/tools/docs/generate_api_reference.py")
    if (EXISTS "${THOR_DOCS_API_STUB_SYNC_SCRIPT}" AND EXISTS "${THOR_DOCS_API_REFERENCE_GENERATOR}")
        add_custom_target(thor_docs_api_stub_snapshot
                COMMAND "${Python_EXECUTABLE}"
                "${THOR_DOCS_API_STUB_SYNC_SCRIPT}"
                "${THOR_PY_PKG_BUILD_DIR}"
                COMMAND "${Python_EXECUTABLE}"
                "${THOR_DOCS_API_REFERENCE_GENERATOR}"
                DEPENDS thor_py_stubs_all
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                COMMENT "Thor: synchronizing generated Python stubs into the documentation API snapshot"
                VERBATIM
        )

        add_custom_target(thor_docs_api_stub_snapshot_check
                COMMAND "${Python_EXECUTABLE}"
                "${THOR_DOCS_API_STUB_SYNC_SCRIPT}"
                "${THOR_PY_PKG_BUILD_DIR}"
                --check
                COMMAND "${Python_EXECUTABLE}"
                "${THOR_DOCS_API_REFERENCE_GENERATOR}"
                --check
                DEPENDS thor_py_stubs_all
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                COMMENT "Thor: verifying documentation API stub snapshot"
                VERBATIM
        )

        if (THOR_PYTHON_SYNC_DOC_STUBS)
            # Keep source-tree docs current on an ordinary `cmake --build` without
            # making the documentation-only CI job compile Thor or require CUDA.
            add_custom_target(thor_docs_api_stub_snapshot_build ALL
                    DEPENDS thor_docs_api_stub_snapshot
            )
        endif ()
    elseif (THOR_PYTHON_SYNC_DOC_STUBS)
        message(FATAL_ERROR
                "THOR_PYTHON_SYNC_DOC_STUBS=ON but documentation API generation tooling is missing. "
                "Expected ${THOR_DOCS_API_STUB_SYNC_SCRIPT} and ${THOR_DOCS_API_REFERENCE_GENERATOR}")
    endif ()

    # IMPORTANT: for wheel builds, ensure stubs are generated as part of the default build
    if (DEFINED SKBUILD_PROJECT_NAME)
        add_dependencies(_thor thor_py_pkg_sync) # you already have this
        add_custom_target(thor_py_stubs_all_build ALL DEPENDS thor_py_stubs_all)
    endif ()
endif ()

# ---- Pytest target + optional CTest ----
if (THOR_PYTHON_TESTS)
    set(THOR_PY_TEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/test")
    set(THOR_PY_TEST_ENV
            "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}"
    )

    add_custom_target(check-python
            COMMAND ${CMAKE_COMMAND} -E env ${THOR_PY_TEST_ENV}
            "${Python_EXECUTABLE}" -m pytest
            -q
            --color=yes
            --code-highlight=yes
            "${THOR_PY_TEST_DIR}"
            DEPENDS thor_py_install thor_py_deps
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            USES_TERMINAL
            COMMENT "Thor: running Python binding tests"
            VERBATIM
    )

    include(CTest)
    add_test(
            NAME thor_python_pytest
            COMMAND ${CMAKE_COMMAND} -E env ${THOR_PY_TEST_ENV}
            "${Python_EXECUTABLE}" -m pytest -q "${THOR_PY_TEST_DIR}"
    )
endif ()

# ---- Install rules for wheel builds (scikit-build-core) ----
set(_thor_install_pkg_dir "${THOR_PY_PKG_NAME}")

# Install the extension into the package directory (thor/_thor*.so)
install(TARGETS _thor
        LIBRARY DESTINATION "${_thor_install_pkg_dir}"
        COMPONENT thor_cuda_python_wheel
)

# Install the pure python package sources into the same package dir
install(DIRECTORY "${THOR_PY_PKG_SRC_DIR}/"
        DESTINATION "${_thor_install_pkg_dir}"
        COMPONENT thor_cuda_python_wheel
)

# If stubs were generated in the build tree, install them too
if (THOR_PYTHON_STUBS)
    install(FILES
            "${THOR_PY_PKG_BUILD_DIR}/_thor.pyi"
            "${THOR_PY_PKG_BUILD_DIR}/__init__.pyi"
            "${THOR_PY_PKG_BUILD_DIR}/py.typed"
            DESTINATION "${_thor_install_pkg_dir}"
            COMPONENT thor_cuda_python_wheel
    )

    # Submodule stubs
    foreach (_sm IN LISTS THOR_PY_PUBLIC_SUBMODULES)
        install(FILES
                "${THOR_PY_PKG_BUILD_DIR}/${_sm}/__init__.pyi"
                DESTINATION "${_thor_install_pkg_dir}/${_sm}"
                COMPONENT thor_cuda_python_wheel
        )
    endforeach ()

    foreach (_sm IN LISTS THOR_PY_PUBLIC_NESTED_SUBMODULES)
        string(REPLACE "." "/" _sm_path "${_sm}")
        install(FILES
                "${THOR_PY_PKG_BUILD_DIR}/${_sm_path}/__init__.pyi"
                DESTINATION "${_thor_install_pkg_dir}/${_sm_path}"
                COMPONENT thor_cuda_python_wheel
        )
    endforeach ()
endif ()


add_custom_target(check-cpp
        COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_BINARY_DIR}
        $<TARGET_FILE:thor_tests> --gtest_color=yes
        DEPENDS thor_tests
        USES_TERMINAL
        VERBATIM
)

# thor_tests as parallel gtest shards sharing the GPU, then the tests that need most of its memory on their own
# (test/run_thor_tests_parallel.sh: THOR_TEST_JOBS, THOR_TEST_SHARDS, THOR_TEST_FILTER, THOR_TEST_LOG_DIR).
add_custom_target(check-cpp-parallel
        COMMAND bash ${CMAKE_SOURCE_DIR}/test/run_thor_tests_parallel.sh $<TARGET_FILE:thor_tests>
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        DEPENDS thor_tests
        USES_TERMINAL
        VERBATIM
)


add_custom_target(check
        COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_BINARY_DIR}
        $<TARGET_FILE:thor_tests> --gtest_color=yes
        COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_SOURCE_DIR}
        ${CMAKE_COMMAND} -E env ${THOR_PY_TEST_ENV}
        "${Python_EXECUTABLE}" -m pytest -q "${THOR_PY_TEST_DIR}"
        DEPENDS thor_tests thor_py_install thor_py_deps
        USES_TERMINAL
        VERBATIM
)
