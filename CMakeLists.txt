cmake_minimum_required(VERSION 3.20)
project(CppJIT LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)

# This option won't make a lot of sense since we only ship the shared library in site-packages
# Perhaps this should permanently be OFF and users can build their own CppInterOp if they want to run the tests?
option(CPPJIT_ENABLE_CPPINTEROP_TESTS "enable CppInterOp tests" OFF)
# Temporary pin to the overload-resolution development branch so CI builds
# and tests it. Returns to a pinned commit once that branch lands.
set(CPPINTEROP_GIT_REPOSITORY "https://github.com/compiler-research/CppInterOp.git" CACHE STRING "")
set(CPPINTEROP_GIT_TAG "a893a842d1cda9663793d4032f12dc8026cfaf88" CACHE STRING "")
set(CPPINTEROP_SOURCE_DIR "" CACHE PATH
    "Override default CppInterOp built by ExternalProject_Add, with a path to local CppInterOp source")

# The full Development component requires libpython, which manylinux
# images do not ship and extension modules do not need.
if(EMSCRIPTEN)
    # Cross-compiling: the host interpreter only answers cmake-time queries.
    # The headers to compile against are the wasm CPython in the emscripten
    # prefix, and a side module needs no libpython at all -- it leaves the
    # CPython symbols undefined for the main module that embeds the
    # interpreter to resolve at load time.
    set(Python_FIND_VIRTUALENV STANDARD)
    find_package(Python COMPONENTS Interpreter REQUIRED)
    set(CPPJIT_WASM_PYTHON_INCLUDE_DIR "" CACHE PATH
        "Include directory of the wasm CPython to compile against; searched under CMAKE_PREFIX_PATH when empty")
    if(NOT CPPJIT_WASM_PYTHON_INCLUDE_DIR)
        foreach(_prefix IN LISTS CMAKE_PREFIX_PATH CMAKE_FIND_ROOT_PATH CMAKE_SYSTEM_PREFIX_PATH)
            file(GLOB _candidates "${_prefix}/include/python3.*")
            foreach(_candidate IN LISTS _candidates)
                if(EXISTS "${_candidate}/Python.h")
                    set(CPPJIT_WASM_PYTHON_INCLUDE_DIR "${_candidate}")
                    break()
                endif()
            endforeach()
            if(CPPJIT_WASM_PYTHON_INCLUDE_DIR)
                break()
            endif()
        endforeach()
    endif()
    if(NOT CPPJIT_WASM_PYTHON_INCLUDE_DIR)
        message(FATAL_ERROR
            "No wasm CPython headers found. Install a python package for "
            "emscripten-wasm32 into a prefix on CMAKE_PREFIX_PATH, or pass "
            "-DCPPJIT_WASM_PYTHON_INCLUDE_DIR=<prefix>/include/python3.x")
    endif()
    message(STATUS "Wasm CPython headers: ${CPPJIT_WASM_PYTHON_INCLUDE_DIR}")
    set(Python_INCLUDE_DIRS "${CPPJIT_WASM_PYTHON_INCLUDE_DIR}")
else()
    set(Python_FIND_VIRTUALENV ONLY)
    find_package(Python COMPONENTS Interpreter Development.Module)
    if(NOT Python_FOUND)
        set(Python_FIND_VIRTUALENV STANDARD)
        find_package(Python COMPONENTS Interpreter Development.Module)
    endif()
    if(NOT Python_Development.Module_FOUND)
        message(FATAL_ERROR "Python development headers not found")
    endif()
endif()

# The LLVM range the pinned CppInterOp supports. Update it with the tag.
set(CPPJIT_LLVM_VERSION_MIN 22)
set(CPPJIT_LLVM_VERSION_MAX 23)

# Runtime fallback anchor for the dispatch (see cppinterop_paths()): the
# installed package under scikit-build-core, the build tree otherwise --
# a plain `cmake --build` yields a runnable tree under <build>/python.
if(SKBUILD)
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('platlib'))"
        OUTPUT_VARIABLE _python_platlib
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    set(CPPINTEROP_INSTALL_PREFIX "${_python_platlib}/cppjit")
else()
    set(CPPINTEROP_INSTALL_PREFIX "${CMAKE_BINARY_DIR}")
endif()

# CppInterOp stages into the build tree in the runtime layout; the wheel
# ships a subset of it.
set(CPPINTEROP_STAGE_DIR "${CMAKE_BINARY_DIR}/interop")

# Acquire CppInterOp: an external prebuilt one (CppInterOp_DIR /
# CMAKE_PREFIX_PATH), else the pinned ExternalProject. Exports the
# CPPJIT_INTEROP_* coordinates consumed below.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/AddCppInterOp.cmake)
cppjit_add_cppinterop()

# A packager that neither bundles CppInterOp nor ships it where it was built
# -- a wasm site that mounts the runtime tree at a path of its own, say --
# overrides the coordinates cppjit_add_cppinterop() derived. Each is read by
# cppinterop_paths(): relative ones are anchored at libcppjit's own directory,
# absolute ones stand on their own. An empty value keeps the derived
# coordinate; "none" for the clang directory forces the runtime probe.
set(CPPJIT_RUNTIME_PREFIX "" CACHE PATH
    "Directory the relative runtime coordinates are anchored at, overriding the
     install-prefix fallback. cppinterop_paths() prefers the library's own
     location, but dladdr() is a stub under emscripten and reports none, so a
     wasm bundle has to name the directory it is mounted at")
set(CPPJIT_RUNTIME_CPPINTEROP_LIBRARY "" CACHE STRING
    "Runtime coordinate of libclangCppInterOp, overriding the derived one")
set(CPPJIT_RUNTIME_INCLUDE_DIR "" CACHE STRING
    "Runtime coordinate(s) of the CppInterOp headers, ':'-joined, overriding the derived one")
set(CPPJIT_RUNTIME_CLANG_DIR "" CACHE STRING
    "Runtime coordinate of the clang resource directory, overriding the derived one")
if(CPPJIT_RUNTIME_PREFIX)
    set(CPPINTEROP_INSTALL_PREFIX "${CPPJIT_RUNTIME_PREFIX}")
endif()
if(CPPJIT_RUNTIME_CPPINTEROP_LIBRARY)
    set(CPPJIT_INTEROP_LIBRARY "${CPPJIT_RUNTIME_CPPINTEROP_LIBRARY}")
endif()
if(CPPJIT_RUNTIME_INCLUDE_DIR)
    set(CPPJIT_INTEROP_RUNTIME_INCLUDES "${CPPJIT_RUNTIME_INCLUDE_DIR}")
endif()
if(CPPJIT_RUNTIME_CLANG_DIR)
    if(CPPJIT_RUNTIME_CLANG_DIR STREQUAL "none")
        set(CPPJIT_INTEROP_CLANG_DIR "")
    else()
        set(CPPJIT_INTEROP_CLANG_DIR "${CPPJIT_RUNTIME_CLANG_DIR}")
    endif()
endif()

# this libcppjit.so merges both cpyrt and the interop wrapper
file(GLOB CPYRT_SOURCES CONFIGURE_DEPENDS src/cpyrt/*.cxx)
set(INTEROP_SOURCES
    src/interop/interop_wrapper.cxx
    src/interop/cppinterop_dispatch.cxx
)

if(EMSCRIPTEN)
    # The emscripten CMake platform module declares no shared-library support,
    # so a SHARED target would silently become a static archive. Emscripten
    # does have shared libraries: they are SIDE_MODULE wasm files. Set this
    # immediately before the target; find_package() calls in between can put
    # the property back.
    set_property(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS TRUE)
endif()
add_library(cppjit SHARED ${CPYRT_SOURCES} ${INTEROP_SOURCES})
if(TARGET CppInterOp)
    add_dependencies(cppjit CppInterOp)
endif()

# The wrapper anchors these coordinates at its own load location, falling
# back to the install prefix (see cppinterop_paths()); the clang major
# names the versioned compiler probed for the runtime resource dir.
target_compile_definitions(cppjit PRIVATE
    CPPINTEROP_INSTALL_PREFIX="${CPPINTEROP_INSTALL_PREFIX}"
    CPPINTEROP_LIBRARY="${CPPJIT_INTEROP_LIBRARY}"
    CPPINTEROP_INCLUDE_DIR="${CPPJIT_INTEROP_RUNTIME_INCLUDES}"
    CPPJIT_CLANG_MAJOR="${CPPJIT_INTEROP_CLANG_MAJOR}"
    CPPJIT_CLANG_INCLUDE_DIR="${CPPJIT_INTEROP_CLANG_DIR}"
    $<$<BOOL:${CPPJIT_USE_CLING}>:CPPJIT_USE_CLING>
)

target_include_directories(cppjit PRIVATE
    # src/ itself resolves the public "cpyrt/*.h" spellings against the
    # flattened src/cpyrt/ directory
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cpyrt
    ${CMAKE_CURRENT_SOURCE_DIR}/src/interop
    ${CPPJIT_INTEROP_COMPILE_INCLUDES}
    ${Python_INCLUDE_DIRS}
)

target_compile_options(cppjit PRIVATE
    -Wall -Wno-strict-aliasing -Wno-register
)

if(EMSCRIPTEN)
    # libcppjit.so becomes a wasm side module the kernel's CPython dlopens
    # through ctypes. Its libpython symbols stay undefined on purpose: the
    # main module already carries them. The exception model has to match the
    # one CppInterOp and the kernel were built with, or the tables do not
    # line up.
    set(CPPJIT_WASM_FLAGS -fPIC -fwasm-exceptions)
    target_compile_options(cppjit PRIVATE ${CPPJIT_WASM_FLAGS})
    target_link_options(cppjit PRIVATE ${CPPJIT_WASM_FLAGS} -sSIDE_MODULE=1)
    set_target_properties(cppjit PROPERTIES SUFFIX ".so")
endif()

if(CMAKE_COMPILER_IS_GNUCXX)
    target_link_options(cppjit PRIVATE -Wl,-Bsymbolic-functions)
endif()

# macOS needs to allow undefined Python symbols
if(APPLE)
    set_target_properties(cppjit PROPERTIES
        LINK_FLAGS "-undefined dynamic_lookup"
        SUFFIX ".so"
    )
endif()

set_target_properties(cppjit PROPERTIES
    OUTPUT_NAME "cppjit"
    PREFIX "lib"
)

# A plain build yields a runnable tree: the extension and the python
# sources assemble under <build>/python, beside <build>/interop.
if(NOT SKBUILD)
    set_target_properties(cppjit PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/cppjit"
    )
    add_custom_target(cppjit-python-tree ALL
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/python/cppjit"
            "${CMAKE_BINARY_DIR}/python/cppjit"
    )
endif()

# the extension lives inside the package (import cppjit.libcppjit)
install(TARGETS cppjit
    LIBRARY DESTINATION cppjit
)

# scikit-build-core ships the python sources itself (wheel.packages); a
# plain CMake install lays them out here so PYTHONPATH=<prefix> works.
if(NOT SKBUILD)
    install(DIRECTORY python/cppjit
        DESTINATION .
        PATTERN "__pycache__" EXCLUDE
    )
endif()

# An external CppInterOp is consumed in place and nothing of it ships;
# the bundled one installs with the builtin headers of the build clang,
# laid out as a headers-only resource dir (only include/ ships).
if(TARGET CppInterOp)
    install(DIRECTORY "${CPPINTEROP_STAGE_DIR}/lib/"
        DESTINATION cppjit/interop/lib
    )
    install(DIRECTORY "${CPPINTEROP_STAGE_DIR}/include/"
        DESTINATION cppjit/interop/include
    )
    install(DIRECTORY "${CPPJIT_INTEROP_CLANG_RESOURCE_DIR}/include/"
        DESTINATION "cppjit/interop/lib/clang/${CPPJIT_INTEROP_CLANG_MAJOR}/include"
    )
endif()

# the public cpyrt API headers keep their installed cpyrt/ prefix
install(FILES
    src/cpyrt/API.h
    src/cpyrt/CommonDefs.h
    src/cpyrt/DispatchPtr.h
    src/cpyrt/PyException.h
    src/cpyrt/Reflex.h
    DESTINATION cppjit/interop/include/cpyrt
)
