# ---------------------------------------------------------------------------
# add_custom operator - top-level build configuration.
#
# Build from the project root:
#   ./build.sh                       # recommended (build entry point)
# or manually:
#   source $ASCEND_HOME_HOME/set_env.bash
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
# ---------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.13)

project(add_custom LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# Locate the CANN toolkit.
# Prefer $CANN_CTK_HOME, fall back to $ASCEND_HOME.
# ---------------------------------------------------------------------------
if(NOT DEFINED CANN_CTK_HOME)
    if(DEFINED ENV{CANN_CTK_HOME})
        set(CANN_CTK_HOME $ENV{CANN_CTK_HOME})
    elseif(DEFINED ENV{ASCEND_HOME})
        set(CANN_CTK_HOME $ENV{ASCEND_HOME})
    endif()
endif()

if(NOT DEFINED CANN_CTK_HOME OR CANN_CTK_HOME STREQUAL "")
    message(FATAL_ERROR
        "CANN toolkit not found. Set CANN_CTK_HOME (or ASCEND_HOME) or "
        "source the CANN environment first:\n"
        "    source $ASCEND_HOME_HOME/set_env.bash")
endif()

message(STATUS "CANN toolkit home : ${CANN_CTK_HOME}")

# ---------------------------------------------------------------------------
# CANN include / library roots.
# The layout below matches the standard CANN 8.x installation; adjust the
# architecture directory (x86_64-linux / aarch64-linux / ...) for your host.
# ---------------------------------------------------------------------------
set(CANN_ARCH "x86_64-linux")

set(CANN_INCLUDE_ROOT "${CANN_CTK_HOME}/${CANN_ARCH}/ascend/include")
set(CANN_LIB_ROOT     "${CANN_CTK_HOME}/${CANN_ARCH}/ascend/lib64")

# Ascend C (device) SDK headers, used by the op_kernel target.
set(ASCEND_C_INCLUDE  "${CANN_CTK_HOME}/${CANN_ARCH}/ascend/impl/bisheng/include")

# Optional target SoC version (informational for the build tool).
if(NOT DEFINED SOC_VERSION)
    if(DEFINED ENV{SOC_VERSION})
        set(SOC_VERSION $ENV{SOC_VERSION})
    endif()
endif()
if(DEFINED SOC_VERSION)
    message(STATUS "Target SoC version: ${SOC_VERSION}")
endif()

# ---------------------------------------------------------------------------
# Subdirectories.
# ---------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)
