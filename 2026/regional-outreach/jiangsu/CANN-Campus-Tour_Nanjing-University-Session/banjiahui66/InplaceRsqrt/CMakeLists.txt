# ===========================================================================
# InplaceRsqrt - top-level build configuration.
#
# Detects the CANN (Ascend) toolkit from the environment and builds:
#   - op_host/  : host tiling shared library
#   - op_kernel/ : AscendC kernel object (InplaceRsqrt.o)
#
# Usage (see build.sh for the full flow):
#   cmake -S . -B build -DSOC_VERSION=ascend910b
#   cmake --build build
# ===========================================================================

cmake_minimum_required(VERSION 3.13)
project(InplaceRsqrt CXX)

# ---------------------------------------------------------------------------
# 1. Locate the CANN toolkit
# ---------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME}")
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
else()
    # Common default install location on an Ascend server.
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------------------------------------------------------------------------
# 2. Target SoC (used by the AscendC compiler's --soc_version flag)
#    910B family : ascend910b   310P family : ascend310p
# ---------------------------------------------------------------------------
if(NOT DEFINED SOC_VERSION OR SOC_VERSION STREQUAL "")
    set(SOC_VERSION "ascend910b")
endif()
message(STATUS "SOC_VERSION = ${SOC_VERSION}")

# ---------------------------------------------------------------------------
# 3. Common settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# 4. Sub-projects
# ---------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)
