# =============================================================================
# add_custom : CMake build configuration
#
# Builds two artifacts:
#   1. op_host   -> output/op_host/libadd_custom_host.so  (host tiling + GE registration)
#   2. op_kernel -> output/op_kernel/add_custom           (Ascend C kernel object)
#
# Requires the CANN (ascend-toolkit) environment. Point CANN_ROOT (optionally
# the ASCEND_HOME env var) at the toolkit root, e.g.:
#   export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
#
# Typical usage (see build.sh for the full entry):
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCANN_ROOT=$CANN_ROOT
#   cmake --build build -j
# =============================================================================

cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# 1. Locate the CANN toolkit
# ---------------------------------------------------------------------------
if(NOT DEFINED CANN_ROOT OR CANN_ROOT STREQUAL "")
    if(DEFINED ENV{CANN_ROOT})
        set(CANN_ROOT "$ENV{CANN_ROOT}")
    elseif(DEFINED ENV{ASCEND_HOME})
        set(CANN_ROOT "$ENV{ASCEND_HOME}")
    endif()
endif()
if(NOT DEFINED CANN_ROOT OR CANN_ROOT STREQUAL "")
    message(FATAL_ERROR
        "CANN_ROOT is not set. Export CANN_ROOT (or ASCEND_HOME) to the "
        "CANN/ascend-toolkit root before running CMake.")
endif()
if(NOT EXISTS "${CANN_ROOT}/include")
    message(FATAL_ERROR "CANN_ROOT=${CANN_ROOT} does not look like a CANN toolkit (no include/).")
endif()
message(STATUS "Using CANN toolkit: ${CANN_ROOT}")

set(CANN_INCLUDE "${CANN_ROOT}/include")
set(CANN_LIB64   "${CANN_ROOT}/lib64")
# Ascend C kernel headers (kernel_operator.h, ...). Override with
# -DASCENDC_KERNEL_INCLUDE=... if your CANN version places them elsewhere.
set(ASCENDC_KERNEL_INCLUDE "${CANN_ROOT}/ops/kernel/ascendc/include" CACHE PATH
    "Include directory containing kernel_operator.h")
# Ascend C (npuarch) kernel compiler. Override with -DASCENDC_COMPILER=...
set(ASCENDC_COMPILER "ascendc" CACHE FILEPATH "Path to the Ascend C kernel compiler")
# Target Ascend board for the kernel. Override with -DASCENDC_BOARD=...
set(ASCENDC_BOARD "ascend910b" CACHE STRING "Target Ascend board for the kernel")

# ---------------------------------------------------------------------------
# 2. Output layout
# ---------------------------------------------------------------------------
set(OP_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/output")
file(MAKE_DIRECTORY "${OP_OUTPUT_DIR}/op_host")
file(MAKE_DIRECTORY "${OP_OUTPUT_DIR}/op_kernel")

# ---------------------------------------------------------------------------
# 3. op_host : tiling + registration -> libadd_custom_host.so
# ---------------------------------------------------------------------------
add_library(add_custom_host SHARED
    op_host/src/add_custom_tiling.cpp
    op_host/src/register_op_def.cc
)
target_include_directories(add_custom_host PRIVATE
    ${CANN_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/inc
)
target_link_directories(add_custom_host PRIVATE ${CANN_LIB64})
target_link_libraries(add_custom_host PRIVATE
    ascendcl   # CANN runtime and tiling API
    op_common  # operator common library (GE op registration helpers)
)
set_target_properties(add_custom_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${OP_OUTPUT_DIR}/op_host"
    OUTPUT_NAME "add_custom_host"
)

# ---------------------------------------------------------------------------
# 4. op_kernel : Ascend C kernel -> output/op_kernel/add_custom
# ---------------------------------------------------------------------------
set(ASCENDC_KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp")
set(ASCENDC_KERNEL_OUT "${OP_OUTPUT_DIR}/op_kernel/add_custom")

add_custom_command(
    OUTPUT "${ASCENDC_KERNEL_OUT}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${OP_OUTPUT_DIR}/op_kernel"
    COMMAND ${ASCENDC_COMPILER}
            --board-name=${ASCENDC_BOARD}
            -I "${ASCENDC_KERNEL_INCLUDE}"
            -I "${CANN_INCLUDE}"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/op_host/inc"
            "${ASCENDC_KERNEL_SRC}"
            -o "${ASCENDC_KERNEL_OUT}"
    DEPENDS "${ASCENDC_KERNEL_SRC}"
    COMMENT "Compiling add_custom Ascend C kernel (board=${ASCENDC_BOARD})"
    VERBATIM
)
add_custom_target(add_custom_kernel DEPENDS "${ASCENDC_KERNEL_OUT}")

# ---------------------------------------------------------------------------
# 5. Convenience target building everything
# ---------------------------------------------------------------------------
add_custom_target(all_ops DEPENDS add_custom_host add_custom_kernel)
