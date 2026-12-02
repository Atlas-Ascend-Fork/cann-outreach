# ---------------------------------------------------------------------------
# atanh_ascendc — CMake build for the "atanh" AscendC custom operator.
#
# The kernel is compiled with the Ascend aarch64 cross-compiler shipped with
# the CANN toolkit. build.sh sources the CANN environment first; the toolkit
# path can be overridden with -DASCEND_TOOLKIT_HOME=<path>.
# ---------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.13)
project(atanh_op LANGUAGES C CXX)

if(NOT DEFINED ASCEND_TOOLKIT_HOME)
    set(ASCEND_TOOLKIT_HOME "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_TOOLKIT_HOME = ${ASCEND_TOOLKIT_HOME}")

# aarch64 cross-compiler for Ascend AICore code (adjust the sub-directory if
# your CANN version places it elsewhere).
set(CMAKE_C_COMPILER "${ASCEND_TOOLKIT_HOME}/aarch64-linux-gnu/aarch64-linux-gnu-gcc")
set(CMAKE_CXX_COMPILER "${ASCEND_TOOLKIT_HOME}/aarch64-linux-gnu/aarch64-linux-gnu-g++")

set(ASCENDC_INCLUDE "${ASCEND_TOOLKIT_HOME}/include")
set(ASCENDC_LIB "${ASCEND_TOOLKIT_HOME}/lib64")

add_library(atanh_op OBJECT
    op_kernel/atanh_ascendc.cpp
    op_host/atanh_tiling.cpp)

target_include_directories(atanh_op PRIVATE
    op_kernel
    op_host
    ${ASCENDC_INCLUDE})

target_link_directories(atanh_op PRIVATE ${ASCENDC_LIB})

target_compile_options(atanh_op PRIVATE
    -std=c++14)
