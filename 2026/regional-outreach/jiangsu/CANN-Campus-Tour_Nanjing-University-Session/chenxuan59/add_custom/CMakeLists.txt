# ============================================================================
# add_custom operator build file
#
# Build system:
#   CANN Ascend C operator package API (find_package(ASC)).
#   The build generates the ACLNN interface, compiles the host tiling library
#   and the AI Core kernel, then packages them as custom_opp_*.run.
#
# Usage:
#   source /usr/local/Ascend/cann/set_env.sh
#   cmake -S . -B build
#   cmake --build build --target binary --parallel 8
#   cmake --build build --target package --parallel 8
#
# The helper script build.sh wraps the commands above and also accepts --soc,
# --vendor, --jobs and --clean.
# ============================================================================

cmake_minimum_required(VERSION 3.16.0)

project(add_custom_opp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

# Custom operator package/vendor name.  build.sh passes -Dpackage_name=...
if(NOT DEFINED package_name OR package_name STREQUAL "")
    set(package_name "customize")
endif()

# Products covered by this operator.  Override with, for example,
#   -DASCEND_COMPUTE_UNIT=ascend910b
set(ASCEND_COMPUTE_UNIT
    "ascend910b ascend910_93 ascend310b"
    CACHE STRING
    "Space-separated Ascend compute units to build"
)

find_package(ASC REQUIRED)

message(STATUS "[add_custom] package_name      : ${package_name}")
message(STATUS "[add_custom] ASCEND_COMPUTE_UNIT: ${ASCEND_COMPUTE_UNIT}")

set(ADD_CUSTOM_HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set(ADD_CUSTOM_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")

# The kernel includes add_custom_tiling.h, which lives next to the host code.
include_directories("${ADD_CUSTOM_HOST_DIR}")

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

file(GLOB ADD_CUSTOM_HOST_SRCS CONFIGURE_DEPENDS
    "${ADD_CUSTOM_HOST_DIR}/*.cpp"
)
if(NOT ADD_CUSTOM_HOST_SRCS)
    message(FATAL_ERROR "[add_custom] no host source files found in ${ADD_CUSTOM_HOST_DIR}")
endif()
if(NOT EXISTS "${ADD_CUSTOM_KERNEL_DIR}/add_custom.cpp")
    message(FATAL_ERROR "[add_custom] kernel source op_kernel/add_custom.cpp is missing")
endif()

# Generate the ACLNN single-operator API from the OpDef in op_host/*.cpp.
npu_op_code_gen(
    SRC ${ADD_CUSTOM_HOST_SRCS}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
)

file(GLOB ADD_CUSTOM_ACLNN_SRCS "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
set_source_files_properties(${ADD_CUSTOM_ACLNN_SRCS} PROPERTIES GENERATED TRUE)

# ACLNN API library (aclnnAddCustom).
npu_op_library(add_custom_opapi ACLNN
    ${ADD_CUSTOM_ACLNN_SRCS}
)

# Host tiling / shape-inference library.
npu_op_library(add_custom_optiling TILING
    ${ADD_CUSTOM_HOST_SRCS}
)

# AI Core kernel library.  The tiling library supplies the generated tiling
# data type include path for the kernel compilation.
npu_op_kernel_library(add_custom_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
    TILING_LIBRARY add_custom_optiling
)

npu_op_kernel_sources(add_custom_kernels
    OP_TYPE AddCustom
    KERNEL_FILE op_kernel/add_custom.cpp
)

npu_op_package_add(${package_name}
    LIBRARY
        add_custom_opapi
        add_custom_optiling
        add_custom_kernels
)
