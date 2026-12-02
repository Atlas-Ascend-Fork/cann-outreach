cmake_minimum_required(VERSION 3.16.0)

project(add_custom)

# Target AI processor. Build with: bash build.sh --soc <compute-unit>
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Ascend compute unit (for example: ascend910b)")
set(package_name "customize" CACHE STRING "Custom operator package/vendor name")

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR "${ASCEND_CANN_PACKAGE_PATH}" STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN installation directory")
    endif()
endif()

# The ASC CMake package is shipped with CANN. The environment setup script normally
# exports ASCEND_HOME_PATH; add the module directory as a fallback for direct cmake use.
if(DEFINED ASCEND_CANN_PACKAGE_PATH AND EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    list(APPEND CMAKE_PREFIX_PATH "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
endif()

find_package(ASC REQUIRED)

message(STATUS "add_custom: ASCEND_COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT}")
message(STATUS "add_custom: package_name=${package_name}")
if(DEFINED ASCEND_CANN_PACKAGE_PATH)
    message(STATUS "add_custom: CANN=${ASCEND_CANN_PACKAGE_PATH}")
endif()

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

# -----------------------------------------------------------------------------
# Host side: operator prototype, shape/type inference, tiling and ACLNN wrapper.
# -----------------------------------------------------------------------------
set(host_ops_srcs "${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp")

npu_op_code_gen(
    SRC ${host_ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    OPTIONS
        OPS_PRODUCT_NAME ${ASCEND_COMPUTE_UNIT}
)

file(GLOB autogen_aclnn_srcs "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
if(NOT autogen_aclnn_srcs)
    message(FATAL_ERROR "aclnn wrapper generation failed under ${ASCEND_AUTOGEN_PATH}")
endif()
set_source_files_properties(${autogen_aclnn_srcs} PROPERTIES GENERATED TRUE)

npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_srcs}
)
target_compile_options(cust_opapi PRIVATE -fvisibility=hidden)

npu_op_library(cust_optiling TILING
    ${host_ops_srcs}
)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)

file(GLOB autogen_proto_srcs "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
if(NOT autogen_proto_srcs)
    message(FATAL_ERROR "operator prototype generation failed under ${ASCEND_AUTOGEN_PATH}")
endif()
set_source_files_properties(${autogen_proto_srcs} PROPERTIES GENERATED TRUE)

npu_op_library(cust_op_proto GRAPH
    ${host_ops_srcs}
    ${autogen_proto_srcs}
)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)

# -----------------------------------------------------------------------------
# Kernel side: add_custom Ascend C kernel.
# -----------------------------------------------------------------------------
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR op_kernel
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY
        cust_opapi
        cust_optiling
        cust_op_proto
        ascendc_kernels
)
