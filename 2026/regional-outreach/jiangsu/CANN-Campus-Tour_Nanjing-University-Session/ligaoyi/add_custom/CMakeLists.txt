# ------------------------------------------------------------------------------
# AddCustom operator build configuration
#
# The project is built with the Ascend C CMake package shipped with CANN:
#   ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake
#
# The package provides the following helpers used below:
#   npu_op_package          - create an installable custom-operator package
#   npu_op_code_gen         - generate OpDef/aclnn glue from op_host/
#   npu_op_library          - build the tiling/aclnn host libraries
#   npu_op_kernel_library   - prepare the kernel compile environment
#   npu_op_kernel_sources   - map AddCustom to op_kernel/add_custom.cpp
#   npu_op_package_add      - attach the libraries to the package
# ------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16.0)

project(add_custom VERSION 1.0.0)

# Vendor name used by the CANN custom-operator package. "customize" is the
# conventional value; it becomes the directory name under opp/vendors/.
set(vendor_name "customize" CACHE STRING "CANN custom operator vendor name")

# Target SoC. Override with -DASCEND_COMPUTE_UNIT=ascend310p, etc.
if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "CANN compute unit")
endif()

# Make direct "cmake -S . -B build" work when ASCEND_HOME_PATH is exported.
if(DEFINED ENV{ASCEND_HOME_PATH})
    list(APPEND CMAKE_PREFIX_PATH
         "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/ascendc_kernel_cmake")
    list(APPEND CMAKE_PREFIX_PATH
         "/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/ascendc_kernel_cmake")
endif()

find_package(ASC REQUIRED)

# Create the custom-operator package and initialize the auto-generated build
# directory (ASCEND_AUTOGEN_PATH is provided by the ASC package).
npu_op_package(${vendor_name} TYPE RUN)

file(GLOB HOST_SOURCES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp")
if(NOT HOST_SOURCES)
    message(FATAL_ERROR "No host source found under ${CMAKE_CURRENT_SOURCE_DIR}/op_host")
endif()

# Generate the operator registration files, shape/type inference glue and
# aclnn entry points from the OpDef in op_host/add_custom.cpp.
npu_op_code_gen(
    SRC ${HOST_SOURCES}
    PACKAGE ${vendor_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    OPTIONS
    OPS_PRODUCT_NAME ${ASCEND_COMPUTE_UNIT}
)

file(GLOB ACLNN_SOURCES CONFIGURE_DEPENDS
     "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
if(NOT ACLNN_SOURCES)
    message(FATAL_ERROR
            "aclnn sources were not generated; check the OpDef in op_host/add_custom.cpp")
endif()
set_source_files_properties(${ACLNN_SOURCES} PROPERTIES GENERATED TRUE)

# Host libraries: the ACLNN adapter and the tiling/OpDef implementation.
npu_op_library(cust_opapi ACLNN ${ACLNN_SOURCES})
npu_op_library(cust_optiling TILING ${HOST_SOURCES})

# Kernel library. SRC_BASE must be the directory that contains the kernel
# source: the CANN build resolves <SRC_BASE>/<op_file>.cpp for AddCustom.
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    TILING_LIBRARY cust_optiling
)

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_FILE add_custom.cpp
)

npu_op_package_add(${vendor_name}
    LIBRARY
    cust_opapi
    cust_optiling
    ascendc_kernels
)
