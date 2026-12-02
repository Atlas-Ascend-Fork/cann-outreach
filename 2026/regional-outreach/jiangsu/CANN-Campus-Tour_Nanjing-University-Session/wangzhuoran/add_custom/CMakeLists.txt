# Top-level CMakeLists.txt for the add_custom operator project.
#
# Sets up the build environment, defines the operator package form, and adds
# the host / kernel subdirectories.
cmake_minimum_required(VERSION 3.19.0)
project(add_custom_op)

# ---------------------------------------------------------------------------
# CANN toolkit path.
# Override with -DASCEND_CANN_PACKAGE_PATH=<path>, or the environment variable
# ASCEND_CANN_PACKAGE_PATH / ASCEND_HOME_PATH.
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_CANN_PACKAGE_PATH})
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/latest")
    endif()
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# Target AI processor series (build target). Override with -DASCEND_SOC_SERIES=...
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target AI processor series")
# Vendor name of the operator package. Override with -Dvendor_name=...
set(vendor_name "customize" CACHE STRING "Operator package vendor name")
message(STATUS "ASCEND_SOC_SERIES = ${ASCEND_SOC_SERIES}")
message(STATUS "vendor_name       = ${vendor_name}")

# Locate the ASC CMake package shipped with the CANN toolkit.
list(APPEND CMAKE_PREFIX_PATH "${ASCEND_CANN_PACKAGE_PATH}")
list(APPEND CMAKE_PREFIX_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/cmake/asc")
list(APPEND CMAKE_MODULE_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/cmake/asc")
find_package(ASC REQUIRED)

# Define the operator package.
#   RUN : produce a .run installation package (for deployment).
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# Build the host and kernel subdirectories.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
