# Top-level build configuration of the gcd123 custom operator.
# Build flow: CANN >= 8.5 with the `ASC` CMake package (find_package(ASC)).
cmake_minimum_required(VERSION 3.19.0)
project(gcd123_op LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Values set with CACHE can still be overridden from the command line,
# e.g. -DASCEND_SOC_SERIES=ascend910b -Dvendor_name=customize.
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target AI processor series")
set(vendor_name "gcd123_vendor" CACHE STRING "Custom operator vendor name")
set(ENABLE_SOURCE_PACKAGE TRUE CACHE BOOL "Package the kernel source files")
set(ENABLE_BINARY_PACKAGE TRUE CACHE BOOL "Package the compiled kernel binaries")

# ASCEND_SOC_SERIES must be set before find_package(ASC).
find_package(ASC REQUIRED)

set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE ${ENABLE_SOURCE_PACKAGE}
        ENABLE_BINARY_PACKAGE ${ENABLE_BINARY_PACKAGE}
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
