cmake_minimum_required(VERSION 3.16.0)

project(add_custom_prj LANGUAGES CXX)

# CANN's Ascend C operator build package. It is provided by the toolkit that is
# sourced by build.sh (ASCEND_HOME_PATH/bin/setenv.bash).
find_package(ASC REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default target. The value is passed by build.sh and must stay in sync with
# AddConfig(...) in op_host/add_custom.cpp.
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Ascend SoC version")
set(package_name "customize")

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
