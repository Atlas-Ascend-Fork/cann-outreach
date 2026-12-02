cmake_minimum_required(VERSION 3.19.0)
project(AddCustom LANGUAGES CXX)

# Build target configuration.
# ASCEND_SOC_SERIES must match the AddConfig() value in op_host/add_custom.cpp.
# Override with: cmake -DASCEND_SOC_SERIES=ascend910 ...
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target AI processor series")
set(vendor_name "customize" CACHE STRING "Operator package vendor name")

# CANN provides the ASC CMake modules (npu_op_*).
# `find_package(ASC REQUIRED)` only succeeds when the CANN environment has been
# set up first (see build.sh, which sources set_env.bash for you).
if(NOT DEFINED ENV{ASC_HOME_PATH})
    message(FATAL_ERROR
        "ASC_HOME_PATH is not set. Source the CANN environment first:\n"
        "  source /usr/local/Ascend/ascend-toolkit/set_env.bash\n"
        "or use ./build.sh which does this automatically.")
endif()
find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN # produce a self-contained .run installer
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
