cmake_minimum_required(VERSION 3.16)

project(relu_ascendc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_INSTALL_PATH OR ASCEND_CANN_INSTALL_PATH STREQUAL "")
    message(FATAL_ERROR "ASCEND_CANN_INSTALL_PATH is not set. Please source set_env.sh or pass -DASCEND_CANN_INSTALL_PATH=/path/to/Ascend/cann.")
endif()

if(NOT DEFINED ASCEND_CHIP_VERSION OR ASCEND_CHIP_VERSION STREQUAL "")
    set(ASCEND_CHIP_VERSION "ascend910b")
endif()

set(ASCEND_TOOLKIT_PATH "${ASCEND_CANN_INSTALL_PATH}/${ASCEND_CHIP_VERSION}")

if(NOT EXISTS "${ASCEND_TOOLKIT_PATH}")
    message(FATAL_ERROR "Ascend toolkit path not found: ${ASCEND_TOOLKIT_PATH}")
endif()

set(ASCEND_CMAKE_MODULE_PATH "${ASCEND_TOOLKIT_PATH}/cmake")
list(APPEND CMAKE_MODULE_PATH "${ASCEND_CMAKE_MODULE_PATH}")

include_directories(${ASCEND_TOOLKIT_PATH}/include)
include_directories(${ASCEND_TOOLKIT_PATH}/include/extern_include)
link_directories(${ASCEND_TOOLKIT_PATH}/lib64)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

message(STATUS "Build Relu AscendC operator for chip: ${ASCEND_CHIP_VERSION}")
message(STATUS "CANN install path: ${ASCEND_CANN_INSTALL_PATH}")
message(STATUS "Ascend toolkit path: ${ASCEND_TOOLKIT_PATH}")