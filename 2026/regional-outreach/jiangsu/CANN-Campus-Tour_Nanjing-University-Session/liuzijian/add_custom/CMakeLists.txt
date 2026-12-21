cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_TOOLKIT_HOME)
    message(FATAL_ERROR "ASCEND_TOOLKIT_HOME is not set. Please source the CANN environment script first.")
endif()

set(ASCEND_CANN_PATH ${ASCEND_TOOLKIT_HOME})
set(ASCEND_INCLUDE_DIR ${ASCEND_CANN_PATH}/include)
set(ASCEND_LIB_DIR ${ASCEND_CANN_PATH}/lib64)

include_directories(${ASCEND_INCLUDE_DIR})
include_directories(${ASCEND_INCLUDE_DIR}/kernel)
include_directories(${ASCEND_INCLUDE_DIR}/runtime)
include_directories(${ASCEND_CANN_PATH}/aarch64-target-triplet/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/op_host)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

link_directories(${ASCEND_LIB_DIR})
link_directories(${ASCEND_CANN_PATH}/aarch64-target-triplet/lib64)

add_subdirectory(op_host)
add_subdirectory(op_kernel)