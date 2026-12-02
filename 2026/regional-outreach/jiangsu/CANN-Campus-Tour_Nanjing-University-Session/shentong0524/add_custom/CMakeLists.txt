cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit path")
endif()

# Host side sources
set(HOST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp
)

# Kernel side sources (compiled separately with Ascend C toolchain in a real env)
set(KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
)

# Include CANN host build helpers if available
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/scripts/cmake_project/op_host.cmake")
    include("${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/scripts/cmake_project/op_host.cmake")
    add_op_host_target(add_custom ${HOST_SOURCES})
else()
    # Fallback: plain static library so the project is still inspectable
    add_library(add_custom_host STATIC ${HOST_SOURCES})
endif()
