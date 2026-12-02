cmake_minimum_required(VERSION 3.16)
project(add_custom)

# Set Ascend CANN package path
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

# Include CANN build utilities
include(${ASCEND_CANN_PACKAGE_PATH}/toolkit/cmake/makeself.cmake)
include(${ASCEND_CANN_PACKAGE_PATH}/toolkit/cmake/ascend.cmake)

# Operator source files
file(GLOB_RECURSE KERNEL_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB_RECURSE HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# Build operator kernel
add_kernel(add_custom_kernel "" ${KERNEL_SRC_FILES})

# Build operator host
add_op_host(add_custom_host "" ${HOST_SRC_FILES})

# Package the custom operator
add_ops_package()
