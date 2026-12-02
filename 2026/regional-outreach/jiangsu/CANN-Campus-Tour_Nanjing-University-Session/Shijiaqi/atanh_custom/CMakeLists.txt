cmake_minimum_required(VERSION 3.16)
project(AtanhCustomOp)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit install path")
endif()

# 模式：build（编译算子工程）| kernel（仅编译 kernel）默认 build
if(NOT DEFINED MODE)
    set(MODE build)
endif()

set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/build_out CACHE PATH "install prefix")

include(${ASCEND_CANN_PACKAGE_PATH}/toolchain/scripts/cmake/ascend.cmake)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/atanh_tiling.h
        DESTINATION include)
