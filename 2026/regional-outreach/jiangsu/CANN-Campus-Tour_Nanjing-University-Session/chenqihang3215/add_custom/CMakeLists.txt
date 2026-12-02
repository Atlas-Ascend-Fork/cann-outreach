cmake_minimum_required(VERSION 3.5.1)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

# CANN软件包路径，可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit install path")
    message(STATUS "ASCEND_CANN_PACKAGE_PATH not specified, using default: ${ASCEND_CANN_PACKAGE_PATH}")
endif()

# 引用CANN算子包打包能力，生成可安装的run包
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/ops.cmake)
add_ops_pack_target()
