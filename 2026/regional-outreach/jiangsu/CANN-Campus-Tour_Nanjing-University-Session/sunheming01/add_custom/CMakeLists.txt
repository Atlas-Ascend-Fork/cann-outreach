cmake_minimum_required(VERSION 3.16)
project(add_custom)

# CANN 包根目录，可在 cmake 命令行通过 -DASCEND_CANN_PACKAGE_PATH=... 覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN package path")
endif()

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
