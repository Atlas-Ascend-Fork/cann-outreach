cmake_minimum_required(VERSION 3.16)
project(custom_ops LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
set(CMAKE_SKIP_RPATH TRUE)

# CANN toolkit 路径与目标芯片型号，可用 -D 覆盖：
#   cmake -B build -DSOC_VERSION=ascend910b1 -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b1")
endif()

if(NOT EXISTS ${ASCEND_CANN_PACKAGE_PATH})
    message(FATAL_ERROR "CANN package path not found: ${ASCEND_CANN_PACKAGE_PATH}")
endif()

include(cmake/ops.cmake)

# 全部自定义算子（每个算子一个子目录：ops/<op>/op_host 与 ops/<op>/op_kernel）
set(CUSTOM_OPS
    add_custom
    atanh_custom
    gcd123
    relu_custom
    inplace_rsqrt
)

add_custom_ops("${CUSTOM_OPS}")
