cmake_minimum_required(VERSION 3.16.0)
project(opp)

# 目标芯片系列: 必须与 op_host/gcd123.cpp 中 AddConfig("...") 保持一致
# 可由 build.sh (SOC_SERIES 环境变量) 或 -DASCEND_SOC_SERIES=... 覆盖
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")

# CANN 安装路径 (默认标准安装路径, 可由 build.sh 或 -D 覆盖)
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR ASCEND_CANN_PACKAGE_PATH STREQUAL "")
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann")
endif()

# 算子包厂商名
if(NOT DEFINED vendor_name OR vendor_name STREQUAL "")
    set(vendor_name "customize")
endif()

find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
set(package_name ${vendor_name})

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True
        ENABLE_BINARY_PACKAGE True
        INSTALL_PATH ${CMAKE_BINARY_DIR}/)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
