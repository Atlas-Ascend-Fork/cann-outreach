cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 构建目标：Ascend AI 处理器系列，请修改为实际目标（需与 op_host/add_custom.cpp
# 中 AddConfig 的取值保持一致），支持单个或多个取值，输入不区分大小写。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
