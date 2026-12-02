cmake_minimum_required(VERSION 3.10)
project(AddCustom CXX)

# vendor 名称, 用于算子包组织
set(vendor_name "cust")

# 设置 CANN 路径, 请根据实际安装位置修改
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/cann")
endif()

# 设置 AI 处理器型号, 与 Host 侧 OpDef 的 AddConfig 保持一致
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target AI processor series")

# 加载 CANN 提供的 npu_op_* CMake 模块
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${ASCEND_HOME_PATH}/ops/ascendc/CMake)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
