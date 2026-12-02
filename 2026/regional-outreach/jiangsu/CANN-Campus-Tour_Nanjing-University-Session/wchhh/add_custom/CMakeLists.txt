# ============================================================================
# AddCustom（add_custom）算子工程顶层 CMakeLists.txt
# 依赖 CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口）
# ============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
# TODO: 请替换 "ascendxxx" 为实际 AI 处理器型号（与 op_host/add_custom.cpp 中
#       AddConfig 保持一致，输入不区分大小写），
#       如 Ascend310P / Ascend910B1 / Ascend910B3 / Ascend910C 等
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascendxxx" CACHE STRING "AI processor series")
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
