# =============================================================================
# add_custom 算子工程 —— 顶层 CMake 配置
#
# 依赖 CANN 软件包提供的 ASC CMake modules（find_package(ASC) 与 npu_op_* 接口）。
# 构建目标（AI 处理器系列）由 ASCEND_SOC_SERIES 指定，默认 ascend910b；
# 使用其他系列时，请同步修改本文件默认值与 op_host/add_custom.cpp 中
# AddConfig 的取值，两者需保持一致。
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标；CACHE 默认值允许用 cmake -D 覆盖
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()

set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包：编译产物形态为 RUN（.run 安装包），输出到 build 目录
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
