# =============================================================================
# 顶层 CMakeLists.txt —— add_custom 算子工程构建配置
#
# 说明：
#   - CANN 软件包以 CMake modules 的形式提供 npu_op_* 系列接口，用于声明算子包、
#     生成 aclnn 单算子调用代码并编译 Host 侧库与核函数（Kernel）侧库。
#   - 使用前请先激活 CANN 环境（source .../set_env.sh），使 find_package(ASC) 可用。
#
# 构建目标（SOC）：
#   ASCEND_SOC_SERIES 用于选择构建目标，默认 ascend910b3（Atlas A2 系列）。
#   请替换为实际芯片型号，并保证与 op_host/add_custom.cpp 中 AddConfig 一致。
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b3" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包：TYPE RUN 表示生成可部署的 .run 算子安装包
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 侧与核函数（Kernel）侧子目录进行编译
add_subdirectory(op_host)
add_subdirectory(op_kernel)
