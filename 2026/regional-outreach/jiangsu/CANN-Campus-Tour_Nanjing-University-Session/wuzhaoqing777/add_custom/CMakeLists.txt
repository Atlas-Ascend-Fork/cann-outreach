# =============================================================================
# add_custom 算子工程 —— 顶层 CMakeLists.txt
#
# 本算子基于 CANN 的工程化 AscendC 自定义算子开发模式，使用 CANN 软件包以
# CMake modules 形式提供的 npu_op_* 系列接口声明算子包并构建 host / kernel 库。
#
# 编译前置条件：
#   1. 已安装 CANN，并 source 其 set_env.sh（设置 ASCEND_TOOLKIT_HOME 等环境变量）
#   2. 使用 CANN 提供的 toolchain / cmake 预设
#   3. npu_op_* 接口的完整参数以所用 CANN 版本的《Ascend C 算子开发指南》为准；
#      若所用 CANN 版本的接口签名不同，请据此微调（核心 AscendC 源码不受影响）。
# =============================================================================
cmake_minimum_required(VERSION 3.13)

project(add_custom CXX)
set(CMAKE_CXX_STANDARD 17)

# ---------------------------------------------------------------------------
# 算子包信息（按实际需要修改）
# ---------------------------------------------------------------------------
set(vendor_name "my_vendor")      # 算子包 vendor 名
set(ops_name "add_custom")        # 算子包名
set(op_type "AddCustom")          # 算子类型（op type，PascalCase）

# 目标硬件系列：按目标芯片设置（ascend910b / ascend910 / ascend310 等），
# 需与 op_host/add_custom.cpp 中 AICore().AddConfig(...) 的硬件配置保持一致。
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target Ascend SoC series")

# ---------------------------------------------------------------------------
# 声明算子包：包名、算子类型、host / kernel 源码目录。
# （接口参数以所用 CANN 版本为准，必要时在此处补全算子包声明。）
# ---------------------------------------------------------------------------
npu_op_define(
    PACKAGE_NAME ${vendor_name}
    OP_TYPE ${op_type}
    OP_HOST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    OP_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
