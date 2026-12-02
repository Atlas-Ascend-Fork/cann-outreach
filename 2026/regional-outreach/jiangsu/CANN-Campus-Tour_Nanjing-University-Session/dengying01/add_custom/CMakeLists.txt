# ============================================================================
# CMake 构建配置 - add_custom Ascend C 算子（kernel 直调）
#
# 前置条件：Linux 环境 + 已安装 CANN 软件包，并配置好 CANN 环境变量：
#   source /usr/local/Ascend/cann/set_env.sh   # 以实际安装路径为准
#
# 目录结构:
#   op_kernel/     - NPU 计算层（add_custom_tiling.h + add_custom_kernel.asc）
#   op_host/       - Host 直调层（add_custom.asc 入口 + data_utils.h）
#   scripts/       - 测试数据生成与精度验证脚本
#
# 适配自昇腾 Ascend C 官方样例 add_custom（CANN asc-tools 仓库）
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(add_custom LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

# ---------------------------------------------------------------------------
# 直调验证可执行文件：./add_custom
# ---------------------------------------------------------------------------
add_executable(add_custom op_host/add_custom.asc)

target_link_libraries(add_custom PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# NPU 架构配置（按实际硬件修改）：
#   dav-2201: Atlas A2 系列（Ascend 910B，默认）
#   dav-3510: Atlas A5 系列
#   dav-2101: Atlas 推理系列（Ascend 310）
# 更多架构取值请参考 CANN 文档「AI 处理器系列」说明
target_compile_options(add_custom PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
