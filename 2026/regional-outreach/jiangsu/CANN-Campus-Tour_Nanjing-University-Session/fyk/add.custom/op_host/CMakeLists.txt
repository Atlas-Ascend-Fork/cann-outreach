# ------------------------------------------------------------------------------
# op_host CMake 配置
#
# 职责:
#   1. 使用 CANN 提供的 build_ops.cmake 解析 op_def 定义文件（.tde.def -> .json）。
#   2. 编译 Host 侧 tiling 动态库（见 op_tiling/）。
# ------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)
project(op_host)

set(OP_NAME add_custom)

# CANN 工具链根目录（由 build.sh 注入）
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()

# 引入 CANN 算子构建模块（解析 op_def、生成注册信息）
include(${ASCEND_HOME_PATH}/ascend-toolkit/latest/x86_64-linux/tools/opp/parser/build_ops.cmake)

# 解析算子定义
parse_op_def(
    NAME      ${OP_NAME}
    OPDEF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_def
    OUT_DIR   ${CMAKE_BINARY_DIR}/op_host/op_proto
)

# 编译 tiling
add_subdirectory(op_tiling)
