cmake_minimum_required(VERSION 3.16.0)

project(add_custom LANGUAGES CXX)

# 工程根目录
get_filename_component(OP_ROOT ${CMAKE_CURRENT_LIST_DIR} ABSOLUTE)
message(STATUS "add_custom project root: ${OP_ROOT}")

# 需要 Ascend C 环境变量: ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH
if(NOT DEFINED ENV{ASCEND_TOOLKIT_HOME})
    message(WARNING "ASCEND_TOOLKIT_HOME not set, cannot find acl headers.")
endif()

# 将 op_kernel 目录加入包含路径
include_directories(${OP_ROOT}/op_kernel)

# 占位: 实际编译通过 build.sh 调用 cmake 完成
# 此处保留最小可配置入口
set(SRC_HOST_DIR ${OP_ROOT}/op_host)
message(STATUS "op_host dir: ${SRC_HOST_DIR}")
