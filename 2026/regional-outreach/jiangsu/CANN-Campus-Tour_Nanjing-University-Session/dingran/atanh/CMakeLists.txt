# atanh 算子工程构建配置（CANN 8.x/9.x，npu_op_package 流程）
#
# 说明：
#   - find_package(ASC) 依赖 ASCEND_HOME_PATH 环境变量指向 CANN 安装根目录
#   - 芯片型号默认 ascend910b，可用 -DASCEND_COMPUTE_UNIT=xxx 覆盖
#   - 本文件为构建配置入口，推荐统一使用 build.sh 编译

cmake_minimum_required(VERSION 3.16.0)
project(atanh_op_prj)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "未设置环境变量 ASCEND_HOME_PATH，请指向 CANN 安装根目录，"
                        "例如：export ASCEND_HOME_PATH=/usr/local/Ascend/cann")
endif()

find_package(ASC REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 本算子当前仅注册 ascend910b；如需支持其他芯片，
# 请在 op_host/atanh_def.cpp 的 AddConfig 中追加并在此同步
if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT ascend910b)
endif()

# 算子包名（opp 包：atanh；aclnn 接口：aclnnAtanh / aclnnAtanhGetWorkspaceSize）
set(package_name atanh)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
    add_subdirectory(op_host)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
    add_subdirectory(op_kernel)
endif()

message(WARNING "cmake 'make' does NOT build kernel binary by default. Use: bash build.sh")
