# ---------------------------------------------------------------------------
# add_custom 自定义算子工程根 CMakeLists.txt
#
# 使用 CANN 提供的 npu_op_package / find_package(ASC) 完成算子包的配置：
#   - package_name : add_custom（custom_opp_*.run 安装包名）
#   - 默认 SoC     : ascend910b（可通过 -DASCEND_COMPUTE_UNIT 覆盖）
# 子目录 op_host（原型/推导/tiling）与 op_kernel（Ascend C kernel）各自
# 维护自己的 CMakeLists.txt，由本工程统一挂载。
# ---------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16.0)
project(add_custom_op_prj)

# CANN 工具链（ASCEND_HOME_PATH 由 build.sh 导出）
find_package(ASC REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 目标芯片：本算子仅注册 ascend910b；其他芯片请在
# op_host/add_custom_def.cpp 的 AddConfig 中追加，并在此处同步指定。
if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT ascend910b)
endif()

set(package_name add_custom)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)

message(WARNING "提示：cmake 'make' 默认不编译 kernel 二进制，请使用 bash build.sh 完成完整构建。")