# =============================================================================
# add_custom 算子工程顶层构建配置
#
# 依赖 CANN 软件包提供的 npu_op_* 系列 CMake modules
# （参考 CANN 文档《Aclnn 算子工程化开发快速入门》及 CMake 函数参考）。
#
# 等价的手动构建命令（推荐直接使用 build.sh）：
#   cmake -S . -B build \
#         -DCMAKE_BUILD_TYPE=Release \
#         -DASCEND_CANN_PACKAGE_PATH=<CANN 安装路径> \
#         -DASCEND_COMPUTE_UNIT=<目标 AI 处理器>
#   cmake --build build --target binary package --parallel 8
# =============================================================================

cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 在加载 ASC 前配置构建目标。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
# 更换目标 AI 处理器时，请同步修改 op_host/add_custom.cpp 中的 AddConfig。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包：TYPE RUN 生成 .run 格式的算子安装包
npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
