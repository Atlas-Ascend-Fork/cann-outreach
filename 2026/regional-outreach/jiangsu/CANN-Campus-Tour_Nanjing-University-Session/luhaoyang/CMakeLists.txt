# =============================================================================
# add_custom 自定义算子工程顶层构建配置
#
# 依赖: CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口），
#       需先 source CANN 环境（设置 ASCEND_HOME_PATH 等）。
#
# 构建:
#   cmake -S . -B build
#   cmake --build build --target binary package --parallel 8
# 或直接使用顶层入口脚本: ./build.sh
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 构建目标（AI 处理器系列）。
# 默认 ascend910b（Atlas A2 系列 910B），可用 cmake -DASCEND_SOC_SERIES=xxx 覆盖。
# 注意: 修改后需与 op_host/add_custom.cpp 中 AddConfig(...) 保持一致。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()

# 算子包厂商名，用于区分不同厂商的算子包
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 定义算子工程编译产物形态:
#   TYPE RUN        —— 生成 .run 安装包，部署到 $ASCEND_OPP_PATH/vendors/<vendor>/
#   INSTALL_PATH    —— 安装包输出位置
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host 侧与 Kernel（核函数）侧子目录
add_subdirectory(op_host)
add_subdirectory(op_kernel)
