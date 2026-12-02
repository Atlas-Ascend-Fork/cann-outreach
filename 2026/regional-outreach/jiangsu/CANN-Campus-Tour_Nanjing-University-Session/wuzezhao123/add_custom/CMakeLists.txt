# =============================================================================
# add_custom 算子工程顶层构建配置
#
# 构建流程：
#   1. find_package(ASC) 查找 CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口）
#   2. npu_op_package 声明算子包
#   3. 编译 op_host（Tiling 动态库 + aclnn 单算子 API 动态库）
#   4. 编译 op_kernel（Ascend C 核函数）
#   5. 打包生成 .run 格式算子安装包
# =============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 在加载 ASC 前配置构建目标（AI 处理器系列）。CACHE 默认值允许用 cmake -D 或 preset 覆盖。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series, e.g. ascend910b / ascend310p3")
endif()

# 算子包厂商名，对应部署路径 $ASCEND_OPP_PATH/vendors/<vendor_name>/
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
find_package(ASC REQUIRED)

# 声明算子包
npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
