# =============================================================================
# add_custom 算子工程顶层 CMakeLists.txt
#
# 本工程采用 CANN「工程化算子开发」方式构建：
#   - find_package(ASC) 加载 CANN 算子工程构建系统；
#   - npu_op_package 定义算子包（RUN 模式，生成 custom_opp_*.run 安装包）；
#   - op_host/ 子目录编译 Host 侧库（aclnn 调用库 / 入图原型库 / Tiling 库）；
#   - op_kernel/ 子目录编译 Ascend C 算子核函数。
#
# 前置条件：CANN 8.0.RC2 及以上（CANN 软件包内置 ascendc_kernel_cmake 构建系统）。
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(opp)

# -----------------------------------------------------------------------------
# 1. 编译配置（必改参数）
# -----------------------------------------------------------------------------
# 构建目标（AI处理器系列），输入不区分大小写，取值需与
# op_host/add_custom.cpp 中的 AddConfig 保持一致。
# 注意：npu-smi info 查询到的设备型号不是构建目标取值，
# 产品与取值的对应关系请参考 CANN 文档「产品形态说明」表。
set(ASCEND_SOC_SERIES "Ascend910B" CACHE STRING "AI processor series")

# 厂商名称，用于形成安装目录 vendors/<vendor_name>，避免与其他厂商算子包冲突
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# CANN 软件包路径（默认安装路径为 /usr/local/Ascend/cann，如需修改请通过 -D 指定）
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann" CACHE PATH "CANN software package path")
endif()

# -----------------------------------------------------------------------------
# 2. 查找 CANN 算子工程构建系统
# -----------------------------------------------------------------------------
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# -----------------------------------------------------------------------------
# 3. 定义算子包
# RUN 模式：生成 custom_opp_<os>_<arch>.run 自定义算子安装包
# -----------------------------------------------------------------------------
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True    # 将核函数（Kernel）源码打包到 run 包（支持在线编译 / ATC 入图场景）
        ENABLE_BINARY_PACKAGE True    # 编译 Kernel 二进制（单算子 API 调用场景必需）
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# -----------------------------------------------------------------------------
# 4. 添加子目录
# -----------------------------------------------------------------------------
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
