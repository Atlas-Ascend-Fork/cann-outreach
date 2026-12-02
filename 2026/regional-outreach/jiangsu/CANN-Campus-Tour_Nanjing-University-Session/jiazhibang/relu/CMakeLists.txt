# ============================================================================
# Relu 算子工程顶层 CMakeLists（CANN 9.0 npu_op_* 构建体系）
# 前置：已 source CANN 安装目录的 set_env.sh（Linux 开发环境）
# ============================================================================
cmake_minimum_required(VERSION 3.19.0)
project(opp)

# 1. 构建配置（也可通过 CMakePresets.json 或命令行 -D 传入）
#    ascendxxx 为 AI 处理器型号占位符，请替换为实际型号（如 Ascend910B3）
set(ASCEND_SOC_SERIES "ascendxxx" CACHE STRING "AI processor series")
set(vendor_name "customize" CACHE STRING "Operator package vendor")
find_package(ASC REQUIRED)

# 2. 设置算子工程编译产物形态
#    vendor_name 用于区分不同厂商的算子包
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN                                   # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
        ENABLE_SOURCE_PACKAGE True             # 是否将源码打包到 run 包中
)

# 3. 添加需要进行编译的子目录
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
