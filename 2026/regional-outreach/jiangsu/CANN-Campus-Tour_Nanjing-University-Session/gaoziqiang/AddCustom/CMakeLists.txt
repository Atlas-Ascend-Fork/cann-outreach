cmake_minimum_required(VERSION 3.19.0)
project(AddCustom)

# 构建目标（AI处理器系列）与厂商名：可通过命令行 -D 覆盖
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
set(vendor_name "customize" CACHE STRING "Operator package vendor")

find_package(ASC REQUIRED)

# 生成自定义算子安装包（*.run）
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# Host 侧：算子原型注册、shape推导、tiling
add_subdirectory(op_host)

# Kernel 侧：核函数编译
add_subdirectory(op_kernel)
