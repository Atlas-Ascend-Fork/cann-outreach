# Relu 自定义算子工程顶层 CMakeLists.txt
# 依赖 CANN 软件包提供的 ASC CMake modules（npu_op_* 系列接口）
cmake_minimum_required(VERSION 3.19.0)
project(Relu)

# 构建目标：AI 处理器系列。
# 注意：请替换为实际硬件系列（如 Ascend910B / Ascend310P 等），
# 且必须与 op_host/relu.cpp 中 AddConfig 的取值保持一致。
# 可通过 cmake -DASCEND_COMPUTE_UNIT=xxx 覆盖。
set(ASCEND_COMPUTE_UNIT "ascendxxx" CACHE STRING "AI processor series")
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 CMake modules
find_package(ASC REQUIRED)

# 设置算子工程编译产物形态：RUN（生成算子 run 安装包）
npu_op_package(${vendor_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 添加 Host / Kernel 子目录
add_subdirectory(op_host)
add_subdirectory(op_kernel)
