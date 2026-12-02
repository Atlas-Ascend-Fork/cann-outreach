# Kernel侧构建文件：指定核函数源码并编译核函数库

# 指定核函数源码：
#   OP_TYPE    —— 与Host侧注册的算子名称一致（Relu）
#   KERNEL_DIR —— 核函数源码目录，该目录下文件（含头文件）整体打包进算子包
#   KERNEL_FILE—— 核函数实现文件名
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Relu
    KERNEL_DIR ./
    KERNEL_FILE relu.cpp
)

# 编译核函数库（依赖Host侧Tiling库 cust_optiling）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 添加核函数库到算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
