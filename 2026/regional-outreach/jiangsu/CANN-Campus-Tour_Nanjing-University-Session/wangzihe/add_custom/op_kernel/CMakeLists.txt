# =============================================================================
# add_custom 算子 - Kernel 侧构建配置
#
# 编译内容：
#   ascendc_kernels : 核函数静态库（使用毕昇编译器编译 add_custom.cpp）
# =============================================================================

# 1. 指定核函数源码：算子类型、源码目录、核函数实现文件名
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 2. 编译核函数库（依赖 Host 侧 Tiling 库 cust_optiling）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 3. 将核函数库添加到算子包
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
