# ============================================================================
# op_kernel 子目录：核函数（Kernel）侧编译（CANN 9.0 npu_op_* 构建体系）
# ============================================================================

# 1. 设置核函数编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2. 指定核函数源码
#    OP_TYPE：算子类型（大驼峰）
#    KERNEL_DIR：核函数源码目录（该目录下文件整体打包进算子包）
#    KERNEL_FILE：核函数实现文件名
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Relu
    KERNEL_DIR ./
    KERNEL_FILE relu.cpp
)

# 3. 编译核函数库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 4. 添加核函数库到算子包
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
