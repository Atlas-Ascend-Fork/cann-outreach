# Kernel 侧：编译 Ascend C 核函数并加入算子包

# 1. 设置核函数编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2. 指定核函数源码（OP_TYPE 为算子类型，KERNEL_FILE 为核函数实现文件名）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE ReluCustom
    KERNEL_DIR ./
    KERNEL_FILE relu_custom.cpp
)

# 3. 编译核函数库（依赖 Host 侧 Tiling 库）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 4. 添加核函数库到算子包
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
