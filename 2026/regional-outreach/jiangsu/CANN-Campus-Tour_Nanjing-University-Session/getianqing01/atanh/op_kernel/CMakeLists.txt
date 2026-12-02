# Kernel 侧：指定核函数源码并配置编译
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Gcd123
    KERNEL_DIR ./                  # 该目录下源码（含头文件）整体打包进算子包
    KERNEL_FILE gcd123.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
