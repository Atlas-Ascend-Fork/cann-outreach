# atanh 算子核函数（Kernel）侧构建文件

# 声明核函数源码：op_kernel 目录下的文件（含头文件）整体打包进算子包
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Atanh
    KERNEL_DIR ./
    KERNEL_FILE atanh.cpp
)

# 编译核函数为 .o 文件
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
