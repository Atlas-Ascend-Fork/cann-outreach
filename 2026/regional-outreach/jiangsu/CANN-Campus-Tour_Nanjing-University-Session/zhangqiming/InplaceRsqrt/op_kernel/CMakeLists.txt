npu_op_kernel_sources(ascendc_kernels
    OP_TYPE InplaceRsqrt
    KERNEL_DIR ./                                  # 核函数源码目录，目录下文件（含头文件）整体打包进算子包
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
