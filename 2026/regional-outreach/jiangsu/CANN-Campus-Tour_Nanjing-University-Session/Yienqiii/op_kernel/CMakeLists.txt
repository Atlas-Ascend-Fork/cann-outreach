# op_kernel 目录：编译核函数库
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Gcd123
    KERNEL_DIR ./
    KERNEL_FILE gcd123.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
