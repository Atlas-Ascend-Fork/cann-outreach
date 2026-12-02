# Kernel-side: register Atanh kernel sources, compile the kernel library, add it to the package.
npu_op_kernel_options(ascendc_kernels Atanh OPTIONS -I${CMAKE_SOURCE_DIR}/op_host)

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Atanh
    KERNEL_DIR ./
    KERNEL_FILE atanh.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
