# 收集本目录下的 Kernel 源码，编译为 Ascend C 算子核函数二进制。
npu_op_kernel_sources(ascendc_kernels
    KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
    TILING_LIBRARY cust_optiling
)
