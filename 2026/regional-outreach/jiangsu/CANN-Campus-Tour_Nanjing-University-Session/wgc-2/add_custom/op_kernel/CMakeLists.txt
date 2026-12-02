# Kernel 库: 算子类型 AddCustom 对应 op_kernel/add_custom.cpp
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 将 Kernel 库加入算子包
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
