# ============================================================================
# Kernel 侧构建：编译 Ascend C 核函数
# ============================================================================
# OP_TYPE 为算子类型（大驼峰）；核函数文件名 = 算子类型转小写下划线（add_custom.cpp）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                                  # 核函数源码目录，该目录下文件（含头文件）整体打包进算子包
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
