# =============================================================================
# add_custom —— Kernel（AI Core）侧构建配置
# 指定 Ascend C 核函数源码并编译为算子包中的 Kernel 库
# =============================================================================

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                # 核函数源码目录（该目录下文件含头文件整体打包进算子包）
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
