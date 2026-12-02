# =============================================================================
# add_custom 算子 Kernel 侧构建配置：
#   1. npu_op_kernel_sources:  声明核函数算子类型与源码
#   2. npu_op_kernel_library:  编译 Ascend C 核函数（.o）
#   3. npu_op_package_add:     将核函数库加入算子包
# =============================================================================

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
