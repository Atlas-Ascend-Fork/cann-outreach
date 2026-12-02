# =============================================================================
# 核函数（Kernel）侧构建配置
#
# 1. npu_op_kernel_sources：声明算子类型与核函数源码；
#    KERNEL_DIR 目录下的文件（含头文件）整体打包进算子包（op_impl）。
# 2. npu_op_kernel_library：编译核函数源码，加载 Tiling 动态库
#    （cust_optiling），生成核函数静态库 libkernels.a。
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
