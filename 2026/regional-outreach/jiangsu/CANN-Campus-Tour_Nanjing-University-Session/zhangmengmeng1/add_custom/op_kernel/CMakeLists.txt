# =============================================================
# add_custom 算子 - Kernel侧构建配置
# 编译 Ascend C 核函数并打包进算子包
# =============================================================

# 声明核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                                  # 核函数源码目录，该目录下文件（含头文件）整体打包进算子包
    KERNEL_FILE add_custom.cpp
)

# 编译核函数静态库，依赖 Host 侧 Tiling 动态库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
