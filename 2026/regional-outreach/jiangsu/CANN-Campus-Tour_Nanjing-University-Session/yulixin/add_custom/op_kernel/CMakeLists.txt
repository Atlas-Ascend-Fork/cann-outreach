# add_custom 算子 —— Kernel 侧构建配置
#
# 描述核函数源码信息并配置编译（Ascend C，由 npu_op_kernel_* 接口驱动 ccec 编译）。

# Kernel 源码：OpType AddCustom 对应核函数实现文件 add_custom.cpp；
# KERNEL_DIR 目录下的文件（含头文件）整体打包进算子包
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# Kernel 侧库：SRC_BASE 须为绝对路径；依赖 Host 侧 Tiling 库 cust_optiling
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel
    TILING_LIBRARY cust_optiling
)

# 共享 Tiling 头文件 add_custom_tiling.h 位于 op_host/ 目录，
# 通过编译选项 -I 将其加入 Kernel 侧头文件搜索路径
npu_op_kernel_options(ascendc_kernels AddCustom
    OPTIONS -I${CMAKE_SOURCE_DIR}/op_host
)

# 将 Kernel 库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
