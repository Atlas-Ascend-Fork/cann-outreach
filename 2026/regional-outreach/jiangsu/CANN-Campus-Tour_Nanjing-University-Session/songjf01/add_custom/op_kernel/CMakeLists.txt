# =============================================================================
# add_custom 算子核函数 (Kernel) 侧构建配置
#
# 流程:
#   1. npu_op_kernel_sources: 声明算子类型、核函数源码目录与入口文件
#   2. npu_op_kernel_library: 编译核函数，依赖 Host 侧 Tiling 库 cust_optiling
#   3. npu_op_package_add:    将核函数库加入算子包
#
# 说明: Kernel 侧 Tiling 数据结构位于 op_host/add_custom_tiling.h，
# 由 add_custom.cpp 通过相对路径 #include 引用。
# =============================================================================

# 算子类型 AddCustom 对应核函数入口文件 add_custom.cpp (算子类型名与文件名的命名转换规则)
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
