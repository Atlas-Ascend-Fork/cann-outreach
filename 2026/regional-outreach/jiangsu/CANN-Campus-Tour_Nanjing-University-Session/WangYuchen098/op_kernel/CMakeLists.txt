# ============================================================================
# Kernel 侧构建规则：Ascend C 核函数编译
# ----------------------------------------------------------------------------
# npu_op_kernel_sources 注册核函数源文件（OP_TYPE 必须与 OpDef 中注册的算子类型同名），
# npu_op_kernel_library 触发 Ascend C 编译，TILING_LIBRARY 让 Kernel 与 Host 共享
# 同一份 TilingData 布局。
# ============================================================================

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR .
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY
        ascendc_kernels
)
