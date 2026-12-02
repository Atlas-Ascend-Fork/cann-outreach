# =============================================================================
# add_custom 算子工程 —— op_kernel 侧 CMakeLists.txt
# 构建 AscendC 核函数（Kernel）库，并打包进算子包。
# =============================================================================

# 声明 kernel 源码：算子类型、kernel 目录、核函数文件
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 构建 kernel 库，并链接 host 侧 tiling 库（cust_optiling）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将 kernel 库打包进算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
