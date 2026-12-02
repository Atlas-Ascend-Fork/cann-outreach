# ---------------------------------------------------------------------------
# 核函数（Kernel）侧构建文件。
# npu_op_* 系列接口由 CANN 以 CMake modules 形式提供（见顶层 find_package(ASC)）。
# ---------------------------------------------------------------------------

# 声明算子的 kernel 源码并打包进算子包
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                                  # 核函数（Kernel）源码目录，该目录下文件（含头文件）整体打包进算子包
    KERNEL_FILE add_custom.cpp
)

# 编译核函数库（依赖 Host 侧的 Tiling 动态库 cust_optiling）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
