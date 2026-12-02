# op_kernel 侧构建配置
#
# 功能：
#   1. 声明 Ascend C 核函数源码
#   2. 编译核函数（加载 Tiling 动态库），生成 Kernel 库 ascendc_kernels

# 声明核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                                  # 核函数源码目录，该目录下文件（含头文件）整体打包进算子包
    KERNEL_FILE add_custom.cpp
)

# 编译核函数库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将 Kernel 库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
