# Kernel 侧构建：指定核函数源码并配置编译
# 指定算子对应的核函数源文件（该目录下文件整体打包进算子包）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                  # 核函数源码目录
    KERNEL_FILE add_custom.cpp
)

# 编译核函数库，依赖 Host 侧 Tiling 库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
