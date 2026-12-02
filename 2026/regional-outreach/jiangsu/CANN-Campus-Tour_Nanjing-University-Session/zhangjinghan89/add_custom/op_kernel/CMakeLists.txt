# op_kernel 侧构建配置：
# 1. 声明核函数源码（KERNEL_DIR 下文件整体打包进算子包）；
# 2. 编译核函数库并加载 Host 侧 Tiling 动态库；
# 3. 将核函数库加入算子包。

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
