# 核函数（Kernel）侧构建文件：指定核函数源码并配置编译

# 声明算子类型、核函数源码目录与入口文件。
# KERNEL_DIR 下的文件（含头文件 add_custom_tiling.h）将整体打包进算子包，
# 因此 Host 侧通过 ../op_kernel/add_custom_tiling.h 引用的头文件可一并参与 Kernel 编译。
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 编译核函数库，并链接 Host 侧 Tiling 库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库打包进算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
