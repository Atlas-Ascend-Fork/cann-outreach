# AddCustom 算子 Kernel 侧构建文件
#
# 职责：
#  - 编译 Ascend C 核函数代码
#  - 链接 Host 侧 Tiling 库以获取 TilingData 定义
#  - 打包为核函数二进制供 AI Core 执行

# 声明核函数源码文件与算子类型
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 编译核函数并链接 Tiling 库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库添加到算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)