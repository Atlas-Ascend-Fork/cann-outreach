# =============================================================================
# op_kernel/CMakeLists.txt —— 核函数（Kernel）侧构建
#
# 依赖：顶层 CMakeLists.txt 已 find_package(ASC REQUIRED) 并定义
#       npu_op_package / vendor_name。
# =============================================================================

# 指定核函数源码：OP_TYPE 为算子类型，KERNEL_DIR 为源码目录，
# KERNEL_FILE 为核函数实现文件名（二者共同建立 OP_TYPE 与源文件的映射）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 编译核函数库；TILING_LIBRARY 关联 Host 侧生成的 Tiling 库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
