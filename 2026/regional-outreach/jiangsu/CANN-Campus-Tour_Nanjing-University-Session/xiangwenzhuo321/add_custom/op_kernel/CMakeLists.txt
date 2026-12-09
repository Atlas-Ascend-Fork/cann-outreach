# Kernel 侧编译: 配置核函数编译选项、指定核函数源码、编译并加入算子包

# 1. 设置核函数编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2. 指定核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom                              # 算子类型
    KERNEL_DIR ./                                  # 核函数源码目录（含 add_custom_tiling.h，整体打包进算子包）
    KERNEL_FILE add_custom.cpp                     # 核函数实现文件名
)

# 3. 编译核函数库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/        # 核函数源码根目录
    TILING_LIBRARY cust_optiling                   # 依赖的 Tiling 库
)

# 4. 添加核函数库到算子包
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
