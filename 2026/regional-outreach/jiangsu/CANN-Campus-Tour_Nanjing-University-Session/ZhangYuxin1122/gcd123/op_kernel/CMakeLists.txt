# -------------------------------------------------------------------------
# 核函数侧：编译 AscendC 算子核函数
# -------------------------------------------------------------------------
# 核函数编译选项（--save-temp-files -g 保留中间文件与调试信息，便于定位问题）
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 指定核函数源码，OP_TYPE 必须与 Host 侧原型注册的算子类型一致（Gcd123）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Gcd123
    KERNEL_DIR ./
    KERNEL_FILE gcd123.cpp
)

# 编译核函数库（依赖 Host 侧编译出的 Tiling 库）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
