# gcd123 算子 Kernel 库构建

# 1. 指定核函数源码：实现文件自定义命名为 gcd_custom.cpp，需同时指定 OP_TYPE 与 KERNEL_FILE
npu_op_kernel_sources(gcd123_kernels
    OP_TYPE Gcd123
    KERNEL_DIR ./
    KERNEL_FILE gcd_custom.cpp
)

# 2. 编译核函数（Kernel）库，依赖 Tiling 库
npu_op_kernel_library(gcd123_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 3. 添加 Kernel 侧库到算子包
npu_op_package_add(${package_name}
    LIBRARY gcd123_kernels
)
