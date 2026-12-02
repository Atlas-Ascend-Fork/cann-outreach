# Kernel 侧构建配置：编译 Ascend C 核函数
# 依赖顶层 CMakeLists.txt 中已创建的 ${package_name} 算子包
# 以及 op_host 侧已声明的 Tiling 库 cust_optiling 和代码生成产物

# 1. 设置核函数编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g)

# 2. 指定核函数源码（OP_TYPE 与算子原型注册的算子类型一致）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Relu
    KERNEL_DIR ./
    KERNEL_FILE relu.cpp
)

# 3. 编译核函数库（SRC_BASE 为核函数源码根目录，需为绝对路径）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 4. 将核函数库添加到算子包
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
