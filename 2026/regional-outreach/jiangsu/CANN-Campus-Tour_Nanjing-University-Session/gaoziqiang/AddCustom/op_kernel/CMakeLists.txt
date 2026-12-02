# Kernel 侧：编译核函数
# 1. 核函数编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2. 指定核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_FILE add_custom.cpp
)

# 3. 编译核函数库（tiling头文件所在目录需可被包含）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 4. 加入算子包
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
