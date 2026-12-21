# Kernel 侧 CMakeLists.txt —— atanh 算子核函数编译

# 1、添加算子编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g --save-temp-files)

# 2、指定算子目录与编译源文件（算子名与文件名一致，无需 OP_TYPE/KERNEL_FILE 特殊配置）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE atanh
)

# 3、编译 Kernel 库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 4、添加 Kernel 侧库到 package
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
