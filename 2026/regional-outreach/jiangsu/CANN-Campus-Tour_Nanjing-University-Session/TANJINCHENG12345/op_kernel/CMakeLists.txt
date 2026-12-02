# add_custom 算子 Kernel 侧 CMakeLists.txt

# 1、使用 npu_op_kernel_options 添加算子编译选项。
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2、使用 npu_op_kernel_sources 指定算子特定目录与编译源文件。
#    OP_TYPE 与 KERNEL_FILE 同时配置，指定算子类型与 Kernel 实现文件的对应关系。
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_FILE add_custom.cpp
)

# 3、使用 npu_op_kernel_library 编译 Kernel 库。
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# 4、添加 kernel 侧 library 到 package
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
