# 核函数（Kernel）侧编译

# 1. 指定核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom                              # 算子类型
    KERNEL_DIR ./                                  # 核函数源码目录，该目录下文件（含头文件）整体打包进算子包
    KERNEL_FILE add_custom.cpp                     # 核函数实现文件名
)

# 2. 编译核函数库，依赖op_host编译出的Tiling库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 3. 添加核函数库到package
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
