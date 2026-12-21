# Kernel 侧 CMakeLists.txt：指定核函数源码并编译核函数库

# 1. 设置核函数编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g --save-temp-files)

# 2. 指定核函数源码
#    OP_TYPE 与算子名（OpDef 注册名）一致；KERNEL_FILE 为核函数入口文件
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE Relu
    KERNEL_DIR ./
    KERNEL_FILE relu.cpp
)

# 3. 编译核函数库（依赖 Host 侧 Tiling 库 cust_optiling）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 4. 共享的 Tiling 定义头文件位于 op_host 目录，加入核函数编译头文件路径
target_include_directories(ascendc_kernels PRIVATE ${CMAKE_SOURCE_DIR}/op_host)

# 5. 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
