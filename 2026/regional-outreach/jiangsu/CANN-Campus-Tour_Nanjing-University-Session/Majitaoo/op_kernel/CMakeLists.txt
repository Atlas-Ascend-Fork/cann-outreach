# 1、使用npu_op_kernel_options添加算子编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2、使用npu_op_kernel_sources指定算子特定目录与编译源文件
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom                               # 算子类型（与算子原型注册一致）
    KERNEL_DIR ./                                   # 核函数源码目录（与SRC_BASE拼接）
    KERNEL_FILE add_custom.cpp                      # 核函数实现文件名
)

# 3、使用npu_op_kernel_library编译Kernel库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/           # 核函数侧源码的根目录
    TILING_LIBRARY cust_optiling                    # 依赖的Tiling库
)

# 4、使用npu_op_package_add添加Kernel侧库到package
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
