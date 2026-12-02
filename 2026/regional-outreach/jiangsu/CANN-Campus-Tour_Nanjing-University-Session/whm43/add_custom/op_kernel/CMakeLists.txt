# 1. 设置核函数（Kernel）编译选项
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2. 指定核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom                        # 算子类型（与 OpDef 类名一致）
    KERNEL_DIR ./                            # 核函数源码目录（该目录文件整体打包进算子包）
    KERNEL_FILE add_custom.cpp               # 核函数实现文件名
)

# 3. 编译核函数库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling             # 依赖的 Host 侧 Tiling 库
)

# 4. 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
