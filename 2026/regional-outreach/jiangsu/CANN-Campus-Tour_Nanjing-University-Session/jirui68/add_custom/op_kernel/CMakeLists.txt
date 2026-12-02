# ============================================================================
# op_kernel/CMakeLists.txt —— Kernel 侧库编译
#
# 1. npu_op_kernel_options  配置核函数编译选项
# 2. npu_op_kernel_sources  指定算子类型、核函数目录与实现文件
# 3. npu_op_kernel_library  编译核函数库
# 4. npu_op_package_add     将核函数库加入算子包
# ============================================================================

# 1. 配置核函数编译选项（-g 便于调试）
npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g)

# 2. 指定核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom                    # 算子类型（与 Host 侧原型注册的 OpType 一致）
    KERNEL_DIR ./                        # 核函数源码目录（相对于 SRC_BASE），整体打包进算子包
    KERNEL_FILE add_custom.cpp           # 核函数实现文件名
)

# 3. 编译核函数库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}  # 核函数侧源码根目录（op_kernel/）
    TILING_LIBRARY cust_optiling           # 依赖的 Tiling 库
)

# 4. 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
