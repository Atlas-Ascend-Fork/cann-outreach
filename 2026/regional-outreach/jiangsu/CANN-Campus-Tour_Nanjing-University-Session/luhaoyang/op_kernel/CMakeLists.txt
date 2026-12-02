# =============================================================================
# Kernel（核函数）侧构建配置
#
# 1. npu_op_kernel_sources  指定算子类型与核函数源文件
#      OP_TYPE AddCustom    —— 算子类型（与 ops 命名空间注册的类名一致）
#      KERNEL_FILE          —— 核函数实现文件名
# 2. npu_op_kernel_library  编译核函数库（依赖 Host 侧生成的 Tiling 库 cust_optiling）
# 3. npu_op_package_add     将核函数库加入算子包
# =============================================================================

# 1. 指定核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                          # 核函数源码目录（含头文件整体打包进算子包）
    KERNEL_FILE add_custom.cpp             # 核函数实现文件名
)

# 2. 编译核函数库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}   # 核函数源码根目录
    TILING_LIBRARY cust_optiling           # 依赖的 Tiling 库
)

# 3. 添加核函数库至算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
