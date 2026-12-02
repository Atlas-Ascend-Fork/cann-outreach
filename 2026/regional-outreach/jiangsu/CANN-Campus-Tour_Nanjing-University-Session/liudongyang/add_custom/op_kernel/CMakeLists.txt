# op_kernel 侧构建文件：指定核函数源码并配置 Ascend C 编译

# 注册核函数源码
#   OP_TYPE    : 算子类型（与 Host 侧 OpDef 名一致，用于匹配入口函数 add_custom）
#   KERNEL_DIR : 核函数源码目录（该目录文件整体打包进算子包）
#   KERNEL_FILE: 核函数实现文件
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 编译核函数库
#   SRC_BASE      : 源码基准目录
#   TILING_LIBRARY: 依赖的 Host 侧 Tiling 库（cust_optiling）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
