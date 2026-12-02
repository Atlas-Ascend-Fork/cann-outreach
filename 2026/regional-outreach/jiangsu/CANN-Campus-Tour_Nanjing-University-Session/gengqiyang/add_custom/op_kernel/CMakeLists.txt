# =============================================================================
# add_custom 算子工程 —— op_kernel 侧 CMakeLists.txt
#
# 功能：
#   1. npu_op_kernel_sources 指定核函数源码（OP_TYPE / KERNEL_DIR / KERNEL_FILE）；
#   2. npu_op_kernel_library 编译核函数库（ascendc_kernels）；
#   3. npu_op_package_add 将核函数库加入算子包。
#
# 说明：
#   - OP_TYPE 需与算子原型注册的 OpType（AddCustom）一致；
#   - KERNEL_FILE 指定核函数实现文件名（add_custom.cpp）；
#   - KERNEL_DIR 下的文件（含头文件 add_custom_tiling.h）整体打包进算子包；
#   - TILING_LIBRARY 依赖 op_host 侧生成的 cust_optiling。
# =============================================================================
# 1. 指定核函数源码
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./                                  # 核函数源码目录（相对 SRC_BASE）
    KERNEL_FILE add_custom.cpp                     # 核函数实现文件名
)

# 2. 编译核函数库
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 3. 添加核函数库到算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
