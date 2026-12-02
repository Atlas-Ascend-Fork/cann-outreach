# =============================================================================
# add_custom 算子 —— 核函数（Kernel）侧构建配置
#
# 由顶层 CMakeLists.txt 经 add_subdirectory(op_kernel) 加载。
# 依赖 find_package(ASC) 提供的 npu_op_* CMake 接口（CANN 软件包提供）。
# =============================================================================

# 1. 设置核函数编译选项（ALL：对工程所有 SOC 目标生效）
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 2. 指定核函数源码：
#    - OP_TYPE      算子类型（大驼峰，与 op_host 原型注册一致）
#    - KERNEL_DIR   核函数源码目录（相对 SRC_BASE），该目录下文件（含头文件）
#                   整体打包进算子包 —— 故 add_custom_tiling.h 需位于本目录
#    - KERNEL_FILE  核函数实现文件（与 OP_TYPE 的下划线命名对应，显式指定更稳妥）
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 3. 编译核函数库：
#    - SRC_BASE       核函数源码根目录
#    - TILING_LIBRARY 依赖的 Host 侧 Tiling 库（由 op_host 的 cust_optiling 提供）
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 4. 将核函数库加入算子包
npu_op_package_add(${vendor_name}
    LIBRARY ascendc_kernels
)
