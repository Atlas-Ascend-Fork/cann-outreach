# ===========================================================================
# AddCustom 算子工程 —— Kernel 侧 CMake 配置
#
# 使用 CANN 软件包提供的 npu_op_kernel_* 系列 CMake 接口：
#   1. npu_op_kernel_options  : 设置核函数编译选项
#   2. npu_op_kernel_sources  : 指定算子类型 / 核函数目录 / 核函数实现文件
#   3. npu_op_kernel_library  : 编译核函数库（依赖 op_host 生成的 Tiling 库）
#   4. npu_op_package_add     : 将核函数库加入算子包
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. 设置核函数（Kernel）编译选项
# ---------------------------------------------------------------------------
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# ---------------------------------------------------------------------------
# 2. 指定核函数源码
#    OP_TYPE    : 算子类型（大驼峰），需与 op_host 中注册的算子类型一致
#    KERNEL_DIR : 核函数源码目录（该目录下的文件将整体打包进算子包）
#    KERNEL_FILE: 核函数实现文件名
# ---------------------------------------------------------------------------
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 核函数需引用 op_host 下的 TilingData 定义（add_custom_tiling.h）
target_include_directories(ascendc_kernels PRIVATE ${CMAKE_SOURCE_DIR}/op_host)

# ---------------------------------------------------------------------------
# 3. 编译核函数库
#    SRC_BASE      : 核函数源码根目录
#    TILING_LIBRARY: 依赖的 Tiling 库（由 op_host 生成）
# ---------------------------------------------------------------------------
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# ---------------------------------------------------------------------------
# 4. 将核函数库加入算子包
# ---------------------------------------------------------------------------
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
