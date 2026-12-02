# =============================================================================
# add_custom 算子 Kernel 侧 CMakeLists.txt
#
# 编译 Ascend C 算子核函数（add_custom.cpp），并加入算子包。
# =============================================================================

# -----------------------------------------------------------------------------
# 1. 设置核函数（Kernel）编译选项
# -----------------------------------------------------------------------------
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# -----------------------------------------------------------------------------
# 2. 指定核函数（Kernel）源码
#    OP_TYPE  需与 Host 侧算子原型注册的算子类型一致（AddCustom）；
#    KERNEL_DIR 为 Kernel 源码相对于 SRC_BASE 的目录；
#    KERNEL_FILE 为核函数实现文件名（AddCustom 按下划线转换默认即 add_custom.cpp，
#    此处显式指定以明确对应关系）。
# -----------------------------------------------------------------------------
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# -----------------------------------------------------------------------------
# 3. 编译核函数（Kernel）库
#    SRC_BASE 需配置绝对路径；TILING_LIBRARY 指定依赖的 Tiling 库。
# -----------------------------------------------------------------------------
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_SOURCE_DIR}/op_kernel/
    TILING_LIBRARY cust_optiling
)

# -----------------------------------------------------------------------------
# 4. 将核函数（Kernel）库加入算子包
# -----------------------------------------------------------------------------
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
