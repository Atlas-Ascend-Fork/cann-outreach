# =============================================================================
# add_custom 算子 - op_kernel CMakeLists.txt
# 指定核函数源码并编译核函数（Kernel）侧库。
# =============================================================================

# 核函数编译选项（保存临时文件、带调试信息，便于开发阶段排查）。
npu_op_kernel_options(ascendc_kernels ALL OPTIONS --save-temp-files -g)

# 指定核函数源码。
#   OP_TYPE     : 算子类型（与 Host 侧 OpDef 注册名一致，决定内核入口名 add_custom）。
#   KERNEL_DIR  : 核函数源码目录（该目录下文件，含头文件，整体打包进算子包）。
#   KERNEL_FILE : 核函数实现文件名。
npu_op_kernel_sources(ascendc_kernels
    OP_TYPE AddCustom
    KERNEL_DIR ./
    KERNEL_FILE add_custom.cpp
)

# 编译核函数库。
#   SRC_BASE       : 核函数源码根目录。
#   TILING_LIBRARY : 依赖的 Host 侧 Tiling 库。
npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

# 将核函数库加入算子包。
npu_op_package_add(${package_name}
    LIBRARY ascendc_kernels
)
