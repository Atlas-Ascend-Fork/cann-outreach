# =============================================================================
# op_kernel —— 算子 Kernel 侧
#   · relu.cpp : Ascend C 核函数（y = max(x, 0)）
#
# 由 scripts/cmake/func.cmake 中的 add_ascendc_kernel_target 调用 Ascend C 编译器
# 编译为各 SoC 的 kernel 二进制，并安装到
#   packages/vendors/<vendor>/op_impl/ai_core/tbe/kernel/<soc>/relu/
# =============================================================================

# Kernel 额外编译选项（调试时可解开：add_ops_compile_options(-g -O0)）
# add_ops_compile_options(-g -O0)

add_ascendc_kernel_target(relu ${CMAKE_CURRENT_SOURCE_DIR}/relu.cpp)

# 说明：Kernel 源码不在安装包内分发（源码包形态需要 op_host/relu_tiling.h 一同落地）。
#       如确需分发源码，可在此追加 install(FILES ...) 并同步安装该头文件。
