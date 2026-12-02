# =============================================================================
# gcd123 —— Kernel 侧构建
#
# 使用 ccec（AscendC 编译器）编译 op_kernel/gcd123_kernel.cpp，
# 生成 Kernel 侧内核产物。Kernel 侧需共享 Host 侧的 tiling 头文件，
# 故将 op_host/gcd123 加入 include 路径。
# =============================================================================

set(GCD123_KERNEL_SRC       "${CMAKE_CURRENT_SOURCE_DIR}/gcd123_kernel.cpp")
set(GCD123_TILING_INC_DIR   "${CMAKE_SOURCE_DIR}/op_host/gcd123")
set(GCD123_KERNEL_OUT       "${CMAKE_BINARY_DIR}/op_kernel/gcd123_kernel")

# ccec 具体参数随 CANN 版本略有差异，接入时可按官方文档微调
add_custom_command(
    OUTPUT "${GCD123_KERNEL_OUT}"
    COMMAND ccec
        --soc_version=${SOC_VERSION}
        --save-bc
        -I "${GCD123_TILING_INC_DIR}"
        -o "${GCD123_KERNEL_OUT}"
        "${GCD123_KERNEL_SRC}"
    DEPENDS "${GCD123_KERNEL_SRC}"
    COMMENT "Compiling gcd123 AscendC kernel with ccec (soc=${SOC_VERSION})"
)

add_custom_target(gcd123_kernel ALL DEPENDS "${GCD123_KERNEL_OUT}")
