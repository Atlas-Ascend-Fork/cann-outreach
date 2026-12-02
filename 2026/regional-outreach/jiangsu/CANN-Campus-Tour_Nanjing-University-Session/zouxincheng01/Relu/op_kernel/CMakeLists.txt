# ============================================================
# Relu 算子 Kernel 侧编译配置
# 产物：Relu 算子 Kernel 二进制（由 ASC 包的 AscendC 编译流程生成）
# ============================================================

add_library(relu_kernel SHARED
    relu_ascendc.cpp
)

target_include_directories(relu_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    # Kernel 侧 GET_TILING_DATA 依赖 op_host 下的 TilingData 定义
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host
)

target_compile_options(relu_kernel PRIVATE
    -fPIC
    -fno-stack-protector
)
