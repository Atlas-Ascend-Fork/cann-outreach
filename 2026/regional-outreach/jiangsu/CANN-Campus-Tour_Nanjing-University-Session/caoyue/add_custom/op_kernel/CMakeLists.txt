# ---------------------------------------------------------------------------
# op_kernel/CMakeLists.txt - Ascend C kernel 编译配置
#
# 通过 CANN 提供的 npu_op_kernel_sources / npu_op_kernel_library 宏：
#   - 收集本目录全部 kernel 源文件（*.cpp）
#   - 关联 host 侧 tiling 库（cust_optiling）以解析 tilingKey 模板参数
#   - 产物挂到算子包（${package_name}）
# ---------------------------------------------------------------------------

file(GLOB_RECURSE ALL_KERNEL_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.cpp)

npu_op_kernel_sources(ascendc_kernels
    OP_TYPE OP
    KERNEL_DIR .
    KERNEL_FILE ${ALL_KERNEL_FILES}
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}
    TILING_LIBRARY cust_optiling
)

npu_op_package_add(${package_name}
    LIBRARY
        ascendc_kernels
)