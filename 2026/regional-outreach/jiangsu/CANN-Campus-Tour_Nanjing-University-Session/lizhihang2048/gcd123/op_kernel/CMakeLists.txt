# ============================================================================
# Gcd123 Kernel 侧构建：Ascend C 核函数按目标芯片编译为算子二进制，
# 并与 Host 侧 Tiling 库（cust_optiling）关联。
# ============================================================================
cmake_minimum_required(VERSION 3.19)

# 收集本目录下 kernel 源码并编译
npu_op_kernel_sources(ascendc_kernels
    KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}
)

npu_op_kernel_library(ascendc_kernels
    SRC_BASE ${CMAKE_CURRENT_SOURCE_DIR}/
    TILING_LIBRARY cust_optiling
)

# 单算子 API 测试程序（cmake -DENABLE_TEST=ON 时编译，
# 需先部署算子包，详见 testcases/CMakeLists.txt）
if(ENABLE_TEST AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/testcases)
    add_subdirectory(testcases)
endif()
