# =============================================================================
# InplaceRsqrt —— op_kernel 构建配置 (Kernel 库)
#
# 由根 CMakeLists.txt 通过 add_subdirectory(op_kernel) 引入;
# 依赖根目录已加载的 AddOp 模块与变量: ASCEND_SOC_SERIES。
# =============================================================================

# 构建 Kernel 库 (按目标 SOC 生成 kernel 二进制, 算子包组件之一)
npu_op_library(cust_kernel KERNEL
    ${CMAKE_CURRENT_SOURCE_DIR}/inplacersqrt.cpp
)

# Kernel 源码引用 op_host/ 下的共享 tiling 头文件 (inplacersqrt_tiling.h),
# 补充头文件搜索路径
if (TARGET cust_kernel)
    target_include_directories(cust_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../op_host)
endif()
