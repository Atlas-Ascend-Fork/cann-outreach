# ============================================================================
# Gcd123 自定义算子工程（Ascend C 工程化算子开发）
#
# 目录结构：
#   op_host/     Host 侧实现：算子原型注册（OpDef）、InferShape、TilingFunc
#   op_kernel/   Kernel 侧实现：Ascend C 核函数、TilingData 定义、testcases 测试
#   scripts/     打包部署脚本与 msopgen 原型定义（gcd123.json）
#
# 依赖 CANN 包提供的 cmake 函数：npu_op_code_gen / npu_op_library /
# npu_op_kernel_sources / npu_op_kernel_library。
# ============================================================================
cmake_minimum_required(VERSION 3.19)
project(gcd123 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann" CACHE PATH
    "CANN 安装路径，请按实际环境修改")
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING
    "AI 处理器型号（与 op_host/gcd123.cpp 中 AddConfig 保持一致）")
set(ENABLE_TEST OFF CACHE BOOL
    "是否编译 op_kernel/testcases 下的单算子 API 测试程序")

# Host 侧 aclnn 原型自动生成目录
set(ASCEND_AUTOGEN_PATH ${CMAKE_BINARY_DIR}/autogen)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})

add_subdirectory(op_host)
add_subdirectory(op_kernel)
