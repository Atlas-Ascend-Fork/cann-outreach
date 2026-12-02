# ============================================================================
# gcd123 算子构建配置(入口)
#
# 构建流程(由 build.sh 驱动, 也可手动执行):
#   1. source CANN 的 set_env.sh 后, 在 build/ 目录执行:
#        cmake .. -DCMAKE_BUILD_TYPE=Release \
#                 -DASCEND_HOME_PATH=<CANN工具包路径> \
#                 -DSOC_VERSION=Ascend910B
#        make -j
#   2. op_host  使用 msopconvert 生成算子 Proto 与 Host 库;
#   3. op_kernel 使用 AscendC 编译器生成算子 Kernel 二进制;
#   4. 产物统一输出至 <工程根目录>/output/:
#        output/
#        ├── gcd123.op                    算子 Proto
#        ├── libgcd123*.so                Host 侧库(Tiling 实现)
#        └── kernels/<SOC_VERSION>/
#            └── gcd123_kernel.bin        算子 Kernel 二进制
# ============================================================================
cmake_minimum_required(VERSION 3.16)
project(gcd123 CXX)

# ----------------------------- 构建参数 -----------------------------
# 算子名称
set(OP_NAME "gcd123" CACHE STRING "要构建的算子名称" FORCE)
# 目标芯片架构, 例如: Ascend910B、Ascend310P3
set(SOC_VERSION "Ascend910B" CACHE STRING "目标芯片架构")
# CANN 工具包路径
set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit" CACHE PATH "CANN 工具包路径")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ----------------------------- 输出目录 -----------------------------
set(OP_OUTPUT_DIR ${CMAKE_SOURCE_DIR}/output)
set(OP_PROTO_DIR ${OP_OUTPUT_DIR})
set(OP_KERNEL_DIR ${OP_OUTPUT_DIR}/kernels/${SOC_VERSION})

message(STATUS "OP_NAME          = ${OP_NAME}")
message(STATUS "SOC_VERSION      = ${SOC_VERSION}")
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")
message(STATUS "OP_OUTPUT_DIR    = ${OP_OUTPUT_DIR}")

add_subdirectory(op_host)
add_subdirectory(op_kernel)
