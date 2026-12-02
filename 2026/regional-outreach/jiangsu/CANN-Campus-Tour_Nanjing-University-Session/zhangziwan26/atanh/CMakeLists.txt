# atanh 算子构建配置
#
# 根 CMakeLists.txt 负责：
#   1. 校验并传入 CANN 工具链路径与目标芯片型号；
#   2. 配置 AscendC 核函数编译器；
#   3. 聚合 op_host（Host 共享库）与 op_kernel（核函数 .o）的构建与安装。
#
# 由 build.sh 调用，也可手动指定变量：
#   cmake -DCANN_PACKAGE_PATH=/path/to/cann -DCANN_SOC_VERSION=Ascend910B

cmake_minimum_required(VERSION 3.13)
project(atanh LANGUAGES C CXX)

# CANN 工具链路径（默认标准安装位置，可被 build.sh / 用户覆盖）
if (NOT DEFINED CANN_PACKAGE_PATH)
    set(CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "CANN_PACKAGE_PATH = ${CANN_PACKAGE_PATH}")

# 目标昇腾芯片型号（决定核函数编译目标，如 Ascend910B / Ascend310B 等）
if (NOT DEFINED CANN_SOC_VERSION)
    set(CANN_SOC_VERSION "Ascend910B")
endif()
message(STATUS "CANN_SOC_VERSION  = ${CANN_SOC_VERSION}")

# AscendC 核函数编译器（不同 CANN 版本路径可能略有差异，可按需调整）
set(CANN_ASCENDC_COMPILER
    "${CANN_PACKAGE_PATH}/tools/ascendc/ascendc_compiler")

# 统一 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 聚合构建
add_subdirectory(op_host)
add_subdirectory(op_kernel)
