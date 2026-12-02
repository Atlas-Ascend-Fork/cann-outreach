# =============================================================================
# InplaceRsqrt 自定义算子 —— 根构建配置
#
# 构建入口: ./build.sh (或手工 cmake, 详见 README.md)
# 依赖:     CANN 工具包 (Ascend toolkit), 通过 ASCEND_HOME_PATH 指定
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(InplaceRsqrt LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------ 可配置项 ------------------------------
# 目标 AI 处理器系列 (与 host 侧 AddConfig 保持一致;
# 通过 ASCENDC_SOC_NAME 宏自动传递给 op_host/inplacersqrt.cpp)
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING
    "目标昇腾 AI 处理器系列, 如 ascend910b / ascend910_9391 / ascend310p1")

# CANN 工具包安装路径 (Ascend toolkit)
set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH
    "CANN 工具包安装路径 (Ascend toolkit)")
if (NOT ASCEND_HOME_PATH)
    message(FATAL_ERROR
        "ASCEND_HOME_PATH 为空。请先设置 ASCEND_HOME_PATH 环境变量 "
        "(例如 /usr/local/Ascend/ascend-toolkit/latest), 或以 "
        "-DASCEND_HOME_PATH=... 传入。")
endif()

# 加载 CANN CMake 构建模块 (AddOp: npu_op_code_gen / npu_op_library / npu_op_package_add)
list(APPEND CMAKE_MODULE_PATH ${ASCEND_HOME_PATH}/tools/cmake/cmake_modules)
include(AddOp)

set(vendor_name "inplacersqrt")
set(ops_srcs ${CMAKE_CURRENT_SOURCE_DIR}/op_host/inplacersqrt.cpp)

# ------------------- 1. 自动生成算子接口 (opapi/ACLNN 等) -------------------
npu_op_code_gen(
    ${ops_srcs}
    ${ASCEND_SOC_SERIES}
)

# ------------------- 2. ACLNN 库 (提供 aclnnInplaceRsqrt C 接口) -------------------
npu_op_library(cust_opapi ACLNN
    ${autogen_aclnn_src}
)

# ------------------- 3. Host Tiling 库 + Kernel 库 -------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# ------------------- 4. 打包自定义算子 (生成可安装的算子包) -------------------
npu_op_package_add(${vendor_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_kernel
)
