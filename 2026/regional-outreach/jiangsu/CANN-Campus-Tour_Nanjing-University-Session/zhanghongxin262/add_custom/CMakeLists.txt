# =============================================================================
# add_custom 算子 —— 根构建配置
#
# 该文件负责解析 CANN 工具包路径并挂载各子模块的构建。
# 实际编译由 build.sh 驱动 (build.sh 内部调用本 CMake)。
# =============================================================================
cmake_minimum_required(VERSION 3.13)

project(add_custom LANGUAGES CXX)

# ---------- 解析 CANN 工具包路径 ----------
# 优先使用环境变量 ASCEND_HOME_PATH；否则回退到常见安装路径。
if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN 工具包根目录")
elseif (EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN 工具包根目录")
endif()

if (NOT DEFINED ASCEND_HOME_PATH OR NOT EXISTS "${ASCEND_HOME_PATH}")
    message(FATAL_ERROR
        "未找到 ASCEND_HOME_PATH。请先加载 CANN 环境 (source set_env.sh) 后再构建。")
endif()

message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------- 全局 C++ 标准 ----------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------- 常用 CANN 头文件 / 库路径 ----------
# ascendc 目录: Ascend C 内核头 (kernel_operator.h 等)
# include 目录: host 侧头 (register/, tiling/, utils/ 等)
set(CANN_ASCENDC_INC "${ASCEND_HOME_PATH}/ascendc/eta/standard/include")
set(CANN_HOST_INC    "${ASCEND_HOME_PATH}/include")

# ---------- 子模块 ----------
# op_host  先于 op_kernel: op_kernel 需要 op_host 生成的 tiling 头文件
add_subdirectory(op_host)
add_subdirectory(op_kernel)
