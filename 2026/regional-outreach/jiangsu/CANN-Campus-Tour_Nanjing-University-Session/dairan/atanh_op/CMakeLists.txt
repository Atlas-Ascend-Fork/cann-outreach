# =============================================================================
# atanh 算子工程顶层 CMake 配置
#
# 构建方式（详见 README.md 第 4 节）：
#   source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
#   ./build.sh
# 或手动执行：
#   cmake -B build -S . -DCANN_PATH=/usr/local/Ascend/ascend-toolkit/latest
#   cmake --build build -j
# =============================================================================
cmake_minimum_required(VERSION 3.10.2)
project(AtanhOp)

# ---------------------------------------------------------------------------
# CANN 路径
# ---------------------------------------------------------------------------
if (NOT DEFINED CANN_PATH)
  message(FATAL_ERROR "CANN_PATH 未定义，请通过 -DCANN_PATH=... 指定 ascend-toolkit 目录")
endif()
set(ASCEND_PATH ${CANN_PATH})

message(STATUS "CANN_PATH = ${ASCEND_PATH}")

# ---------------------------------------------------------------------------
# 编译选项
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -O2")

# 公共头文件路径
include_directories(
  ${ASCEND_PATH}/include
  ${ASCEND_PATH}/include/common
  ${ASCEND_PATH}/include/binary
  ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# 公共库路径
link_directories(${ASCEND_PATH}/lib64)

# 构建产物输出目录
set(OUTPUT_DIR ${CMAKE_BINARY_DIR}/output)
file(MAKE_DIRECTORY ${OUTPUT_DIR})

# ---------------------------------------------------------------------------
# 子目录：Host 侧 / Kernel 侧
# ---------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)
