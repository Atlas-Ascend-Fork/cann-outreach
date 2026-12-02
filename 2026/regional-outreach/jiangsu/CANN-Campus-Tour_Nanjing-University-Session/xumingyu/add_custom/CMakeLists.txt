# =============================================================================
# add_custom 算子构建配置
#   依赖 CANN Toolkit 提供的 ASC CMake 包（source set_env.sh 后可用）
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------- 环境检查 ----------
if(NOT DEFINED ENV{ASCEND_HOME_PATH} AND NOT DEFINED ENV{ASCEND_HOME})
    message(FATAL_ERROR "未找到 ASCEND_HOME_PATH / ASCEND_HOME，请先 source <CANN安装目录>/set_env.sh")
endif()

# ---------- 查找 Ascend C 构建包 ----------
find_package(ASC REQUIRED)

# ---------- 声明算子库：Host 侧 + Kernel 侧 ----------
# op_host/add_custom.cpp    : 算子原型注册、Shape/DataType 推导、Tiling
# op_kernel/add_custom.cpp  : AI Core 上的实际计算逻辑
ascendc_library(add_custom SHARED
    op_host/add_custom.cpp
    op_kernel/add_custom.cpp
)

# ---------- 头文件搜索路径 ----------
target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)
