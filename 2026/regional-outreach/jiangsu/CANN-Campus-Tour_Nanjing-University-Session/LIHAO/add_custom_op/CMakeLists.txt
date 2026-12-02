# =============================================================================
# add_custom 算子 CMake 构建配置
#
# 本 CMakeLists 用于构建 Host 侧 Tiling 共享库（libadd_custom_tiling.so），
# 便于在无 NPU 硬件的 CPU 环境下验证/调试 Tiling 计算逻辑。
#
# 说明:
#   - Kernel 侧代码（op_kernel/add_custom.cpp）由 opc 内部调用 ccec 编译器
#     交叉编译（见 build.sh 第 3 步），不经过本 CMake 构建；
#   - 本 CMake 构建的 Tiling 库与 opc 生成的 Tiling 库功能等价，二者取其一即可。
#
# 前置条件:
#   - CANN 已安装，环境变量 ASCEND_HOME_PATH（或 ASCEND_HOME）已设置；
#   - cmake >= 3.13、g++（gcc >= 7）。
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# -----------------------------------------------------------------------------
# Ascend 环境路径：优先使用环境变量 ASCEND_HOME_PATH / ASCEND_HOME
# -----------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
elseif(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME})
else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend")
endif()

set(ASCEND_TOOLKIT_PATH "${ASCEND_HOME_PATH}/ascend-toolkit/latest")
message(STATUS "ASCEND_TOOLKIT_PATH: ${ASCEND_TOOLKIT_PATH}")

include_directories(
    "${ASCEND_TOOLKIT_PATH}/include"
    "${ASCEND_TOOLKIT_PATH}/include/kernel_operator"
    "${CMAKE_SOURCE_DIR}/op_host"
)

link_directories("${ASCEND_TOOLKIT_PATH}/lib64")

# -----------------------------------------------------------------------------
# Host 侧 Tiling 共享库
# -----------------------------------------------------------------------------
find_library(OP_DEF_REGISTRY_LIB
    NAMES op_def_registry
    HINTS "${ASCEND_TOOLKIT_PATH}/lib64"
)
if(NOT OP_DEF_REGISTRY_LIB)
    message(FATAL_ERROR
        "未找到 libop_def_registry.so（搜索路径: ${ASCEND_TOOLKIT_PATH}/lib64），"
        "请确认 CANN 已安装且 ASCEND_HOME_PATH 设置正确")
endif()

add_library(add_custom_tiling SHARED
    op_host/add_custom.cpp
)
target_link_libraries(add_custom_tiling PRIVATE "${OP_DEF_REGISTRY_LIB}")
set_target_properties(add_custom_tiling PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
