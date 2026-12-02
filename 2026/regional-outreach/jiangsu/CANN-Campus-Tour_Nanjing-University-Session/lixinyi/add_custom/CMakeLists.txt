cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations -fvisibility=hidden")

# ============================================================
# CANN 包路径：可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖
# ============================================================
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(OP_HOST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(OP_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

include_directories(${OP_HOST_DIR})
include_directories(${OP_KERNEL_DIR})
include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ============================================================
# Host 侧算子库（libadd_custom.so，含算子注册与 Tiling 实现）
# ============================================================
add_library(add_custom SHARED
    ${OP_HOST_DIR}/add_custom.cpp
)

target_link_libraries(add_custom PRIVATE
    ascendcl
    register
    ccec
)

# ============================================================
# Kernel 侧：使用 CANN 提供的 ascendc_library 交叉编译 AI Core 二进制
# ============================================================
# 需要设置工具链相关变量后由 build.sh 调用；此处仅展示标准做法：
# find_package(ascendc) 之后添加
#   ascendc_library(add_custom_kernel SHARED op_kernel/add_custom.cpp)
# 若 CANN 版本提供该组件，启用以下两行即可生成算子核函数二进制。
