# gcd123 自定义算子构建配置
cmake_minimum_required(VERSION 3.10.2)
project(gcd123 CXX)

# ---------------- CANN 路径配置 ----------------
# 优先使用 CMake 传入的 ASCEND_HOME_PATH, 其次环境变量, 最后默认安装路径
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Host 侧 CANN 头文件目录
include_directories(
    ${ASCEND_HOME_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# ---------------- Host 侧 Tiling 库 ----------------
add_library(gcd123_op_host SHARED
    op_host/gcd123.cpp
)
set_target_properties(gcd123_op_host PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 链接 CANN Host Tiling 基础库 (若存在)
find_library(CANN_TILING_BASE_LIB tiling_base PATHS ${ASCEND_HOME_PATH}/lib64)
if(CANN_TILING_BASE_LIB)
    target_link_libraries(gcd123_op_host PRIVATE ${CANN_TILING_BASE_LIB})
    message(STATUS "Linking CANN tiling base library: ${CANN_TILING_BASE_LIB}")
endif()

# ---------------- Kernel 侧编译 ----------------
# Kernel 使用 npucc (Ascend C 编译器) 编译为对象文件
set(GCD123_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/gcd123.cpp)
set(GCD123_KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/gcd123_kernel.o)

add_custom_command(
    OUTPUT ${GCD123_KERNEL_OBJ}
    COMMAND npucc -fPIC -shared
            ${GCD123_KERNEL_SRC}
            -o ${GCD123_KERNEL_OBJ}
            -I ${ASCEND_HOME_PATH}/include
    DEPENDS ${GCD123_KERNEL_SRC}
    COMMENT "Compiling gcd123 kernel with npucc"
)
add_custom_target(gcd123_kernel ALL DEPENDS ${GCD123_KERNEL_OBJ})
