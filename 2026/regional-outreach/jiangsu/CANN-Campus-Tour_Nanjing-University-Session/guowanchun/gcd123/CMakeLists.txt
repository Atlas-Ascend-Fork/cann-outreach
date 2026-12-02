# CMakeLists.txt —— Gcd123 算子构建配置
# 遵循 CANN 自定义算子工程的标准构建方式：
#   - op_host 使用 g++ 编译为动态库（算子 Host 侧实现）
#   - op_kernel 通过 CANN 提供的 ascendc_library 编译为 AI Core 可执行代码

cmake_minimum_required(VERSION 3.16.0)
project(gcd123 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ----------------- CANN Toolkit 路径 -----------------
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN Toolkit 安装路径")
endif ()

if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1" CACHE STRING "芯片版本，如 Ascend910B1 / Ascend310P3")
endif ()

if (NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}")
    message(FATAL_ERROR "未找到 CANN Toolkit: ${ASCEND_CANN_PACKAGE_PATH}，请通过 -DASCEND_CANN_PACKAGE_PATH=xxx 指定")
endif ()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "SOC_VERSION              = ${SOC_VERSION}")

# ----------------- 编译选项 -----------------
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/tensorflow
)

add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ----------------- Host 侧算子库 -----------------
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(gcd123_host SHARED ${OP_HOST_SRC})
target_link_libraries(gcd123_host PRIVATE
    graph
    register
    tiling_api
    c_sec
    error_manager
)

# ----------------- Kernel 侧算子 -----------------
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
# ascendc_library 为 CANN Toolkit 自带的 CMake 扩展，按指定 SoC 版本编译 AI Core 代码
ascendc_library(gcd123_kernel SHARED
    ${OP_KERNEL_SRC}
)
# 如需通用处理器核（CPU 调试）版本，可基于 ascendc_compile_gp_kernel 进一步扩展

# Host 侧库与 Kernel 关联，形成完整算子包
target_link_libraries(gcd123_host PRIVATE gcd123_kernel)

# ----------------- 安装 -----------------
install(TARGETS gcd123_host gcd123_kernel
    LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
)
