# gcd123 自定义算子工程构建配置
# 依赖已安装的 CANN Toolkit（默认路径 /usr/local/Ascend/ascend-toolkit/latest）
cmake_minimum_required(VERSION 3.16)
project(gcd123)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN package path")
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

file(GLOB HOST_SRCS   ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# ---------------- Host 侧：生成算子接入宿主运行时的 so ----------------
add_library(gcd123_host SHARED ${HOST_SRCS})
target_include_directories(gcd123_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/runtime
    ${ASCEND_CANN_PACKAGE_PATH}/include/tensorflow
    ${ASCEND_CANN_PACKAGE_PATH}/include/errors
)

find_library(LIB_REGISTER   register   PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64  NO_DEFAULT_PATH)
find_library(LIB_PLATFORM   platform   PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64  NO_DEFAULT_PATH)
find_library(LIB_GRAPH      graph      PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64  NO_DEFAULT_PATH)
find_library(LIB_META.graph meta_graph PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64  NO_DEFAULT_PATH)
find_library(LIB_ERROR      error      PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64  NO_DEFAULT_PATH)

target_link_libraries(gcd123_host PRIVATE
    ${LIB_REGISTER}
    ${LIB_PLATFORM}
    ${LIB_GRAPH}
    ${LIB_META.graph}
    ${LIB_ERROR}
    pthread
)

# ---------------- Kernel 侧：使用 CANN 提供的 ascendc_library 编译 ----------------
set(CANN_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/cmake)
if (EXISTS ${CANN_CMAKE_DIR})
    list(APPEND CMAKE_MODULE_PATH ${CANN_CMAKE_DIR})
    include(cmake/ascendc)
    # 生成可在 NPU 上加载执行的 Kernel so
    ascendc_library(gcd123_kernel SHARED ${KERNEL_SRCS})
else()
    message(FATAL_ERROR
        "未找到 CANN 的 CMake 工具目录: ${CANN_CMAKE_DIR}\n"
        "请确认已完整安装 CANN Toolkit（含 tools/cmake）。")
endif()

install(TARGETS gcd123_host gcd123_kernel
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
