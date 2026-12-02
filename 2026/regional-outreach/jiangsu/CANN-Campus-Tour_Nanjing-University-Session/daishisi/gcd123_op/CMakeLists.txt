# CMakeLists.txt — gcd123 AscendC 算子工程构建配置
cmake_minimum_required(VERSION 3.16)
project(gcd123)

set(PROJECT_NAME gcd123)

# CANN Toolkit 路径（build.sh 会通过 -D 传入，也可手动指定）
if (NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

# 源码目录
set(OP_HOST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(OP_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

# Host 侧源文件
file(GLOB_RECURSE OP_HOST_SOURCES ${OP_HOST_DIR}/*.cpp)

# 公共 include 目录
set(COMMON_INCLUDE_DIRS
    ${OP_HOST_DIR}
    ${OP_KERNEL_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/tiling
)

# ---------------- Host 侧目标 ----------------
add_library(${PROJECT_NAME}_host SHARED ${OP_HOST_SOURCES})
target_include_directories(${PROJECT_NAME}_host PRIVATE
    ${COMMON_INCLUDE_DIRS}
    ${ASCEND_CANN_PACKAGE_PATH}/include/aicpu
)
target_link_libraries(${PROJECT_NAME}_host PRIVATE
    -L${ASCEND_CANN_PACKAGE_PATH}/lib64
    -lgraph
    -lge_compiler
    -ltiling
    -lascend_protobuf
    -Wl,-z,relro,-z,now,-Bsymbolic
)
target_compile_options(${PROJECT_NAME}_host PRIVATE
    -std=c++14 -O2 -fPIC -Wall
)

# ---------------- Kernel 侧目标（昇腾 AI Core）----------------
# 仅声明 kernel 源文件供上层构建流程（如 CANN 的 custom op 打包工具）使用；
# 实际 AI Core 编译由 CANN Toolkit 的编译后端完成。
file(GLOB_RECURSE OP_KERNEL_SOURCES ${OP_KERNEL_DIR}/*.cpp)

add_custom_target(${PROJECT_NAME}_kernel
    SOURCES ${OP_KERNEL_SOURCES}
)

# Kernel 头文件搜索路径，供打包/编译脚本读取
set(KERNEL_INCLUDE_DIRS
    ${OP_KERNEL_DIR}
    ${OP_HOST_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
    PARENT_SCOPE
)

message(STATUS "gcd123 project configured.")
message(STATUS "  ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "  Host sources: ${OP_HOST_SOURCES}")
message(STATUS "  Kernel sources: ${OP_KERNEL_SOURCES}")
