# add_custom 算子构建配置（CMake）
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN Toolkit 路径（优先取环境变量，便于 build.sh 直接复用）
if(NOT CANN_TOOLKIT_ROOT)
    set(CANN_TOOLKIT_ROOT "$ENV{CANN_TOOLKIT_ROOT}")
endif()
if(NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

if(NOT CANN_TOOLKIT_ROOT AND ASCEND_HOME_PATH)
    set(CANN_TOOLKIT_ROOT "${ASCEND_HOME_PATH}")
endif()

message(STATUS "CANN_TOOLKIT_ROOT: ${CANN_TOOLKIT_ROOT}")
message(STATUS "ASCEND_HOME_PATH : ${ASCEND_HOME_PATH}")

set(PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(OP_HOST_DIR "${PROJECT_ROOT}/op_host")
set(OP_KERNEL_DIR "${PROJECT_ROOT}/op_kernel")
set(OUTPUT_DIR "${PROJECT_ROOT}/out")

file(MAKE_DIRECTORY "${OUTPUT_DIR}")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

# ---------------------------------------------------------------
# 1. Kernel 侧编译（Ascend C -> 算子二进制）
# ---------------------------------------------------------------
set(KERNEL_SRC "${OP_KERNEL_DIR}/add_custom_kernel.cpp")

# ---------------------------------------------------------------
# 2. Host 侧编译（op_host，链接框架库）
# ---------------------------------------------------------------
set(HOST_SRCS
    "${OP_HOST_DIR}/add_custom.cpp"
)

# ---------------------------------------------------------------
# 3. 使用 CANN 提供的 mindstudio/build 工具链打包算子
# ---------------------------------------------------------------
# 典型自定义算子工程使用 ai_compiler / opc 工具构建，
# 这里给出通用的 cmake 占位编译目标，实际交付时由
# build.sh 调用 CANN 的 opcompiler 工具完成产物生成。
add_custom_target(add_custom ALL
    COMMAND ${CMAKE_COMMAND} -E echo "add_custom build target: invoke CANN toolchain here"
    SOURCES ${HOST_SRCS} ${KERNEL_SRC}
)
