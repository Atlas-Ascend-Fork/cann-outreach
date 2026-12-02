cmake_minimum_required(VERSION 3.13)
project(add_custom)

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 提供的 Ascend C 编译配置（包含 -x cce 等编译选项与头文件路径）
execute_process(COMMAND bash -c "source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash && env | grep -i ascend"
                OUTPUT_VARIABLE ASCEND_ENV RESULT_VARIABLE ASCEND_ENV_RET)
if (NOT ASCEND_ENV_RET EQUAL 0)
    message(WARNING "setenv.bash source failed, using default environment")
endif()

include_directories(${ASCEND_CANN_PACKAGE_PATH}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

file(GLOB KERNEL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# Kernel 侧编译为算子二进制（NPU 模式）
add_executable(add_custom ${KERNEL_SOURCES})
target_include_directories(add_custom PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

# Host 侧（算子注册与 tiling）作为静态库一并交付
add_library(op_host_lib STATIC ${HOST_SOURCES})
target_include_directories(op_host_lib PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
