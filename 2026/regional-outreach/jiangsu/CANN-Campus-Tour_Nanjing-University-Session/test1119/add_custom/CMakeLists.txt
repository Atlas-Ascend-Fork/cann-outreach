# add_custom 算子构建脚本（昇腾 CANN 环境）
# 用法：
#   bash build.sh
# 生成两个可执行文件：
#   add_custom_cpu  —— CPU 调试版（验证逻辑）
#   add_custom_npu  —— NPU 运行版（Atlas A2 / 昇腾 AI 处理器）

cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

set(ASCEND_RUNTIME_DIR ${ASCEND_HOME_PATH}/runtime)
set(ASCEND_COMPILER_DIR ${ASCEND_HOME_PATH}/compiler)

# 源码与共享 Tiling 头文件位置
set(ADD_CUSTOM_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(ADD_CUSTOM_MAIN ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)
set(ADD_CUSTOM_TILING_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

# NPU 版：使用 bisheng 编译器
add_executable(add_custom_npu ${ADD_CUSTOM_SRC} ${ADD_CUSTOM_MAIN})
target_include_directories(add_custom_npu PRIVATE
    ${ADD_CUSTOM_TILING_DIR}
    ${ASCEND_RUNTIME_DIR}/include
    ${ASCEND_COMPILER_DIR}/ccec/include)
target_compile_options(add_custom_npu PRIVATE -O2)

# CPU 调试版：开启 ASCENDC_CPU_DEBUG 宏，在 x86 上验证算子逻辑
add_executable(add_custom_cpu ${ADD_CUSTOM_SRC} ${ADD_CUSTOM_MAIN})
target_compile_definitions(add_custom_cpu PRIVATE ASCENDC_CPU_DEBUG)
target_include_directories(add_custom_cpu PRIVATE
    ${ADD_CUSTOM_TILING_DIR}
    ${ASCEND_RUNTIME_DIR}/include
    ${ASCEND_COMPILER_DIR}/ccec/include)
target_compile_options(add_custom_cpu PRIVATE -O2 -g)

message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")
