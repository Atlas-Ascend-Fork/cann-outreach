# ============================================================================
# add_custom 自定义算子工程 CMake 根配置
#
# 构建产物（输出至 ${CMAKE_BINARY_DIR}/output/）：
#   - libadd_custom_host.so    Host 侧算子库（算子原型注册 + Tiling）
#   - libadd_custom_kernel.so  Kernel 侧算子库（Ascend C 编译）
#
# 用法：
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH=<CANN路径>
#   cmake --build build -j
# ============================================================================
cmake_minimum_required(VERSION 3.13.4)

project(add_custom_op)

# ---------------- CANN 安装路径 ----------------
# 优先级：-DASCEND_HOME_PATH > 环境变量 ASCEND_HOME_PATH > ASCEND_AISTUDIO_HOME_PATH > 默认路径
if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_AISTUDIO_HOME_PATH} AND NOT "$ENV{ASCEND_AISTUDIO_HOME_PATH}" STREQUAL "")
        set(ASCEND_HOME_PATH "$ENV{ASCEND_AISTUDIO_HOME_PATH}")
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

# 目标 AI 处理器系列（与 op_host/src/add_custom.cpp 中 AddConfig 保持一致）
set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "Target Ascend SoC series")
message(STATUS "ASCEND_SOC_SERIES: ${ASCEND_SOC_SERIES}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------- Host 侧（op_host） ----------------
file(GLOB_RECURSE OP_HOST_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/src/*.cpp)

add_library(add_custom_host SHARED ${OP_HOST_SRC})

target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/inc
    ${ASCEND_HOME_PATH}/include
)

target_link_directories(add_custom_host PRIVATE
    ${ASCEND_HOME_PATH}/lib64
)

# 算子注册、算子原型与图引擎相关依赖库（不同 CANN 版本库名可能略有差异，可按需调整）
target_link_libraries(add_custom_host PRIVATE
    ${ASCEND_HOME_PATH}/lib64/libregister.so
    ${ASCEND_HOME_PATH}/lib64/libopdef.so
    ${ASCEND_HOME_PATH}/lib64/libgraph.so
    ${ASCEND_HOME_PATH}/lib64/libge.so
)

set_target_properties(add_custom_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/output
)

# ---------------- Kernel 侧（op_kernel） ----------------
set(OP_KERNEL_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
)

add_library(add_custom_kernel SHARED ${OP_KERNEL_SRC})

# Ascend C 源文件需通过 -x Ascend 指定编译语言
target_compile_options(add_custom_kernel PRIVATE
    -x Ascend
    -O2
)

target_include_directories(add_custom_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/inc
    ${ASCEND_HOME_PATH}/ascendc/include
    ${ASCEND_HOME_PATH}/tools/ascendc/kernels
)

target_link_options(add_custom_kernel PRIVATE
    -L${ASCEND_HOME_PATH}/ascendc/lib64
    -lavscert
    -L${ASCEND_HOME_PATH}/lib64
    -lasert
)

set_target_properties(add_custom_kernel PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/output
)
