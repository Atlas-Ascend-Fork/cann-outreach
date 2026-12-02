# ***************************************************************************
# CMakeLists.txt — add_custom 算子工程构建配置
#
# 目标：
#   - host 侧：将 op_host/add_custom.cpp 编译为算子 tiling 动态库 libadd_custom.so
#   - kernel 侧：使用 CANN 自带的 ccec 编译器将 op_kernel/add_custom.cpp
#     编译为面向指定 SoC 的核函数目标文件 add_custom.o
#
# 依赖环境变量：
#   ASCEND_HOME_PATH  CANN 工具包安装路径（默认 /usr/local/Ascend/ascend-toolkit/latest）
#   SOC_VERSION       SoC 型号（默认 Ascend910B1）
# ***************************************************************************
cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# CANN 工具包路径
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN package path")
endif()

if(NOT EXISTS ${ASCEND_HOME_PATH})
    message(FATAL_ERROR "CANN package not found at ${ASCEND_HOME_PATH}, please set ASCEND_HOME_PATH")
endif()

# SoC 型号
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1" CACHE STRING "SoC version, e.g. Ascend910B1")
endif()
message(STATUS "SOC_VERSION: ${SOC_VERSION}")

set(CANN_INC_DIR ${ASCEND_HOME_PATH}/include)
set(CANN_LIB_DIR ${ASCEND_HOME_PATH}/lib64)
set(CCEC_BIN ${ASCEND_HOME_PATH}/compiler/ccec/bin/ccec)

# ---------------------------------------------------------------------------
# Host 侧：tiling 实现编译为动态库 libadd_custom.so
# ---------------------------------------------------------------------------
add_library(add_custom SHARED
    op_host/add_custom.cpp
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_INC_DIR}
)

target_link_directories(add_custom PRIVATE ${CANN_LIB_DIR})
target_link_libraries(add_custom PRIVATE
    tiling_api
    register
    graph
    c_sec
)

# ---------------------------------------------------------------------------
# Kernel 侧：使用 ccec 编译核函数为目标 SoC 代码
# ---------------------------------------------------------------------------
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(KERNEL_OUT ${CMAKE_CURRENT_BINARY_DIR}/add_custom.o)

add_custom_command(OUTPUT ${KERNEL_OUT}
    COMMAND ${CCEC_BIN}
            -O2
            --save-temp
            -mllvm -cce-aicore-function-align=512
            -mllvm -cce-aicore-data-copy=false
            --cce-aicore-arch=${SOC_VERSION}
            -I${CANN_INC_DIR}
            -c ${KERNEL_SRC}
            -o ${KERNEL_OUT}
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling kernel add_custom for ${SOC_VERSION}"
    VERBATIM
)

add_custom_target(kernel ALL DEPENDS ${KERNEL_OUT})

# ---------------------------------------------------------------------------
# 产物统一输出到 build/output
# ---------------------------------------------------------------------------
set(OUTPUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build/output)
add_custom_command(TARGET add_custom POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${OUTPUT_DIR}
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:add_custom> ${OUTPUT_DIR}/
    COMMAND ${CMAKE_COMMAND} -E copy ${KERNEL_OUT} ${OUTPUT_DIR}/
)

message(STATUS "add_custom project configured. Output -> ${OUTPUT_DIR}")
