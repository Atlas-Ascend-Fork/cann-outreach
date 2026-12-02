cmake_minimum_required(VERSION 3.16)
project(atanh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# 定位 CANN 工具包路径（可通过 -DASCEND_HOME_PATH=... 或环境变量覆盖）
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    elseif(EXISTS /usr/local/Ascend/ascend-toolkit/latest)
        set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
    elseif(EXISTS /home/HwHiAiUser/Ascend/ascend-toolkit/latest)
        set(ASCEND_HOME_PATH /home/HwHiAiUser/Ascend/ascend-toolkit/latest)
    else()
        message(FATAL_ERROR "未找到 CANN 工具包，请通过 -DASCEND_HOME_PATH=... 指定")
    endif()
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------------------------------------------------------------------------
# Host 侧：op_host/*.cpp 编译为动态库（算子实现 + tiling）
# ---------------------------------------------------------------------------
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(atanh_host SHARED ${HOST_SRC})

target_include_directories(atanh_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/tensorflow
    ${ASCEND_HOME_PATH}/include/graph
    ${ASCEND_HOME_PATH}/include/tiling
    ${ASCEND_HOME_PATH}/include/exe_graph
    ${ASCEND_HOME_PATH}/lib64
)

target_link_directories(atanh_host PRIVATE ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(atanh_host PRIVATE pthread)

# ---------------------------------------------------------------------------
# Kernel 侧：op_kernel/*.cpp 使用 ccec 交叉编译为 AI Core 目标文件
# SOC 版本通过变量 SOC_VERSION 传入（如 Ascend910B1 / Ascend310B1）
# ---------------------------------------------------------------------------
find_program(CCEC_EXEC
    ccec
    HINTS ${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin
          ${ASCEND_HOME_PATH}/ccec_compiler/bin
)

if(NOT SOC_VERSION)
    set(SOC_VERSION Ascend910B1)
endif()

set(KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/atanh_kernel.o)

add_custom_command(OUTPUT ${KERNEL_OBJ}
    COMMAND ${CCEC_EXEC}
            -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
            -I${ASCEND_HOME_PATH}/include
            -O2
            --target=ascendc
            --soc_version=${SOC_VERSION}
            -c ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/atanh.cpp
            -o ${KERNEL_OBJ}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/atanh.cpp
    COMMENT "ccec 编译 atanh kernel (soc=${SOC_VERSION})"
)

add_custom_target(atanh_kernel ALL DEPENDS ${KERNEL_OBJ})
add_dependencies(atanh_host atanh_kernel)
