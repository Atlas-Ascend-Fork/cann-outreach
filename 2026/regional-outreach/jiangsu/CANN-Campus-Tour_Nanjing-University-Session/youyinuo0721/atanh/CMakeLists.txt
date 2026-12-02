# ============================================================================
# atanh 算子构建配置
# Host 侧（op_host）使用 g++ 编译为动态库；Kernel 侧（op_kernel）使用
# CANN 自带的 ccec 编译器面向 AI Core 编译。
# 可通过 -DASCEND_HOME_PATH=... 与 -DSOC_VERSION=... 覆盖默认值。
# ============================================================================
cmake_minimum_required(VERSION 3.13)
project(atanh CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
if (NOT SOC_VERSION)
    set(SOC_VERSION "ascend910b1")
endif()

set(CANN_INC ${ASCEND_HOME_PATH}/include)
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")
message(STATUS "SOC_VERSION     : ${SOC_VERSION}")

# ---------------- Host 侧 ----------------
file(GLOB_RECURSE HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(ophost SHARED ${HOST_SRC})
target_include_directories(ophost PRIVATE
    ${CANN_INC}
    ${CANN_INC}/graph
    ${CANN_INC}/runtime
    ${CANN_INC}/exe_graph
    ${CANN_INC}/register
    ${CANN_INC}/tiling
)

# ---------------- Kernel 侧 ----------------
# 使用 ccec 编译器交叉编译到 AI Core；找不到 ccec 时跳过并给出提示
find_program(CCEC_COMPILER ccec
    HINTS ${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin)

file(GLOB_RECURSE KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

if (CCEC_COMPILER)
    foreach(KERNEL_FILE ${KERNEL_SRC})
        get_filename_component(KERNEL_NAME ${KERNEL_FILE} NAME_WE)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}.o
            COMMAND ${CCEC_COMPILER}
                --cce-aicore-arch ${SOC_VERSION}
                -O2 -c ${KERNEL_FILE}
                -I${CANN_INC}
                -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
                -o ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}.o
            DEPENDS ${KERNEL_FILE}
            COMMENT "ccec compiling ${KERNEL_FILE}")
        add_custom_target(kernel_${KERNEL_NAME} ALL
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_NAME}.o)
    endforeach()
else()
    message(WARNING "未找到 ccec 编译器，跳过 Kernel 侧编译。"
                    "请确认已安装 CANN toolkit 并 source set_env.sh。")
endif()
