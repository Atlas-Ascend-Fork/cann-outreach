# =============================================================================
# add_custom 算子工程构建配置
#
#   目标 1  add_custom        : Host 侧动态库（算子原型 + Shape/Dtype 推导 + Tiling）
#   目标 2  add_custom_kernel : Kernel 侧 AI Core 目标文件（需要 CANN 内核编译器）
#
# 常用配置项：
#   -DASCEND_HOME_PATH=/path/to/ascend-toolkit/latest    CANN 开发包根目录
#   -DASCEND_SOC_VERSION=Ascend910B1                     目标芯片型号
#   -DADD_CUSTOM_BUILD_KERNEL=OFF                        只构建 Host 侧动态库
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "构建类型" FORCE)
endif()

option(ADD_CUSTOM_BUILD_KERNEL "是否编译 Kernel 侧 AI Core 目标文件" ON)

# ------------------------------------------------------------------ CANN 环境 --
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest/include")
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH}" CACHE PATH "CANN 开发包根目录")

if(NOT EXISTS "${ASCEND_HOME_PATH}/include")
    message(FATAL_ERROR
        "未找到 CANN 开发包（${ASCEND_HOME_PATH}/include 不存在）。\n"
        "请先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh\n"
        "或显式指定: -DASCEND_HOME_PATH=/path/to/ascend-toolkit/latest")
endif()
message(STATUS "CANN 开发包路径: ${ASCEND_HOME_PATH}")

# 目标芯片型号 -> AI Core 架构
set(ASCEND_SOC_VERSION "Ascend910B1" CACHE STRING "目标昇腾芯片型号")
if(ASCEND_SOC_VERSION MATCHES "^Ascend910B" OR ASCEND_SOC_VERSION MATCHES "^Ascend910_93")
    set(ASCEND_AICORE_ARCH "dav-c220")
elseif(ASCEND_SOC_VERSION MATCHES "^Ascend310P")
    set(ASCEND_AICORE_ARCH "dav-m300")
else()
    message(FATAL_ERROR "暂不支持的 ASCEND_SOC_VERSION：${ASCEND_SOC_VERSION}")
endif()
message(STATUS "目标芯片: ${ASCEND_SOC_VERSION}（AI Core 架构 ${ASCEND_AICORE_ARCH}）")

# ------------------------------------------------------------------- 目录定义 --
set(OP_HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set(OP_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
set(ASCEND_INCLUDE_DIR "${ASCEND_HOME_PATH}/include")
set(ASCEND_LIB_DIR "${ASCEND_HOME_PATH}/lib64")

# --------------------------------------------------------------- Host 侧动态库 --
set(ADD_CUSTOM_HOST_SRC "${OP_HOST_DIR}/add_custom.cpp")

add_library(add_custom SHARED ${ADD_CUSTOM_HOST_SRC})
add_library(add_custom::add_custom ALIAS add_custom)

target_include_directories(add_custom PRIVATE
    "${OP_HOST_DIR}"
    "${ASCEND_INCLUDE_DIR}"
    "${ASCEND_INCLUDE_DIR}/external"
)

target_compile_options(add_custom PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)

# CANN 运行库（不同版本库名略有差异，缺失时仅告警并提示手工调整）
set(ASCEND_LINK_LIBS "")
foreach(lib_name register tiling_api platform c_sec graph ge_common)
    find_library(ASCEND_LIB_${lib_name}
        NAMES ${lib_name}
        PATHS "${ASCEND_LIB_DIR}"
        NO_DEFAULT_PATH)
    if(ASCEND_LIB_${lib_name})
        list(APPEND ASCEND_LINK_LIBS "${ASCEND_LIB_${lib_name}}")
    else()
        message(WARNING "未在 ${ASCEND_LIB_DIR} 找到 lib${lib_name}.so，请按实际 CANN 版本调整链接库")
    endif()
endforeach()

target_link_directories(add_custom PRIVATE "${ASCEND_LIB_DIR}")
target_link_libraries(add_custom PRIVATE ${ASCEND_LINK_LIBS} dl pthread)

# ------------------------------------------------------------- Kernel 侧目标文件 --
set(ADD_CUSTOM_KERNEL_SRC "${OP_KERNEL_DIR}/add_custom.cpp")
set(ADD_CUSTOM_KERNEL_OUT "${CMAKE_CURRENT_BINARY_DIR}/op_kernel")
set(ADD_CUSTOM_KERNEL_OBJ "${ADD_CUSTOM_KERNEL_OUT}/add_custom.o")

find_program(ASCENDC_KERNEL_COMPILER
    NAMES bisheng ccec
    PATHS
        "${ASCEND_HOME_PATH}/compiler/bisheng_compiler/bin"
        "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin"
    NO_DEFAULT_PATH)

if(ADD_CUSTOM_BUILD_KERNEL AND ASCENDC_KERNEL_COMPILER)
    add_custom_target(add_custom_kernel ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ADD_CUSTOM_KERNEL_OUT}"
        COMMAND "${ASCENDC_KERNEL_COMPILER}"
                -xcce -O2 -std=c++17
                --cce-aicore-arch=${ASCEND_AICORE_ARCH}
                -I"${ASCEND_INCLUDE_DIR}"
                -I"${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
                -I"${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
                -I"${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
                -I"${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib"
                -c "${ADD_CUSTOM_KERNEL_SRC}"
                -o "${ADD_CUSTOM_KERNEL_OBJ}"
        COMMAND ${CMAKE_COMMAND} -E echo
                "Kernel 目标文件已生成: ${ADD_CUSTOM_KERNEL_OBJ}"
        COMMENT "编译 add_custom Kernel（${ASCEND_AICORE_ARCH}）"
        VERBATIM)
elseif(ADD_CUSTOM_BUILD_KERNEL)
    message(WARNING
        "未找到 CANN 内核编译器（bisheng/ccec），本次仅构建 Host 侧 libadd_custom.so。\n"
        "如需编译 Kernel，请确认已 source set_env.sh，或使用 -DADD_CUSTOM_BUILD_KERNEL=OFF 关闭该提示。")
endif()

# --------------------------------------------------------------------- 安装规则 --
install(TARGETS add_custom
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib)
if(TARGET add_custom_kernel)
    install(FILES "${ADD_CUSTOM_KERNEL_OBJ}" DESTINATION op_kernel)
endif()

message(STATUS "构建类型: ${CMAKE_BUILD_TYPE}")
message(STATUS "Host 动态库输出: ${CMAKE_CURRENT_BINARY_DIR}/libadd_custom.so")
