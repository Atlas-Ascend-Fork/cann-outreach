# =============================================================================
# atanh 自定义算子工程构建入口
#   - Kernel 侧：ascendc_library() 编出 AscendC kernel 静态库
#   - Host  侧：add_library(cust_atanh SHARED) 编出算子 Host 动态库
# CANN 根目录：-DASCEND_HOME=<路径> 优先，其次环境变量 ASCEND_HOME_PATH
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(atanh CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------- 1. 解析 CANN 根目录 ----------
if(DEFINED ASCEND_HOME AND NOT "${ASCEND_HOME}" STREQUAL "")
    set(ASCEND_ROOT "${ASCEND_HOME}")
elseif(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_ROOT "$ENV{ASCEND_HOME_PATH}")
else()
    set(ASCEND_ROOT "/usr/local/Ascend/ascend-toolkit/latest")
endif()

if(NOT EXISTS "${ASCEND_ROOT}")
    message(FATAL_ERROR
        "未找到 CANN 安装目录：${ASCEND_ROOT}\n"
        "请用 -DASCEND_HOME=<CANN根目录> 或环境变量 ASCEND_HOME_PATH 指定。")
endif()
message(STATUS "CANN 根目录 : ${ASCEND_ROOT}")

# ---------- 2. SoC 版本（由 build.sh 的 ASCEND_SOC_VERSION 透传） ----------
set(SOC_VERSION "ascend910b" CACHE STRING "Ascend SoC 版本，如 ascend910b")
message(STATUS "SoC 版本    : ${SOC_VERSION}")

# ---------- 3. 引入 CANN 官方 AscendC kernel 编译框架 ----------
set(ASCENDC_CMAKE_CANDIDATES
    "${ASCEND_ROOT}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    "${ASCEND_ROOT}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
set(ASCENDC_CMAKE_FILE "")
foreach(candidate IN LISTS ASCENDC_CMAKE_CANDIDATES)
    if(EXISTS "${candidate}")
        set(ASCENDC_CMAKE_FILE "${candidate}")
        break()
    endif()
endforeach()
if(ASCENDC_CMAKE_FILE STREQUAL "")
    string(REPLACE ";" "\n  " ASCENDC_CMAKE_TRIED "${ASCENDC_CMAKE_CANDIDATES}")
    message(FATAL_ERROR
        "未找到 ascendc.cmake，无法编译 AscendC kernel。已尝试以下路径：\n  ${ASCENDC_CMAKE_TRIED}\n"
        "请确认 CANN 安装完整（需包含 ascendc_kernel_cmake 组件），或用 -DASCEND_HOME=<CANN根目录> 指定正确路径。")
endif()
message(STATUS "ascendc.cmake: ${ASCENDC_CMAKE_FILE}")
include("${ASCENDC_CMAKE_FILE}")

# ---------- 4. Kernel 侧静态库 ----------
set(ATANH_KERNEL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/atanh.cpp")
ascendc_library(ascendc_atanh_kernels STATIC ${ATANH_KERNEL_SRC})

# op_kernel/atanh.cpp 通过 #include "atanh_tiling.h" 引用 op_host 下的 tiling 头
target_include_directories(ascendc_atanh_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

# ---------- 5. Host 侧动态库 ----------
add_library(cust_atanh SHARED ${CMAKE_CURRENT_SOURCE_DIR}/op_host/atanh.cpp)
target_include_directories(cust_atanh PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_ROOT}/include)
add_dependencies(cust_atanh ascendc_atanh_kernels)

# ---------- 6. 产物安装到 CMAKE_INSTALL_PREFIX（build.sh 传 output/） ----------
install(TARGETS cust_atanh
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION lib)

# ascendc_library() 在不同 CANN 版本下可能产出非 library 目标，安装前先判存在
if(TARGET ascendc_atanh_kernels)
    install(TARGETS ascendc_atanh_kernels
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION lib)
endif()
