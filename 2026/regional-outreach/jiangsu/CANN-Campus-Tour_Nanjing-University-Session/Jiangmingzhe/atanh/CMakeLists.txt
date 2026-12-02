# ==========================================================================================
# Atanh 算子工程编译配置
# 由 build.sh 驱动，SOC_VERSION 与 ASCEND_CANN_PACKAGE_PATH 由命令行传入
# ==========================================================================================
cmake_minimum_required(VERSION 3.16.0)
project(atanh)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------- 参数校验 ----------------------------
if(NOT DEFINED SOC_VERSION)
  message(FATAL_ERROR "请指定芯片型号: -DSOC_VERSION=<SoC版本>（build.sh 会自动传入）")
endif()

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
  set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  message(WARNING "未显式指定 ASCEND_CANN_PACKAGE_PATH，使用默认: ${ASCEND_CANN_PACKAGE_PATH}")
endif()

# ---------------------------- CANN 环境 ----------------------------
# 引入 CANN toolkit 提供的头文件与库
include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

# CANN 提供的 ascendc CMake 包，负责将 op_kernel 下的核函数编译为对应芯片的 kernel 二进制
list(APPEND CMAKE_PREFIX_PATH
     ${ASCEND_CANN_PACKAGE_PATH}/tools/cmake
     ${ASCEND_CANN_PACKAGE_PATH}/cmake)
find_package(ascendc REQUIRED)

# ---------------------------- Kernel 侧编译 ----------------------------
# 将 op_kernel 下的核函数源文件编译为算子 kernel 库（由 ascendc 包驱动 ccec 编译）
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
ascendc_library(atanh_kernels SHARED ${KERNEL_SRC})

# ---------------------------- Host 侧编译 ----------------------------
# 算子原型注册、shape/类型推导、Tiling 实现，编译为 host 侧算子库
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(atanh_host SHARED ${HOST_SRC})
target_include_directories(atanh_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
target_link_libraries(atanh_host PRIVATE
    ascendc
    ascendcl
    register
    c_sec)
