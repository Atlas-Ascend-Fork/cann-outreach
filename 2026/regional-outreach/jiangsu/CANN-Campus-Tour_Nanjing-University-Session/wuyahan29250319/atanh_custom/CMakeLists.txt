# =============================================================================
# AtanhCustom 算子工程构建配置
#
#   产物：
#     build/libatanh_custom_host.so           Host 侧算子原型与 Tiling
#     build/libatanh_custom_kernel_fp16.so    Kernel 侧核函数（float16 版本）
#
#   编译前请先 source ${install_path}/cann-*/set_env.sh 导出 ASCEND_HOME_PATH，
#   然后执行 ./build.sh。目标芯片型号可用 -DSOC_VERSION=Ascend310P3 覆盖。
# =============================================================================
cmake_minimum_required(VERSION 3.16)

project(atanh_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# -----------------------------------------------------------------------------
# 1. 定位 CANN Toolkit
# -----------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
else()
    message(FATAL_ERROR "未检测到环境变量 ASCEND_HOME_PATH，请先 source CANN 的 set_env.sh")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# 目标 AI 处理器型号，与 op_host 中 AddConfig 声明的型号对应
set(SOC_VERSION "Ascend910B1" CACHE STRING "目标 AI 处理器型号")

# -----------------------------------------------------------------------------
# 2. Host 侧：算子原型注册、Shape/DataType 推导、Tiling 实现
# -----------------------------------------------------------------------------
add_library(atanh_custom_host SHARED op_host/atanh.cpp)

target_include_directories(atanh_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/external
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

target_compile_options(atanh_custom_host PRIVATE -O2 -Wall)

# 注册、图、原型等依赖库在不同 CANN 版本中路径略有差异，存在才链接
foreach(LIB_NAME register graph_base ascend_prototype)
    find_library(${LIB_NAME}_LIBRARY
        NAMES ${LIB_NAME}
        PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64
              ${ASCEND_CANN_PACKAGE_PATH}/lib64/plugin
        NO_DEFAULT_PATH)
    if(${LIB_NAME}_LIBRARY)
        target_link_libraries(atanh_custom_host PRIVATE ${${LIB_NAME}_LIBRARY})
    endif()
endforeach()

# -----------------------------------------------------------------------------
# 3. Kernel 侧：Ascend C 核函数，编译规则由 CANN 自带的 ascendc.cmake 模块提供
# -----------------------------------------------------------------------------
if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
else()
    message(FATAL_ERROR "未找到 ascendc_kernel_cmake，请确认 CANN Toolkit 安装完整")
endif()
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

# float16 版本：核函数中 DTYPE_X/Y 由编译宏注入
ascendc_library(atanh_custom_kernel_fp16 SHARED op_kernel/atanh.cpp)
ascendc_compile_definitions(atanh_custom_kernel_fp16 PRIVATE
    DTYPE_X=half DTYPE_Y=half)

# -----------------------------------------------------------------------------
# 4. 说明
#    本工程只负责把算子源码编译为动态库。若要打包成可安装的算子包
#    （custom_opp_<os>_<arch>.run），请使用 msopgen 生成的完整算子工程，
#    把 op_host、op_kernel、scripts 三个目录覆盖进去后执行其 build.sh。
# -----------------------------------------------------------------------------
