# add_custom 算子构建配置 (CANN 自定义算子标准模板)
cmake_minimum_required(VERSION 3.12.0)
project(AscendCAddCustom)

file(TO_CMAKE_PATH ${CMAKE_CURRENT_SOURCE_DIR} CANN_PRJ)
if(CMAKE_INSTALL_PREFIX)
    file(TO_CMAKE_PATH ${CMAKE_INSTALL_PREFIX} CANN_INSTALL_PREFIX)
endif()

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    message(STATUS "default path: ${ASCEND_CANN_PACKAGE_PATH}")
endif()
if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_stdl)
    set(ASCEND_KERNEL_STDL_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_stdl)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/ascendc/stdlib)
    set(ASCEND_KERNEL_STDL_PATH ${ASCEND_CANN_PACKAGE_PATH}/ascendc/stdlib)
else()
    message(FATAL_ERROR "not found ascendc stdlib in CANN package")
endif()

# 编译选项与自定义算子编译器
set(CMAKE_CXX_STANDARD 14)
if (CMAKE_INSTALL_PREFIX STREQUAL "")
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/out")
endif()

set(CMAKE_BUILD_TYPE "Release")

add_definitions(-DAscend910B1)

# 使用 CANN 提供的 builtin 编译目标
execute_process(COMMAND bash -c "find ${ASCEND_CANN_PACKAGE_PATH}/ -name 'ascendc*' -type d | head -1"
    OUTPUT_VARIABLE ASCENDC_TOOL_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)

# op_host 与 op_kernel 源码
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# 引入 CANN 提供的 cmake 脚本
if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/util)
    set(CANN_UTIL_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/util)
endif()

# 生成算子二进制与算子包 (使用 CANN 标准 cmake 模块)
include(${CANN_UTIL_CMAKE_DIR}/cpu_types_impl.cmake OPTIONAL)
include(${CANN_UTIL_CMAKE_DIR}/gen_kernel_build_target.cmake OPTIONAL)

if(EXISTS ${CANN_UTIL_CMAKE_DIR}/gen_kernel_build_target.cmake)
    add_kernel_build_target(add_custom
        SOURCES ${OP_KERNEL_SRC}
        HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        SOC_VERSION ascend910b1
        ARCHIVE_NAME add_custom
    )
    add_custom_target(custom_op ALL DEPENDS add_custom)
else()
    message(WARNING "未在 CANN 包中找到 util cmake 模块, 请使用 build.sh 以 CANN 标准方式构建")
endif()
