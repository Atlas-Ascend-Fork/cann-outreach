cmake_minimum_required(VERSION 3.16)
project(atanh)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 依赖昇腾 CANN 软件包
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

file(GLOB_RECURSE OP_HOST_SRC   ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# 引入 CANN 提供的 AscendC 编译宏（ascendc_library 等）
execute_process(
    COMMAND bash -c "find ${ASCEND_HOME_PATH} -name cmake.cmake | head -n 1"
    OUTPUT_VARIABLE ASCENDC_CMAKE_FILE
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if ("${ASCENDC_CMAKE_FILE}" STREQUAL "")
    message(FATAL_ERROR "Can not find cmake.cmake under ${ASCEND_HOME_PATH}, please check CANN installation")
endif()
include(${ASCENDC_CMAKE_FILE})

# 将 op_host / op_kernel 编译为自定义算子动态库
ascendc_library(atanh SHARED ${OP_HOST_SRC} ${OP_KERNEL_SRC})

install(TARGETS atanh
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
        ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
