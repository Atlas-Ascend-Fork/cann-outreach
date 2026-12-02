# add_custom 算子工程构建配置
cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 相关路径（优先使用环境变量 ASCEND_HOME_PATH）
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
  if(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  else()
    set(ASCEND_HOME_PATH "$ENV{HOME}/Ascend/ascend-toolkit/latest")
  endif()
else()
  set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# 引入 CANN 提供的编译配置
include(${ASCEND_HOME_PATH}/operator/cmake/config.cmake)

# Host 侧与 Kernel 侧源码目录
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# 生成算子二进制（昇腾 AI 处理器自定义算子包）
add_ops_target(
  TARGET add_custom
  SOC_VERSION ${SOC_VERSION}
  SOURCES ${KERNEL_SRC}
  OPS_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
)

# host 侧源码同时纳入 IDE/语法检查（不影响算子包生成）
add_library(add_custom_host STATIC EXCLUDE_FROM_ALL ${HOST_SRC})
target_include_directories(add_custom_host PRIVATE
  ${ASCEND_HOME_PATH}/include
  ${ASCEND_HOME_PATH}/include/graph
  ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
