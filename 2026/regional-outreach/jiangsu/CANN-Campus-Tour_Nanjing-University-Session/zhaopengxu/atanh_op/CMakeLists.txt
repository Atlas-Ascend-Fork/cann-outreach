# atanh 自定义算子顶层 CMake
# 用法：cmake -B build -DASCEND_INSTALL_PATH=<CANN 安装目录>
cmake_minimum_required(VERSION 3.13)
project(AtanhOp)

# CANN 安装路径（含 include/ 与 lib64/），默认取 $ASCEND_HOME/ascend-toolkit
if (NOT DEFINED ASCEND_INSTALL_PATH)
  if (DEFINED ENV{ASCEND_HOME})
    set(ASCEND_INSTALL_PATH "$ENV{ASCEND_HOME}/ascend-toolkit")
  else()
    set(ASCEND_INSTALL_PATH "/usr/local/Ascend/ascend-toolkit")
  endif()
endif()
message(STATUS "ASCEND_INSTALL_PATH = ${ASCEND_INSTALL_PATH}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wno-deprecated-declarations)

# host 侧（op_host / op_graph）公共头文件与库路径
include_directories(
  ${ASCEND_INSTALL_PATH}/include
  ${ASCEND_INSTALL_PATH}/ascendc/include
  ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)
link_directories(${ASCEND_INSTALL_PATH}/lib64)

add_subdirectory(op_host)
add_subdirectory(op_graph)
add_subdirectory(op_kernel)
