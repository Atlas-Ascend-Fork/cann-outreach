cmake_minimum_required(VERSION 3.13.4)
project(AddCustomOp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 根目录: source set_env.sh 后由环境变量 ASCEND_HOME 提供
if(NOT DEFINED ASCEND_HOME)
    set(ASCEND_HOME $ENV{ASCEND_HOME})
endif()
if(NOT DEFINED ASCEND_HOME OR ASCEND_HOME STREQUAL "")
    message(FATAL_ERROR "ASCEND_HOME 未设置: 请先 source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()

set(ASCEND_HOME_INCLUDE ${ASCEND_HOME}/include)
set(ASCEND_HOME_LIB ${ASCEND_HOME}/lib64)

# host 侧; kernel 由 op-build 编译 (手工编译方案见 op_kernel/CMakeLists.txt)
add_subdirectory(op_host)
