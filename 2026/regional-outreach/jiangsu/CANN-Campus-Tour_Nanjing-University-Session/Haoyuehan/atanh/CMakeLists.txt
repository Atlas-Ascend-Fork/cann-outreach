# atanh 算子工程构建配置
# 统一调度 op_host（Host 侧算子注册/tiling）与 op_kernel（Ascend C Kernel）构建
cmake_minimum_required(VERSION 3.13)
project(atanh CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# CANN toolkit 路径（优先使用环境变量 ASCEND_HOME_PATH）
if(NOT DEFINED ASCEND_HOME_PATH)
  if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
  elseif(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME}/ascend-toolkit/latest")
  else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  endif()
endif()
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

add_subdirectory(op_host)
add_subdirectory(op_kernel)
