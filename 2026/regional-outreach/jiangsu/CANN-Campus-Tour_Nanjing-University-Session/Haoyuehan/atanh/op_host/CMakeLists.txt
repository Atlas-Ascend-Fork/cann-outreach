# Host 侧构建配置: 编译算子注册库（InferShape / InferDataType / tiling）
cmake_minimum_required(VERSION 3.13)
project(atanh_host CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_HOME_PATH)
  if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
  else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  endif()
endif()

add_library(atanh_host SHARED
  atanh.cpp
  atanh_tiling.cpp
)

target_include_directories(atanh_host PRIVATE
  ${ASCEND_HOME_PATH}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_directories(atanh_host PRIVATE
  ${ASCEND_HOME_PATH}/lib64
)

target_link_libraries(atanh_host PRIVATE
  ge
  ge_common
  ge_utils
  register
  tiling_base
  stdc++
)
