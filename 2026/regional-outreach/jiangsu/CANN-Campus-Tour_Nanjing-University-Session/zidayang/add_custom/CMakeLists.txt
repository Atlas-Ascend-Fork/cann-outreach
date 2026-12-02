# add_custom 顶层 CMakeLists
# 构建 host 侧 tiling 库（op_host/）。
# 算子 kernel 由 ccec 编译，见 scripts/build_kernel.sh（由 build.sh 统一调度）。
cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(add_custom_tiling SHARED
    op_host/add_custom_tiling.cpp
)
target_include_directories(add_custom_tiling PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
set_target_properties(add_custom_tiling PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
