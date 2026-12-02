# AddCustom (add_custom) 自定义算子 —— 顶层构建配置
# 构建入口为 build.sh（设置 CMAKE_INSTALL_PREFIX 为 CANN 自定义算子安装路径）

cmake_minimum_required(VERSION 3.16)

project(add_custom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_subdirectory(op_host)
add_subdirectory(op_kernel)
