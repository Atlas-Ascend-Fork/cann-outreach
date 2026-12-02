cmake_minimum_required(VERSION 3.13)
project(add_custom)

if (NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 14)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif ()

set(CMAKE_SKIP_RPATH TRUE)
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG -s")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

# Host 侧 CPU 编译时使用的头文件搜索路径由 build.sh 通过 ADD_ASCEND_API 选项注入
file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp")

add_library(add_custom SHARED ${SRC_FILES})

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# 安装自定义算子库（供算子编译与部署使用）
install(TARGETS add_custom
    LIBRARY DESTINATION lib
)
