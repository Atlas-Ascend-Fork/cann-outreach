cmake_minimum_required(VERSION 3.16)
project(atanh)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

# CANN 包路径，可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 指定
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

find_package(ascendc REQUIRED PATHS ${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake)

# Kernel 侧源文件
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
# Host 侧源文件
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# 编译 Kernel（AIV 模式）
add_kernel(atanh_kernel OPrime ${KERNEL_SRC})
target_include_directories(atanh_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

# 编译 Host 侧动态库
add_library(atanh SHARED ${HOST_SRC})
target_include_directories(atanh PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
target_link_libraries(atanh PRIVATE ascend_host)

install(TARGETS atanh DESTINATION .)
