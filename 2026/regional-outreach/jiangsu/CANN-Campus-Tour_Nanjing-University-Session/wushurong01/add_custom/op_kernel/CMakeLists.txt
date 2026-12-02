# AddCustom (add_custom) 算子 —— Kernel 侧构建配置
# 产物: libadd_custom.so

cmake_minimum_required(VERSION 3.16)

project(add_custom_kernel CXX)

set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fno-exceptions -fno-rtti -Wno-pedantic")

set(kernel_inc
    $ENV{ASCEND_HOME_PATH}/ascendc/include
    $ENV{ASCEND_HOME_PATH}/include
)

link_directories(
    $ENV{ASCEND_HOME_PATH}/ascendc/lib64
    $ENV{ASCEND_HOME_PATH}/lib64
)

file(GLOB kernel_src ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(add_custom SHARED ${kernel_src})
target_include_directories(add_custom PRIVATE ${kernel_inc})
target_link_libraries(add_custom
    ascendcl
    tiling
    opdef
)

install(TARGETS add_custom LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/ascendc/ops/kernel_ops/kernels)
