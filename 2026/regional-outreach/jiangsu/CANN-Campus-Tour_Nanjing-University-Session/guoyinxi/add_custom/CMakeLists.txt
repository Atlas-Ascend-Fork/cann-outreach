cmake_minimum_required(VERSION 3.16.0)
project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径：可用 -DASCEND_CANN_PACKAGE_PATH=<path> 显式指定
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if (EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    elseif (EXISTS "C:/Program Files/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "C:/Program Files/Ascend/ascend-toolkit/latest")
    else ()
        message(FATAL_ERROR
            "ASCEND_CANN_PACKAGE_PATH not found, "
            "please specify with -DASCEND_CANN_PACKAGE_PATH=<path-to-cann-toolkit>")
    endif ()
endif ()

message(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64 ${ASCEND_CANN_PACKAGE_PATH}/lib)

file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# Host 侧：算子原型注册 + 形状推导 + tiling 实现，编译为动态库
add_library(add_custom SHARED ${HOST_SRC})
target_include_directories(add_custom PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
target_link_libraries(add_custom PRIVATE ascendcl register tiling_api c_sec)

# Kernel 侧：add_kernel.cpp 由部署/编译框架（ccec）完成设备侧编译，
# 此处仅将其随安装包一并交付。
install(TARGETS add_custom LIBRARY DESTINATION .)
install(FILES ${KERNEL_SRC} DESTINATION op_kernel)
