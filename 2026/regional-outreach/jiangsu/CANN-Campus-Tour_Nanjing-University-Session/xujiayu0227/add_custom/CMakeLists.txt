cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)

# Ascend C 算子开发包所在路径，按实际 CANN 安装路径调整
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
        CACHE STRING "Ascend CANN package installation path")
endif()

add_definitions(-DASCENDC_CPU_DEBUG)   # CPU 调试模式；上板时删除此行

add_executable(add_custom
    op_kernel/add_custom.cpp
    op_host/add_custom.cpp)

target_include_directories(add_custom PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    op_host)

target_link_directories(add_custom PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64)

target_link_libraries(add_custom PRIVATE
    ascendcl
    tiling_api
    c_sec)
