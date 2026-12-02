cmake_minimum_required(VERSION 3.12)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 软件包路径，可通过 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(CANN_INCLUDE ${ASCEND_CANN_PACKAGE_PATH}/include)
set(CANN_LIB ${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ---------- host 侧：算子注册动态库 ----------
add_library(add_custom_host SHARED
    op_host/add_custom.cpp
    op_host/add_custom_tiling.cpp
)
target_include_directories(add_custom_host PRIVATE
    ${CANN_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_libraries(add_custom_host PRIVATE
    -L${CANN_LIB}
    -lascendcl
    -lregister
    -ltiling
)

# ---------- kernel 侧：Ascend C 核函数 ----------
# CPU 仿真编译
option(ASCEND_CPU_ONLY "Build for CPU simulation only" OFF)

if(ASCEND_CPU_ONLY)
    add_executable(add_custom_kernel op_kernel/add_custom.cpp)
    target_include_directories(add_custom_kernel PRIVATE
        ${CANN_INCLUDE}
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    )
    target_compile_options(add_custom_kernel PRIVATE -g -O0)
endif()
