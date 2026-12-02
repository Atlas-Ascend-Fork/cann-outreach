cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)

# CANN 包路径，可通过环境变量 ASCEND_HOME_PATH 指定，如 /usr/local/Ascend/ascend-toolkit/latest
if (NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif ()

# 产出目录
set(OUT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build_out)
file(MAKE_DIRECTORY ${OUT_DIR})

# ---------------- op_host ----------------
add_library(add_custom_host SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp)

target_include_directories(add_custom_host PRIVATE
    ${ASCEND_HOME_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

target_link_libraries(add_custom_host PRIVATE
    -Wl,--whole-archive
    ascendc_op_host
    -Wl,--no-whole-archive)

# ---------------- op_kernel（AI Core, Ascend910）----------------
add_library(add_custom_kernel SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)

target_include_directories(add_custom_kernel PRIVATE
    ${ASCEND_HOME_PATH}/include)

target_compile_options(add_custom_kernel PRIVATE
    -fno-c++-static -fno-common -std=c++14
    --aicore-type=ascend910 --aorig-format
    -mllvm -align=16)

set_target_properties(add_custom_kernel PROPERTIES
    LINKER_LANGUAGE CXX)

# 安装产物到 build_out
install(TARGETS add_custom_host add_custom_kernel
        LIBRARY DESTINATION ${OUT_DIR})
