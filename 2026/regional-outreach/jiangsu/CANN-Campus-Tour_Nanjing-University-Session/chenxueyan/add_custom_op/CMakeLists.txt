# =========================================================
# add_custom 自定义算子 构建配置
# 仅构建 host 侧动态库；kernel 侧 .o 由 build.sh 调用 ccec 编译
# =========================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------- CANN toolkit 路径 ----------
# 优先取 -DASCEND_HOME_PATH，其次环境变量，最后默认安装路径
if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    elseif(DEFINED ENV{ASCEND_HOME})
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME}/ascend-toolkit/latest")
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# ---------- ccec host 模式编译出的 tiling 目标文件 ----------
if(NOT DEFINED TILING_O_PATH OR TILING_O_PATH STREQUAL "")
    set(TILING_O_PATH "${CMAKE_CURRENT_SOURCE_DIR}/out/add_custom_tiling.o")
endif()
message(STATUS "TILING_O_PATH = ${TILING_O_PATH}")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/include
    ${ASCEND_HOME_PATH}/include
)

# ---------- host 侧动态库 ----------
add_library(add_custom_host SHARED
    op_host/src/add_custom.cpp
    op_host/src/register_op.cc
    ${TILING_O_PATH}
)

set_target_properties(add_custom_host PROPERTIES
    OUTPUT_NAME "add_custom_host"
    PREFIX "lib"
)

target_link_libraries(add_custom_host
    ${ASCEND_HOME_PATH}/lib64/libcust_ops_api.so
    ${ASCEND_HOME_PATH}/lib64/libregister.so
)

install(TARGETS add_custom_host LIBRARY DESTINATION lib)
