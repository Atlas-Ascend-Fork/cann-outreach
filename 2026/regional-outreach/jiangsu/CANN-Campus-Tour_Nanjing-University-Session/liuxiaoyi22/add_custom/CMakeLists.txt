cmake_minimum_required(VERSION 3.16)
project(add_custom)

# 编译 Host 侧算子（op_host），生成算子动态库
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

include_directories(
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/graph
    ${ASCEND_HOME_PATH}/include/ge
    ${ASCEND_HOME_PATH}/runtime/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

link_directories(
    ${ASCEND_HOME_PATH}/lib64
    ${ASCEND_HOME_PATH}/runtime/lib64
    ${ASCEND_HOME_PATH}/runtime/lib64/stub
)

file(GLOB_RECURSE OP_HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(add_custom SHARED ${OP_HOST_SOURCES})

target_link_libraries(add_custom
    -Wl,--whole-archive
    ops_opproto
    -Wl,--no-whole-archive
    graph
    ge_runner
    ascendcl
    tiling_api
    register
    c_sec
    platform
    error_manager
    slog
)

install(TARGETS add_custom DESTINATION .)
