# =============================================================================
# add_custom op_host 构建配置
#
# 职责：
#  1. 由 add_custom.proto 生成 tiling protobuf 头/源（add_custom_tiling.pb.h/.cc）
#  2. 编译 Host 侧源码（add_custom.cpp、add_custom_tiling.cpp）为静态库
#  3. 将算子注册文件（json/yaml）拷贝到输出目录供 op_info 生成阶段使用
# =============================================================================
cmake_minimum_required(VERSION 3.13)

# ---------- 定位 protoc ----------
find_program(PROTOC_EXECUTABLE NAMES protoc
    HINTS "${ASCEND_HOME_PATH}/tools" "${ASCEND_HOME_PATH}/usr/local/bin")
if (NOT PROTOC_EXECUTABLE)
    message(FATAL_ERROR "未找到 protoc。请确认 CANN 环境已加载（source set_env.sh）。")
endif()
message(STATUS "protoc = ${PROTOC_EXECUTABLE}")

# tiling_base.proto 的搜索路径（随 CANN 版本位置可能不同，可按需调整）
set(TILING_BASE_INC "${ASCEND_HOME_PATH}/ascendc/eta/standard/include")

# ---------- 生成 tiling protobuf ----------
set(TILING_PROTO ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.proto)
set(TILING_PB_H  ${CMAKE_CURRENT_BINARY_DIR}/add_custom_tiling.pb.h)
set(TILING_PB_CC ${CMAKE_CURRENT_BINARY_DIR}/add_custom_tiling.pb.cc)

add_custom_command(
    OUTPUT ${TILING_PB_H} ${TILING_PB_CC}
    COMMAND ${PROTOC_EXECUTABLE}
            --cpp_out=${CMAKE_CURRENT_BINARY_DIR}
            -I ${CMAKE_CURRENT_SOURCE_DIR}
            -I ${TILING_BASE_INC}
            ${TILING_PROTO}
    DEPENDS ${TILING_PROTO}
    COMMENT "Generating add_custom_tiling.pb.h / .pb.cc"
    VERBATIM
)

# ---------- Host 侧静态库 ----------
add_library(add_custom_host STATIC
    add_custom.cpp
    add_custom_tiling.cpp
    ${TILING_PB_CC}
)

target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/tools
    ${ASCEND_HOME_PATH}/ascendc/eta/standard/include
)

target_link_directories(add_custom_host PRIVATE ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(add_custom_host PRIVATE
    ${ASCEND_HOME_PATH}/lib64/libtiling_base.so
)

# ---------- 拷贝算子注册文件到输出目录 ----------
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/op_host)
add_custom_command(TARGET add_custom_host POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.json
            ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.yaml
            ${CMAKE_BINARY_DIR}/op_host/
    COMMENT "Staging add_custom.json / add_custom.yaml"
)
