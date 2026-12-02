# ============================================================================
# op_host 构建配置
#
# 使用 CANN 提供的 msopconvert 工具, 将算子定义(gcd123.cpp)编译为:
#   1. 算子 Proto 文件: <OP_PROTO_DIR>/<OP_NAME>.op
#   2. Host 侧动态库:   <OP_PROTO_DIR>/lib<OP_NAME>*.so (Tiling 实现)
#
# 前置条件: 已 source CANN 的 set_env.sh, msopconvert 位于 PATH 中。
# ============================================================================

find_program(MSOPCONVERT_EXECUTABLE NAMES msopconvert)
if(NOT MSOPCONVERT_EXECUTABLE)
    message(FATAL_ERROR
        "未找到 msopconvert 工具。请先执行: source ${ASCEND_HOME_PATH}/set_env.sh 后再构建。")
endif()

file(MAKE_DIRECTORY ${OP_PROTO_DIR})

add_custom_command(
    OUTPUT ${OP_PROTO_DIR}/${OP_NAME}.op
    COMMAND ${MSOPCONVERT_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
            --opbase ${OP_PROTO_DIR}
            --build
            --pkg
            --soc_version=${SOC_VERSION}
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}_tiling.h
    COMMENT "msopconvert: 编译算子 Host 侧, 生成算子 Proto 与 Host 库 (${OP_NAME})"
    VERBATIM
)

add_custom_target(${OP_NAME}_host DEPENDS ${OP_PROTO_DIR}/${OP_NAME}.op)
