# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# add_custom op_host 构建配置：
#   1. 将 OpDef 与 tiling 编译为 opapi 动态库 libopapi_add_custom.so
#   2. 将算子定义 proto 编译为 opdef 描述文件 add_custom.pb

set(OP_NAME add_custom)
set(OPAPI_LIB_NAME opapi_${OP_NAME})

# host 侧依赖的头文件目录
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/tools/ascendc/include
)

# OpDef + tiling 源文件
set(OP_HOST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}_tiling.cpp
)

add_library(${OPAPI_LIB_NAME} SHARED ${OP_HOST_SOURCES})
set_target_properties(${OPAPI_LIB_NAME} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

# 链接 CANN opapi 运行时库
target_link_directories(${OPAPI_LIB_NAME} PRIVATE ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(${OPAPI_LIB_NAME} PRIVATE opapi_tiling)

# 编译 opdef proto -> pb（使用 CANN 自带的 protoc 与 op_def 描述文件）
set(OPDEF_PROTO_DIR ${ASCEND_HOME_PATH}/tools/ascendc/impl/proto/generator/protos)
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/lib/${OP_NAME}.pb
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/lib
    COMMAND /bin/sh -c
            "${ASCEND_HOME_PATH}/tools/ascendc/bin/protoc"
            " --proto_path=${CMAKE_CURRENT_SOURCE_DIR}"
            " --proto_path=${OPDEF_PROTO_DIR}"
            " ${OP_NAME}.proto > ${CMAKE_BINARY_DIR}/lib/${OP_NAME}.pb"
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.proto
    COMMENT "Generate opdef pb for ${OP_NAME}"
    VERBATIM
)
add_custom_target(${OP_NAME}_opdef ALL DEPENDS ${CMAKE_BINARY_DIR}/lib/${OP_NAME}.pb)
