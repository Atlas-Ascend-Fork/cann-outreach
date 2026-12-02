# atanh 算子 —— op_host 侧构建
#
# 产物：libatanh_host.so（包含 tiling 实现），
# 连同 atanh.def / atanh.json 一起由 asc_opc 打包为算子安装包。

set(OP_NAME atanh)

add_library(${OP_NAME}_host SHARED
    src/${OP_NAME}_tiling.cpp
)

target_include_directories(${OP_NAME}_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CANN_TILING_INCLUDE}
)

# 算子注册文件（def / json）随库一起输出，供 asc_opc 使用
add_custom_command(TARGET ${OP_NAME}_host POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.def
        ${CMAKE_BINARY_DIR}/${OP_NAME}.def
    COMMAND ${CMAKE_COMMAND} -E copy
        ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.json
        ${CMAKE_BINARY_DIR}/${OP_NAME}.json
    COMMENT "Copy ${OP_NAME} registration files to build dir"
)

message(STATUS "op_host: ${OP_NAME}_host target configured.")
