# =============================================================================
# op_host 侧构建配置
# 目标：编译 add_custom 的 Host 实现（InferShape / InferDataType / Tiling + 注册）
#       为共享库 libadd_custom.so，供 CANN GE 框架加载。
# 说明：下方 CANN 头文件 / 库路径为 8.x 常见布局；不同版本请按需调整。
# =============================================================================
set(OP_NAME add_custom)

set(CANN_HOME ${ASCEND_HOME_PATH})
if(NOT CANN_HOME)
    message(FATAL_ERROR "未找到 ASCEND_HOME_PATH，请先执行 build.sh（或 source set_env.sh）")
endif()

file(GLOB HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
if(NOT HOST_SOURCES)
    message(FATAL_ERROR "op_host/src 下未找到源文件")
endif()

add_library(${OP_NAME} SHARED ${HOST_SOURCES})

target_include_directories(${OP_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CANN_HOME}/include
    ${CANN_HOME}/include/ge
)

# 链接 GE / 平台库（按实际 CANN 版本调整库名与路径）
target_link_libraries(${OP_NAME} PRIVATE
    ${CANN_HOME}/lib64/libge_common_ops.so
    ${CANN_HOME}/lib64/libge_common.so
    ${CANN_HOME}/lib64/libtiling_base.so
)

set_target_properties(${OP_NAME} PROPERTIES
    OUTPUT_NAME ${OP_NAME}
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/op_host
)
