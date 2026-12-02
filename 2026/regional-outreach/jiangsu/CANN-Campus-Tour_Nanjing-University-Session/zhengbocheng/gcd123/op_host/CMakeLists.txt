# ============================================================================
# Gcd123 op_host 构建配置
# 产物：
#   - host tiling 动态库 libcust_opapi.so（含 TilingFunc 与 OpDef 注册）
#   - tiling 配置 gcd123.tilingdef
# ============================================================================
set(CUST_OP_NAME "gcd123")
set(CUST_OP_API_NAME "cust_opapi")

include_directories(
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/x86_64-linux
    ${CMAKE_CURRENT_SOURCE_DIR}
)

set(OPS_PATH ${CMAKE_CURRENT_SOURCE_DIR}/${CUST_OP_NAME}/ops)

file(GLOB HOST_SOURCE_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/${CUST_OP_NAME}/*.cpp
)

add_library(${CUST_OP_API_NAME} SHARED ${HOST_SOURCE_FILES})
target_compile_options(${CUST_OP_API_NAME} PRIVATE -fPIC)
target_link_libraries(${CUST_OP_API_NAME}
    ${ASCEND_HOME_PATH}/lib64/libopapi.so
)

# 随产物输出 tilingdef
add_custom_command(TARGET ${CUST_OP_API_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_INSTALL_PREFIX}/ops
    COMMAND ${CMAKE_COMMAND} -E copy ${OPS_PATH}/${CUST_OP_NAME}.tilingdef ${CMAKE_INSTALL_PREFIX}/ops/
)

install(TARGETS ${CUST_OP_API_NAME} LIBRARY DESTINATION lib)
install(FILES ${OPS_PATH}/${CUST_OP_NAME}.tilingdef DESTINATION ops)
