# Gcd123 op_host：宿主侧形状/类型推导动态库
file(GLOB HOST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

add_library(gcd123_op_host SHARED ${HOST_SRCS})

target_include_directories(gcd123_op_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME_PATH}/include
)

target_link_directories(gcd123_op_host PRIVATE
    ${ASCEND_HOME_PATH}/lib64
)

# GE 算子注册与基础库；不同 CANN 版本库名可能略有差异，请按安装版本调整
target_link_libraries(gcd123_op_host PRIVATE
    ge
    common_utils
)
