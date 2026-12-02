set(OP_HOST_SO AddCustom)

add_library(${OP_HOST_SO} SHARED add_custom.cpp)

target_include_directories(${OP_HOST_SO} PRIVATE
    ${ASCEND_HOME_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel   # tiling 头文件
)

# host so 中的 ge 符号由 CANN 运行时加载时解析, 此处不显式链接
