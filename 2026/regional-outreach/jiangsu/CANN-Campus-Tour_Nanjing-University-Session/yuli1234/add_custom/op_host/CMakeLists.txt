# host 侧：tiling 动态库
add_library(ops_host_add_custom SHARED add_custom.cpp)

target_include_directories(ops_host_add_custom PRIVATE
    ${ASCEND_CANN_PACKAGE_HOME}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
)

target_link_libraries(ops_host_add_custom PRIVATE
    ascendcl
    register
    tiling
)
