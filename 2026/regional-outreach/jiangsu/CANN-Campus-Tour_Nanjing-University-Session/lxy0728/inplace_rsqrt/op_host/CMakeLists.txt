# InplaceRsqrt 算子 Host 侧编译配置
# 产出：libinplace_rsqrt_ops.so（算子注册库，供打包进 .opkg）

set(HOST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/inplace_rsqrt.cpp
)

add_library(inplace_rsqrt_ops SHARED ${HOST_SOURCES})

target_include_directories(inplace_rsqrt_ops PRIVATE
    ${CANN_INCLUDE_DIR}
    ${CANN_INCLUDE_DIR}/register
    ${CANN_INCLUDE_DIR}/tiling
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_directories(inplace_rsqrt_ops PRIVATE ${CANN_LIB_DIR})

# 链接库集合随 CANN 版本略有差异，可按实际版本增删
target_link_libraries(inplace_rsqrt_ops PRIVATE
    register
    tiling_base
    graph
    common_utils
)
