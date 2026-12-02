# =============================================================================
# gcd123 —— Host 侧构建
#
# 编译 op_host/gcd123/ 下的算子定义与 tiling 生成代码，
# 产出可被 CANN 运行时加载的 Host 侧算子库 (libopapi_*.so 形态)。
# =============================================================================

set(GCD123_OP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/gcd123")

set(GCD123_HOST_SRC
    "${GCD123_OP_DIR}/gcd123_def.cpp"
    "${GCD123_OP_DIR}/gcd123_tiling.cpp"
)

add_library(op_host_gcd123 SHARED ${GCD123_HOST_SRC})

target_include_directories(op_host_gcd123 PRIVATE
    "${GCD123_OP_DIR}"
    "${ASCEND_TOOLKIT_PATH}/include"
    "${ASCEND_TOOLKIT_PATH}/include/operator"
    "${ASCEND_TOOLKIT_PATH}/include/operator/tiling"
)

# CANN 算子注册 / tiling 相关库
target_link_libraries(op_host_gcd123 PRIVATE
    opapi
    register
    tiling_base
    ge_common
)

set_target_properties(op_host_gcd123 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/op_host"
)
