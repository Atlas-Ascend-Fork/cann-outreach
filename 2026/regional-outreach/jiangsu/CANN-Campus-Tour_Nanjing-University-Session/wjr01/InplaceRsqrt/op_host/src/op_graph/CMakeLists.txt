# =============================================================================
# op_graph：图（GE）算子注册库
# =============================================================================
add_library(inplace_rsqrt_graph SHARED
    inplace_rsqrt.cc
)

target_include_directories(inplace_rsqrt_graph PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../inc"
    "${CANN_INCLUDE}"
)

target_link_directories(inplace_rsqrt_graph PRIVATE "${CANN_LIB}")

# 产物输出到统一目录
set_target_properties(inplace_rsqrt_graph PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${OP_PACKAGE_DIR}/op_host"
)
