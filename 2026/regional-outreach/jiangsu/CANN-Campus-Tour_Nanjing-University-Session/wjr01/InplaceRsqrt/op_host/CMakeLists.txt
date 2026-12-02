# =============================================================================
# op_host：Host 侧（Tiling 库 + 图算子注册库）
# =============================================================================

# --- Tiling 库 ---
add_library(inplace_rsqrt_host SHARED
    src/inplace_rsqrt_tiling.cpp
)

target_include_directories(inplace_rsqrt_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/inc"
    "${CANN_INCLUDE}"
)

target_link_directories(inplace_rsqrt_host PRIVATE "${CANN_LIB}")

set_target_properties(inplace_rsqrt_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${OP_PACKAGE_DIR}/op_host"
)

# --- 图算子注册库 ---
add_subdirectory(src/op_graph)
