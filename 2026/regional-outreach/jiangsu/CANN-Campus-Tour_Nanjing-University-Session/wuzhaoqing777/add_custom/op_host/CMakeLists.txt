# =============================================================================
# add_custom 算子工程 —— op_host 侧 CMakeLists.txt
# 构建 Host 侧 Tiling 库（cust_optiling），供 Kernel 侧链接与运行时使用。
# =============================================================================
set(ops_srcs add_custom.cpp)

# CANN 构建时自动生成的 fallback 源码（若存在则一并编入）
if(DEFINED ASCEND_AUTOGEN_PATH)
    file(GLOB fallback_src ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
else()
    set(fallback_src "")
endif()

npu_op_library(cust_optiling TILING
    ${ops_srcs}
    ${fallback_src}
)
