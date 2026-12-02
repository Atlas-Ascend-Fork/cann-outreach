# =============================================================================
# InplaceRsqrt —— op_host 构建配置 (Host 侧 Tiling 库)
#
# 由根 CMakeLists.txt 通过 add_subdirectory(op_host) 引入;
# 依赖根目录已加载的 AddOp 模块与变量: ASCEND_SOC_SERIES / ASCEND_AUTOGEN_PATH。
# =============================================================================

# SOC 系列宏: op_host/inplacersqrt.cpp 中 AddConfig(ASCENDC_SOC_NAME) 使用
add_compile_definitions(ASCENDC_SOC_NAME="${ASCEND_SOC_SERIES}")

set(inplacersqrt_host_srcs ${CMAKE_CURRENT_SOURCE_DIR}/inplacersqrt.cpp)

# npu_op_code_gen 自动生成的 fallback 源码 (若存在)
file(GLOB inplacersqrt_fallback_srcs ${ASCEND_AUTOGEN_PATH}/fallback_*.cpp)
if (inplacersqrt_fallback_srcs)
    set_source_files_properties(${inplacersqrt_fallback_srcs} PROPERTIES GENERATED TRUE)
endif()

# 构建 Host 侧 Tiling 库 (算子包组件之一)
npu_op_library(cust_optiling TILING
    ${inplacersqrt_host_srcs}
    ${inplacersqrt_fallback_srcs}
)
