# ---------------------------------------------------------------------------
# op_host/CMakeLists.txt
#
# Host 侧构建: 编译 add_custom.cpp（算子注册 + shape 推导 + tiling）
# 为 libadd_custom_host.so, 供 CANN 图引擎加载。
#
# 依赖 CANN 开发环境（ASCEND_CANN_PACKAGE_PATH）, 无 CANN 时自动跳过。
# ---------------------------------------------------------------------------

set(OP_NAME add_custom)

# CANN 安装路径: 顶层 CMakeLists.txt 已探测并缓存, 此处仅做兜底。
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if (DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

add_library(${OP_NAME}_host SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}.cpp
)

target_include_directories(${OP_NAME}_host PRIVATE
    "${ASCEND_CANN_PACKAGE_PATH}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"          # add_custom_tiling.h
    "${CMAKE_SOURCE_DIR}/op_kernel"        # add_custom_tiling.h（kernel 侧共享）
)

target_link_directories(${OP_NAME}_host PRIVATE
    "${ASCEND_CANN_PACKAGE_PATH}/lib64"
)

# CANN 图引擎 / tiling 框架接口库。
target_link_libraries(${OP_NAME}_host PRIVATE
    intf_pub
    exe_graph
    register
    tiling_api
    ascendcl
)

# 符号默认隐藏, 仅导出 OP_ADD 注册入口。
target_compile_options(${OP_NAME}_host PRIVATE -fvisibility=hidden)

set_target_properties(${OP_NAME}_host PROPERTIES
    OUTPUT_NAME ${OP_NAME}_host
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/op_host
)