# =============================================================================
# intf.cmake —— CANN 头文件与库搜索路径
#   所有需要 CANN 依赖的 target 都在包含本文件后构建，因此统一在这里 include/link。
# =============================================================================

# -----------------------------------------------------------------------------
# 头文件
# -----------------------------------------------------------------------------
set(ASCEND_INCLUDE_DIRS
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/external
)

# -----------------------------------------------------------------------------
# 库目录
# -----------------------------------------------------------------------------
set(ASCEND_LIBRARY_DIRS
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)

include_directories(${ASCEND_INCLUDE_DIRS})
link_directories(${ASCEND_LIBRARY_DIRS})

# -----------------------------------------------------------------------------
# 依赖库：算子原型 / tiling / ACL
#   intf_pub     —— 算子接口公共库
#   exe_graph    —— 执行图
#   register     —— 算子注册
#   tiling_api   —— Tiling 公共接口
#   rt2_registry —— 运行时注册表（需要 whole-archive 链接）
#   ascendcl     —— ACL 运行时
# -----------------------------------------------------------------------------
set(ASCEND_OP_BASE_LIBS
    intf_pub
    exe_graph
    register
    tiling_api
)

set(ASCEND_OP_RT2_LIBS
    -Wl,--whole-archive
    rt2_registry
    -Wl,--no-whole-archive
)

foreach(ascend_lib IN LISTS ASCEND_OP_BASE_LIBS)
    find_library(ASCEND_LIB_${ascend_lib}
                 NAMES ${ascend_lib}
                 PATHS ${ASCEND_LIBRARY_DIRS}
                 NO_DEFAULT_PATH)
    if(NOT ASCEND_LIB_${ascend_lib})
        message(WARNING "[Relu] 未在 ${ASCEND_LIBRARY_DIRS} 找到依赖库 ${ascend_lib}，"
                        "若链接失败请检查 CANN 版本是否为 8.0 及以上")
    endif()
endforeach()
