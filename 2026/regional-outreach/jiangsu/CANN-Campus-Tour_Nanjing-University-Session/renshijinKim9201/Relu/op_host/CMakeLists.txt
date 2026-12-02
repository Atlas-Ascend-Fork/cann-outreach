# =============================================================================
# op_host —— 算子 Host 侧
#   · relu.cpp      : Tiling 计算 + InferShape / InferDataType + OpDef 原型
#   · relu_tiling.h : Host / Kernel 共享的 Tiling 数据结构
#
# 编译出两个动态库：
#   libcust_opsproto_rt2.0.so  算子原型库（OP_PROTO_LIB）
#   libcust_opmaster_rt2.0.so  Tiling 库（OP_TILING_LIB）
# =============================================================================

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} ops_srcs)

# -----------------------------------------------------------------------------
# 1. 算子原型库
# -----------------------------------------------------------------------------
add_library(cust_op_proto SHARED ${ops_srcs})
target_compile_definitions(cust_op_proto PRIVATE OP_PROTO_LIB)
target_compile_options(cust_op_proto PRIVATE -fvisibility=hidden)
target_link_libraries(cust_op_proto PRIVATE
        ${ASCEND_OP_BASE_LIBS}
        ${ASCEND_OP_RT2_LIBS})
set_target_properties(cust_op_proto PROPERTIES
        OUTPUT_NAME cust_opsproto_rt2.0)

# -----------------------------------------------------------------------------
# 2. Tiling 库
# -----------------------------------------------------------------------------
add_library(cust_optiling SHARED ${ops_srcs})
target_compile_definitions(cust_optiling PRIVATE OP_TILING_LIB)
target_compile_options(cust_optiling PRIVATE -fvisibility=hidden)
target_link_libraries(cust_optiling PRIVATE
        ${ASCEND_OP_BASE_LIBS}
        ${ASCEND_OP_RT2_LIBS})
set_target_properties(cust_optiling PROPERTIES
        OUTPUT_NAME cust_opmaster_rt2.0)

# -----------------------------------------------------------------------------
# 3. 安装
# -----------------------------------------------------------------------------
install(TARGETS cust_op_proto
        LIBRARY DESTINATION packages/vendors/${vendor_name}/op_proto/lib/linux/${ASCEND_SYSTEM_INFO})
install(TARGETS cust_optiling
        LIBRARY DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/op_tiling/lib/linux/${ASCEND_SYSTEM_INFO})

# 兼容软链接：op_tiling/liboptiling.so -> lib/linux/<arch>/libcust_opmaster_rt2.0.so
install(CODE "
    set(_tiling_dir \"\${CMAKE_INSTALL_PREFIX}/packages/vendors/${vendor_name}/op_impl/ai_core/tbe/op_tiling\")
    file(MAKE_DIRECTORY \"\${_tiling_dir}\")
    execute_process(COMMAND \${CMAKE_COMMAND} -E create_symlink
                    lib/linux/${ASCEND_SYSTEM_INFO}/libcust_opmaster_rt2.0.so
                    \"\${_tiling_dir}/liboptiling.so\")
")
