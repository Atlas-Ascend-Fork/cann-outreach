# =============================================================================
# package.cmake —— 安装包目录约定
#
# 安装后的目录树（相对于 ${ASCEND_OPP_PATH}）：
#   vendors/<vendor_name>/
#     ├── op_proto/lib/linux/<arch>/libcust_opsproto_rt2.0.so   算子原型库
#     ├── op_impl/ai_core/tbe/op_tiling/lib/linux/<arch>/libcust_opmaster_rt2.0.so
#     ├── op_impl/ai_core/tbe/op_tiling/liboptiling.so          兼容软链接
#     ├── op_impl/ai_core/tbe/kernel/<soc>/relu/relu.o          Kernel 二进制
#     └── version.info
#
# 打包动作由 build.sh 调用 scripts/pack_run.sh 完成（生成自解压 .run）。
# =============================================================================

if(NOT ASCEND_SYSTEM_INFO)
    message(FATAL_ERROR "[Relu] ASCEND_SYSTEM_INFO 未定义，请检查 scripts/cmake/func.cmake")
endif()

# 生成的安装包名：<build_out>/<name>.run
set(RELU_PACKAGE_RUN_NAME "custom_opp_relu" CACHE STRING "安装包文件名（不含 .run）")
file(WRITE ${CMAKE_BINARY_DIR}/package_run_name.txt "${RELU_PACKAGE_RUN_NAME}")

message(STATUS "[Relu] run package : ${RELU_PACKAGE_RUN_NAME}.run")
