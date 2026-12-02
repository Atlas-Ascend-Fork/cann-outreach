# add_custom 算子 host 侧 CMakeLists（CANN 8.0 自定义算子工程模板）
# 说明：msopgen gen 会按 CANN 版本生成精确版本；此处为模板参考。
#
# 构建产物：
#   - 原型定义 + shape/类型推导 -> libcust_opsproto_<vendor>.so + op_proto.h
#   - Tiling 实现               -> liboptiling.so（libcust_opmaster_rt2.0.so）
#   - 算子信息库               -> *.json
#   - aclnn 单算子 API          -> aclnn_add_custom.h / aclnn_add_custom.cpp -> libcust_opapi.so
#
# host 侧实现文件（本目录）
set(OP_HOST_SRC add_custom.cpp)

# 调用 CANN cmake/ 提供的主机侧编译函数，完成上述原型库 / tiling 库 / aclnn API 库的构建。
# 具体函数名与参数以 msopgen gen 生成的 CMakeLists.txt 为准。
