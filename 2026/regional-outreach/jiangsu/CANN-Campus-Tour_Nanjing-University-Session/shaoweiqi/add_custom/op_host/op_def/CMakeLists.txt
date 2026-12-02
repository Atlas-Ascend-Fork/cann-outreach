# 算子定义模块
# add_custom.tde 由 build.sh 调用 tde_compiler.py 编译,
# 生成产物位于 build/op_host/op_def/, 供 op_graph 与 tiling 模块引用。
# 此处声明生成产物的 include 路径。
include_directories(${CMAKE_BINARY_DIR}/op_host/op_def)
