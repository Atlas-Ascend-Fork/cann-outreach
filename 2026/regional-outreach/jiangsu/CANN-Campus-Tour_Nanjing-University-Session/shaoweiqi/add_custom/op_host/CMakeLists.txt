# op_host 侧子模块
# op_def:   算子定义 (.tde 由 build.sh 编译)
# op_graph: 图侧解析器 (shape/data type 推断)
# tiling:   tiling 参数计算
# op_api:   torch 扩展入口
add_subdirectory(op_def)
add_subdirectory(op_graph)
add_subdirectory(tiling)
add_subdirectory(op_api)
