# op_host：算子注册 + shape/type 推断 + tiling，编译为 host 侧 .so
set(SRC_FILES
  atanh_def.cpp
  atanh_shape.cpp
  atanh_type.cpp
  atanh_tiling.cpp
)

add_library(atanh_host SHARED ${SRC_FILES})

# 算子框架依赖库。不同 CANN 版本 lib64 下的库名可能略有差异
# （如 graph_utils、ge_common_graph 等），若链接失败请按本地
# $ASCEND_INSTALL_PATH/lib64 中实际存在的算子框架库调整。
target_link_libraries(atanh_host
  operator
  operator_common
  tiling
  graph
  ge_common
  graph_base
)
