# add_custom 算子 kernel 侧 CMakeLists（CANN 8.0 自定义算子工程模板）
# 说明：msopgen gen 会按 CANN 版本生成精确版本；此处为模板参考。
# 构建产物：kernel 侧二进制 .o + 描述 json（二进制发布），或保留 .cpp 源码（源码发布）。
# 依赖 CANN cmake/ 目录提供的 add_ops_compile_options / add_kernels_compile 等函数。

# 自定义编译选项（可选）：Debug 下加 -g -O0；-sanitizer 等按需添加
# 语法：add_ops_compile_options(<OpType|ALL> [COMPUTE_UNIT <soc>...] OPTIONS <option>...)
if ("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
  add_ops_compile_options(ALL OPTIONS -g -O0)
endif()

# 编译本目录下的 kernel 实现（add_custom.cpp），生成 kernel 交付件
add_kernels_compile()
