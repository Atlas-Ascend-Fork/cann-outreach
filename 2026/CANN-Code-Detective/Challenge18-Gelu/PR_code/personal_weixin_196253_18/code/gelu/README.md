# gelu

提交团队: 个人开发者
提交者: weixin_196253


## 算子实现介绍

UB 占用：half 输入、输出双缓冲 2×2B + 2×2B = 8B + 3 个 float 中间 buffer（xF、yF、tF）3×4B = 12B = 20B/元素，与 float 版本一致，所以 tiling 用同一个 UB_BYTES_PER_ELEM = 20 就能覆盖两条路径，不需要按 dtype 分开估算。
