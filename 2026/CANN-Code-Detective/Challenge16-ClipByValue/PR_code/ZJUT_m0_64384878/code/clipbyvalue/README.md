# clipbyvalue

提交团队: 浙江工业大学
提交者: m0_64384878


## 算子实现介绍

本算子实现逐元素裁剪：y = max(min(x, clip_value_max), clip_value_min)。Host 侧 Tiling 根据输入 dtype 选择模板分支（float16 / float），并配置核数与数据切分；Kernel 侧先 Min 再 Max 完成两次裁剪，尾块使用 DataCopyPad 处理非 32B 对齐，保证边界安全。
