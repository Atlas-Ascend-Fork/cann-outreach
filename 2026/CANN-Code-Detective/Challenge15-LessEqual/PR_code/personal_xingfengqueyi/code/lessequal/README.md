# lessequal

提交团队: personal
提交者: xingfengqueyi


## 算子实现介绍

使用 Compare(CMPMODE::LE) 生成位打包掩码，Duplicate 构造真/假值向量，Select(VSEL_TENSOR_TENSOR_MODE) 按掩码选择后 Cast 展开为 uint8 bool 输出；Tiling 多核切分 blockFactor 按 32 元素对齐、UB 分块 ubFactor 按 128 元素对齐保证 Compare/Select 整 repeat 计算，BUFFER_NUM=2 双缓冲；float 路径经 fp32-&gt;fp16-&gt;uint8 双跳 Cast。
