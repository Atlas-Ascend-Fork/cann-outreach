# addlora_test

提交团队: 上海交通大学
提交者: michellebao


## 算子实现介绍

算子实现介绍
本算子实现动态分组 LoRA 融合。每个 batch 行通过 indices 选择对应租户的 LoRA 权重，先执行 x × weightAᵀ 得到降维特征，再执行 h × weightBᵀ 完成升维，并将结果乘以 scale 后累加到 y 的指定切片，最终写入 y_out。
