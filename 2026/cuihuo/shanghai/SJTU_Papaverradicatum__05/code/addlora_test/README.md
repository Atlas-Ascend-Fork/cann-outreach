# addlora_test

上海交通大学学生 Papaverradicatum_ 提交，参赛标识为 `Papaverradicatum__05`。

## 实现

按样本的分组索引选择 LoRA 权重，计算低秩投影并累加到指定输出区间。内核按形状选择分行向量路径或 Cube 矩阵乘路径，长 K 投影分面板搬运和计算。

CANNJudge 提交记录为 `1624592`。

`kernel.asc` 的 SHA-256 为 `2c3b93b161e8dee8f15597e7655fb05ece19f8d913179338114c9ef462a41f99`。
