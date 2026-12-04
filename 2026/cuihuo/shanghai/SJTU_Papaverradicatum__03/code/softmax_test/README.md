# softmax_test

上海交通大学学生 Papaverradicatum_ 提交，参赛标识为 `Papaverradicatum__03`。

## 实现

在指定维度上先求最大值，再用 FP32 计算指数与归一化。内核按归约轴位置和连续内维划分工作，以独立的输入与输出缓冲处理整块和尾块。

CANNJudge 提交记录为 `1623837`。

`kernel.asc` 的 SHA-256 为 `52aad336cc79f55db1abc6c535f40a030f55738a6c4a7d3938b8a10d32d9d803`。
