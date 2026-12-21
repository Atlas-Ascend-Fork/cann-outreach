# op_01_sub

提交团队: 浙江工业大学
提交者: m0_73491707


## 算子实现介绍

使用 Ascend C 实现形状为 8×2048 的逐元素矢量减法 z = x - y，支持 float16 和 float32。将数据分配到 8 个核，每核按 128 个元素分块搬入 UB，调用 AscendC::Sub 计算后写回 GM。CANNJudge 两个测试点均通过。
