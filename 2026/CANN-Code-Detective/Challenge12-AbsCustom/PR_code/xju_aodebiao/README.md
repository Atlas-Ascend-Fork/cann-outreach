# 新疆大学 · 代码侦探 Challenge12 Abs

- 提交者：aodebiao（gxhgxh2475698）
- 身份：学生
- 单位：新疆大学

## 实现内容

- 完成形状推导、Host Tiling 与 Kernel，支持 FP16/FP32。
- 使用 Ascend C Abs 指令逐元素计算绝对值。
- 根据输入元素数、AIV 数及 UB 容量分块，使用双槽队列和 DataCopyPad 处理尾部。

## 验证结果

CANNJudge 官方评测：**Pass，2/2 测试通过**。

[查看评测记录](https://cannjudge.cn/cann_code_detective/challenge12-abscustom/challenge12-abscustom/submission/6af408526bd0f9be377e40a1)
