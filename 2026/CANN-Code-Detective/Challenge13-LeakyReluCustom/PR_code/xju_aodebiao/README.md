# 新疆大学 · 代码侦探 Challenge13 LeakyReLU

- 提交者：aodebiao（gxhgxh2475698）
- 身份：学生
- 单位：新疆大学

## 实现内容

- 完成形状推导、Host Tiling、TilingData 与 Kernel，支持 FP16/FP32。
- negative_slope 由 Host 属性写入 TilingData 后传至 NPU，按输入正负选择 x 或 negative_slope*x。
- 根据输入元素数、AIV 数及 UB 容量分块，使用双槽队列及精确尾部搬运；FP16 使用 FP32 中间计算。

## 验证结果

CANNJudge 官方评测：**Pass，2/2 测试通过**。

[查看评测记录](https://cannjudge.cn/cann_code_detective/challenge13-leakyrelucustom/exercises/submission/6af409086bd0f9be377fad10)
