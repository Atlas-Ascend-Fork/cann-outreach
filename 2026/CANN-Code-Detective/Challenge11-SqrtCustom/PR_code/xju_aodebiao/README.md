# 新疆大学 · 代码侦探 Challenge11 Sqrt

- 提交者：aodebiao（gxhgxh2475698）
- 身份：学生
- 单位：新疆大学

## 实现内容

- 完成形状推导、Host Tiling 与 Kernel，支持 FP16/FP32。
- FP16 转为 FP32 计算平方根后转回；显式处理零输入。
- 根据输入元素数、AIV 数及 UB 容量分块，使用双槽队列和 DataCopyPad 处理尾部。

## 验证结果

CANNJudge 官方评测：**Pass，4/4 测试通过**。

[查看评测记录](https://cannjudge.cn/cann_code_detective/challenge11-sqrtcustom/challenge11-sqrtcustom/submission/6ae176eb1dac5d235b0c0413)
