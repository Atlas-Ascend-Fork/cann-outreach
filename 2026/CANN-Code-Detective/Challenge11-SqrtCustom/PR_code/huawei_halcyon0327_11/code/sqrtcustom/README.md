# sqrtcustom

提交团队: 华为技术有限公司  
提交者: halcyon0327

## 算子实现介绍

基于 Ascend C 实现 ND 格式 FP16、FP32 张量的逐元素平方根。Host 按输入长度选择分块方式。固定小输入使用对齐搬运，通用路径按块处理连续区间并支持未对齐的尾段。每块超过 32768 个 FP16 元素或 16384 个 FP32 元素时启用双缓冲，每片 32 KiB。

## 验证结果

CANNJudge 提交 #1278514 的四个测试点全部通过，输出错误占比均为 0.00%，耗时依次为 1.78、1.68、11.43、14.08 µs。另在昇腾 A2 上通过 6 条 ATK 冒烟用例，以及 7 组输入形状和类型、每组更换 6 次数据的 42 次精度校验。

[查看官方评测记录](https://cannjudge.cn/cann_code_detective/challenge11-sqrtcustom/challenge11-sqrtcustom/submission/6af454ff6bd0f9be371918a8)
