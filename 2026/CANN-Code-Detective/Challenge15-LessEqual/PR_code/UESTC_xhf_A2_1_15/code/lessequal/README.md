# lessequal

提交团队: 电子科技大学
提交者: 徐海峰


## 算子实现介绍

实现两个等形状输入的逐元素小于等于比较，使用 Compare 生成位掩码，Select 选择 1/0，Cast 转为逐元素一字节 bool。按输入类型选核函数，按 AIV 核数及 UB 容量划分并行块和 tile。CANNJudge 1626411：2/2 PASS，错误占比均为 0.00%。AI 辅助：OpenAI Codex，GPT-6.2。
