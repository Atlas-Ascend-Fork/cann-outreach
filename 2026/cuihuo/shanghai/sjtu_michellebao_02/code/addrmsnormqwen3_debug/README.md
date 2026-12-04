# addrmsnormqwen3_debug

提交团队: 上海交通大学
提交者: michellebao


## 算子实现介绍

实现 Qwen3 融合残差归一化算子 AddRmsNormQwen3。将两路 BF16 输入转为 FP32 后相加，使用未舍入的残差和逐行计算均方根倒数，再乘以缩放权重 gamma。输出归一化结果、残差和及 FP32 均方根倒数。采用多核按行分工，每核复用 gamma，并按实际行宽处理非对齐数据。该版本已通过 CANNJudge 全部测试点。
