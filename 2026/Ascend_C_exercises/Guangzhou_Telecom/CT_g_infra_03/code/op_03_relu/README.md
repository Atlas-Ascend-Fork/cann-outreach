# op_03_relu

提交团队: 中国电信
提交者: g_infra


## 算子实现介绍

本题要求基于 Ascend C 编程语言进行开源仓规范化算子开发，在昇腾 NPU 硬件上实现 ReLU 激活算子。

二、算子功能描述
PyTorch 原生算子：torch.nn.functional.relu，即 y = max(0, x)。

参考文档：https://docs.pytorch.org/docs/2.13/generated/torch.nn.modules.activation.ReLU.html#relu
