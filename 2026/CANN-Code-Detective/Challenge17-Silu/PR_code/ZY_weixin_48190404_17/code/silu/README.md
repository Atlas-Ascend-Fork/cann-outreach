# silu

提交团队: 个人开发者
提交者: weixin_48190404


## 算子实现介绍

SiLU 算子对输入 x 逐元素计算 y = x·sigmoid(x)，是 YOLO 与 Transformer 常用激活函数；支持 float32/float16，输入输出同 shape，输出与输入 dtype 一致。
