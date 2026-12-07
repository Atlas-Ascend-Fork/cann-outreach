# softmax

提交团队: 北京中关村学院
提交者: 孙昆霖


## 算子实现介绍

实现 Ascend C Softmax，支持 1–5 维 ND 张量、float16/float32/bfloat16 和负 dim。末轴按行分块归约，非末轴按连续列分块并行；FP32 中间计算使用减最大值的稳定公式，并处理非对齐尾块。CANNJudge 评测 20/20 通过。
