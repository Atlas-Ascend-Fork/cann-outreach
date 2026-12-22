# addcmul

提交团队: 浙江大学
提交者: CyndiZ


## 算子实现介绍

单核分片处理三个输入；float16 使用 float32 中间结果，读取 value 属性并计算 input + value * x1 * x2。CANNJudge 两个测试点通过。
