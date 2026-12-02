# challenge12_abscustom

提交团队: 个人开发者
提交者: hellozmz


## 算子实现介绍

基于 Ascend C 实现逐元素绝对值算子，支持题目规定的 (8, 2048) float16/float32 输入。采用多核分块、双缓冲队列和 AscendC::Abs，完成数据搬入、计算及搬出。CANNJudge 提交 1093248：2/2 Pass，错误率均为 0.00%。参与者身份：个人开发者。
