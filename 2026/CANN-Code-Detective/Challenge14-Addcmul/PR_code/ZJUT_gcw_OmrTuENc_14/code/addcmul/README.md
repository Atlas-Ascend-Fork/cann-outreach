# addcmul

提交团队: 浙江工业大学
提交者: gcw_0mrTuENc


## 算子实现介绍

基于 Ascend C 编程语言进行开源仓规范化算子开发，在昇腾 NPU 硬件上实现 Addcmul 组合计算算子。与往期不同，本题是系列首个三输入算子：三条输入队列的流水编排、多路 Global Memory 切分，以及标量属性 value 的下发与使用。
