# lessequal

提交团队: 浙江工业大学
提交者: gcw_0mrTuENc


## 算子实现介绍

基于 Ascend C 编程语言进行开源仓规范化算子开发，在昇腾 NPU 硬件上实现 LessEqual 比较算子。与往期不同，本题是系列首个输出类型与输入不同的算子：kernel 侧需使用 Compare + Select 数据通路完成比较与选择。
