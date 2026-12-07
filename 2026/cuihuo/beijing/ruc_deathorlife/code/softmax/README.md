# softmax

提交团队: 中国人民大学
提交者: 张传鑫


## 算子实现介绍

基于题目提供的 Ascend C 工程完成 Softmax 算子实现，补全 kernel、tiling 和 shape 推导相关代码，保持题目规定的目录结构和接口。

本地测试记录：公开 20 个用例、扩展 30 个用例通过，clean build 完成。平台正确性与性能得分以 CANNJudge 官方提交记录为准。

本次提交主要涉及 op_kernel 中的 Softmax 实现、tiling 数据与 key 定义，以及 op_host 中的 tiling 和 shape 推导文件。
最终得分：69.91
