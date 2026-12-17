# exercises

提交团队: 浙江工业大学
提交者: gcw_0mrTuENc


## 算子实现介绍

基于 Ascend C 编程语言进行开源仓规范化算子开发，在昇腾 NPU 硬件上实现 LeakyReLU 激活算子。与往期不同，本题首次引入属性参数 negative_slope：属性需在 op_def 中注册，由 Tiling 函数读取后写入 tilingData，再下发到 kernel 侧使用。
