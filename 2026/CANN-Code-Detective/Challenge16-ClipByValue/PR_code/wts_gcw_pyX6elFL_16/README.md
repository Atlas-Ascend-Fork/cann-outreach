# ClipByValue

三个输入均为形状 `(8, 2048)` 的同类型 ND 张量，支持 FP32 和 FP16。
逐元素计算 `max(min(x, clip_value_max), clip_value_min)`。输出保持输入的类型和形状。

Host 按可用 AIV 核数在 1、2、4、8、16 核中选择可用的最大值，每核最多以 2048 元素为一块搬运。
Kernel 用三条输入队列搬运数据，在输出队列中依次执行 Min 和 Max。

[CANNJudge 提交 1711210](https://cannjudge.cn/cann_code_detective/challenge16-clipbyvalue/clipbyvalue/submission/6b104cc585ad43bbe0f9150e) 通过两个测试点，输出错误占比均为 0.00%，用时 6.22 μs 和 5.77 μs。
项目构建和样例运行说明见 [算子工程](code/clipbyvalue/README.md)。
