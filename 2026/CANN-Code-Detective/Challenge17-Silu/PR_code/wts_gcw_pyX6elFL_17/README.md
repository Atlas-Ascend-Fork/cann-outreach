# SiLU

逐元素计算 `y = x * sigmoid(x)`。输入为 `(8, 2048)` 的 ND 张量，支持 FP16 和 FP32，输出沿用输入的数据类型和形状。

Host 根据可用 AIV 核数切分元素，以 32 字节对齐核间起点和分块。Kernel 通过双缓冲队列搬运数据，在输出缓冲区先算 Sigmoid，再与输入逐元素相乘。

[CANNJudge 提交 1877168](https://cannjudge.cn/cann_code_detective/challenge17-silu/silu/submission/6b1a67ff85ad43bbe0cceb86) 两项测试均通过，输出错误占比均为 0.00%，耗时分别为 6.23 μs 和 5.83 μs。

构建和运行指引见[算子工程](code/silu/README.md)。
