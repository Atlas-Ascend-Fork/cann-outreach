# LessEqualCustom

支持 `(8, 2048)` ND float16 和 float32 输入，逐元素计算 `x1 <= x2`，输出一个字节的布尔值。

Host 以 256 个元素为对齐单位分核，单块最多 512 个元素。核函数用 Compare(LE) 生成位掩码，Select 与 Cast 将其展开为 uint8 的 0 或 1。

首版提交 `ed098074` 对应的 [CANNJudge 提交 1522464](https://cannjudge.cn/cann_code_detective/challenge15-lessequal/lessequal/submission/6b05b58885ad43bbe04a6bc8)通过 2/2 测试点，两项输出错误占比均为 0.00%，用时 7.01 μs 和 6.52 μs。
