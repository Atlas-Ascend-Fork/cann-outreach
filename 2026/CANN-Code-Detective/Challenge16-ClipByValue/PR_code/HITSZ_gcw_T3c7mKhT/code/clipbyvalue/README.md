# clipbyvalue

提交团队: 哈尔滨工业大学（深圳）
提交者: 空余


## 算子实现介绍

基于官方模板完成 ClipByValue，支持 float16/float32、ND、(8,2048)。按可用 AIV 核数选择等长分核，GM 拷贝按32字节对齐；三输入队列与输出队列均双缓冲，UB预算包含8份缓冲。核内先 Min(x, max)，再 Max(result, min)，复用输出Tensor作为中间值。CANNJudge提交1685627：Pass，2/2测试点通过，输出错误占比0.00%。AI参与：Codex辅助实现与验证，未复制他人参赛PR。
