# tanh

提交团队: 先进数通
提交者: liuliuliu66666


## 算子实现介绍

使用 Ascend C 矢量接口实现 ND 格式的逐元素 Tanh，支持 float32 和 float16，输入输出形状均为 8 × 2048。按行分块，每块 2048 个元素，最多启动 8 个矢量核；可用核数不足时，每核按核数跨行处理。每行从 GM 搬入 UB，通过 AscendC::Tanh 计算后写回 GM。每行搬运长度满足 32 字节对齐。HiDevLab NPU 样例校验 0/16384 不匹配，CANNJudge 在线评测通过 2/2。
