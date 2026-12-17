# silu

提交团队: 华南理工大学
提交者: 苏维


## 算子实现介绍

Host 侧：输出形状推导与输入一致；Tiling 按输入 dtype 分发 half/float 模板，结合平台 AIV 核数与 UB 容量完成多核与双缓冲分块切分（workspace 为 0）。
Kernel 侧：多核按 GetBlockIdx() 切分数据，采用 BUFFER_NUM = 2 双缓冲执行 CopyIn → Compute → CopyOut 流水；搬运兼容 32B 对齐（DataCopy）与非对齐尾块（DataCopyPad），计算先调 Sigmoid 再复用输出 Tensor 执行 Mul，无需额外临时 TBuf。
