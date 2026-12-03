# op_03_relu

提交团队: 中国电信研究院
提交者: yikangLin


## 算子实现介绍

Host 侧把整个张量展平后按“每核至少 4KB、512 元素对齐”做多核切分，再按 256B 对齐的 `ubFactor` 分块，设 `BlockDim` 并按 dtype 选 tilingKey（fp16 走 mode 0、fp32 走 mode 1）；Kernel 侧双缓冲流水，每轮 `CopyIn` 搬一块进 UB、`AscendC::Maxs(y, x, 0, n)` 做 `max(x,0)`、再 `CopyOut` 回 GM，长度 32B 对齐时走连续 `DataCopy`，仅尾块用 `DataCopyPad`。
