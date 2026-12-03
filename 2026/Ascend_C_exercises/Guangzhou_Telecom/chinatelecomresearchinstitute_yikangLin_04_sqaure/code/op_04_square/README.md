# op_04_square

提交团队: 中国电信研究院
提交者: yikangLin


## 算子实现介绍

Square 是 elementwise 算子：tiling 按 32B 对齐把数据均分给各核（`blockFactor`），并在 UB 预算内取最大 `ubFactor`；kernel 侧双缓冲流水，每块 GM→UB 搬入后直接 `Mul(yLocal, xLocal, xLocal, count)` 同址连乘 `y=x*x` 再搬出，源操作数不额外申请 buffer，非对齐尾块走 `DataCopyPad`。
