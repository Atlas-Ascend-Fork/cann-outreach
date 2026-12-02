# addcmul

提交团队: 湖北大学
提交者: gcw_H7sZe82x


## 算子实现介绍

实现 `y = input + value * x1 * x2`，支持 fp32/fp16。

Host tiling 按 32B 对齐切块，并按工作量分核：`核数=min(AIV核数, ceil(N/2048))`，`ubFactor≤4096`；`value` 经 tiling data 下发；按 dtype 选 tilingKey（0=fp16，1=fp32）。

Kernel 将三路输入合并到一个 VECIN 队列、输出一个 VECOUT 队列，双缓冲流水；对齐块用 `DataCopy`、尾块用 `DataCopyPad`。FP32 为 `Mul→Muls→Add`；FP16 先升 float 计算，再 `CAST_RINT` 回 half 以保证精度。

实测 16K fp32 由 4.20µs 降至 2.30µs（8 核）、fp16 2.32µs；1M fp32 7.5µs（40 核）。真机样例 PASS，多 shape 与尾块均 `bad=0`，FP16 仅临界值 1 ulp 差异。

改动文件：`addcmul_tiling.cpp`、`addcmul_tiling_data.h`、`addcmul.h`。
