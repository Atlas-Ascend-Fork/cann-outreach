# Gelu 算子（GXSD）

本目录为代码侦探 Challenge18 Gelu 的提交代码，只包含 `op_host` 与 `op_kernel` 两部分可修改文件。

## 实现要点

### Tiling（`op_host/gelu_tiling.cpp`）

- 读取平台信息（AIV 核数、UB 大小）、workspace 大小与输入 dtype，将 shape 各维相乘得到元素总数；
- 按核均分元素并做 32B 对齐；小 shape 时减少启动核数，保证每核负载不低于阈值；
- 由 UB 预算反推单次搬运的元素数，并夹到 `blockFactor`，使每核只处理一个 tile；
- 通过 `ASCENDC_TPL_SEL` 声明模板参数，由 tilingKey 选择 half / float 两套模板实例。

### Kernel（`op_kernel/gelu.h`、`op_kernel/gelu.cpp`）

- `TPipe` + `TQue` 组织 `CopyIn → Compute → CopyOut` 三段式流水，`BUFFER_NUM = 2` 实现双缓冲；
- 两块 `TBuf<VECCALC>` 作为中间量缓存，按 tile 交替使用；
- 多核按 `GetBlockIdx()` 计算本核 GM 起始偏移与本核元素数；
- tanh 近似公式等价改写为 `y = x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 * x^3))`，负半轴直接乘 `exp(s)`，避免 `1 + tanh` 的数值相消；
- fp16 输入先 Cast 到 fp32 参与计算，最后一次舍入回 half。

## 平台验证

已在 CANNJudge 平台完成提交并通过验证（状态 PASS）。
