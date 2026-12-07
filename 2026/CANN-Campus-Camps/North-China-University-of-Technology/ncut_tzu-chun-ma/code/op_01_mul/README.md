# op_01_mul

提交团队: 北方工业大学
提交者: Tzu-chun Ma


## 算子实现介绍

通过 Ascend C 核函数直调方式实现了固定规模 `kElementCount = 8 * 2048` 的逐元素乘法算子（`z = x * y`）：主机侧 `run_kernel` 按 `min(availableCoreNum, kTileCount)`（其中 `kTileLength = 1024`、`kTileCount = 16`）确定启动的 Vector 核数 `blockCount`，并根据 `info_x.tensors[0].dtype` 分派启动 `mul_custom&lt;half&gt;`（`dtype == 1`）或 `mul_custom&lt;float&gt;`；设备侧模板类 `KernelMul&lt;T&gt;` 在 `Init` 中绑定全局内存 `GlobalTensor` 并通过 `TPipe` 为输入队列 `xQueue`/`yQueue`（`VECIN`）和输出队列 `zQueue`（`VECOUT`）初始化深度为 1 的片上 UB 缓冲，随后在 `Process` 中以 `GetBlockIdx()` 为起点、`GetBlockNum()` 为步长进行网格跨步循环，对每个 1024 元素的分块依次完成 `DataCopy` 搬入、`AscendC::Mul` 矢量相乘与 `DataCopy` 写回，整体结构简洁但目前仅支持固定元素数量、单缓冲整块对齐搬运以及 `half`/`float` 两种数据类型。
