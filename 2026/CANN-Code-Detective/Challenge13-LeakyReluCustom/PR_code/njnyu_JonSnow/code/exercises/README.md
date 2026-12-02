# exercises

提交团队: 南京农业大学
提交者: JonSnow


## 算子实现介绍

## 功能
实现 `y = max(x, 0) + negative_slope * min(x, 0)`，支持 float / half / bf16，属性 `negative_slope` 默认 0.01。

## 属性链路
1. **op_def**（`leakyrelu_def.cpp`）：`.Attr("negative_slope").Float()` 注册属性；
2. **Tiling**（`leakyrelu_tiling.cpp`）：`GetAttrs()-&gt;GetAttrPointer&lt;float&gt;(0)` 读取，写入 `LeakyreluTilingData.negativeSlope`；
3. **Kernel**（`leakyrelu.h`）：`Init()` 从 tilingData 取出保存，Compute 使用。

## Tiling 设计（性能关键）
- 从 `PlatformAscendC` 获取 `GetCoreNumAiv()` 与 UB 大小；
- 切分粒度按 **512B 对齐**（`alignBlk = 512/typeSize`），保证每核 GM 起始地址和搬运长度 DMA 友好；
- **自适应核数收敛**：`totalNum &lt; coreNum * 2048` 时减少核数，保证每核至少 8KB 数据 —— 这是从 62 分提到约 98 分的关键改动（小数据下 40+ 核每核仅 1KB 出头，DMA 固定延迟主导耗时）；大数据仍跑满核；
- UB 按 4 份划分（输入双缓冲 + 输出双缓冲），`ubFactor = min(UB上限, blockFactor)`；
- dtype 映射 tilingKey：fp16/bf16 → `SCH_MODE_0`，fp32 → `SCH_MODE_1`。

## Kernel 设计
- 类模板 `Leakyrelu&lt;T&gt;`，按 `GetBlockIdx()` 均分 GM；
- `CopyIn`：32B 对齐走 `DataCopy` 快通道，仅尾块用 `DataCopyPad`；
- `Compute`：`AscendC::LeakyRelu(dst, src, slope, count)` **原生单指令**（实验证明比 `Muls + Max` 两条指令快约 30%）；
- `Process`：UB 循环 + 尾块处理，越界核直接返回。

## 最终结果
- 测试点1：**5.79μs**（最优 5.60μs）
- 测试点2：**5.46μs**（达到最优 5.46μs）
- Pass 2/2
