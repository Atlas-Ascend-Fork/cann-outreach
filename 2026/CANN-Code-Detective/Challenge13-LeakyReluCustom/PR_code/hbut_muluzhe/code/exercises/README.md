# exercises

提交团队: 湖北工业大学
提交者: muluzhe


## 算子实现介绍

Tiling 设计

- `totalNum = Π shape`（rank 0 按 1 处理）。
- 分核：每核至少 1024 元素，`usedCoreNum = min(coreNumAiv, ceil(totalNum / 1024))`，`blockFactor = ceil(totalNum / usedCoreNum)`。
- 切块：`ubFactor = FloorAlign(ubSize / bytesPerElem, 16)`；half 路径 20 B/元素（in/out 双缓冲 + 3 份 float 临时），float 路径 24 B/元素（in/out 双缓冲 + 2 份 float 临时）。
- 属性读取：`context-&gt;GetAttrs()-&gt;GetAttrPointer&lt;float&gt;(0)` → 写入 `tiling-&gt;negativeSlope`。
- tilingKey 按 dtype 选择：FP16→0（half kernel），FP32→1（float kernel）。

Kernel 流程

1. `Init`：由 `blockIdx * blockFactor` 计算本核起点与长度，`SetGlobalBuffer` 按**元素**偏移挂接 GM；按 `ubFactor` 申请 UB 队列与 VECCALC 临时张量，`BUFFER_NUM = 2`。
2. `CopyIn`：`DataCopyPad` 搬入一个 tile，天然支持非 32 B 对齐尾块。
3. `Compute`：
   - float：`Duplicate(0)` → `Max(x,0)`、`Min(x,0)` → `Muls(α)` → `Add`。
   - half：先 `Cast` 到 float，同式计算后用 `CAST_RINT` 写回 half，避免半精度累加误差。
4. `CopyOut`：`DataCopyPad` 写回 GM。
5. `Process`：按 tile 循环，队列 EnQue/DeQue 自动同步，实现搬运与计算重叠。
