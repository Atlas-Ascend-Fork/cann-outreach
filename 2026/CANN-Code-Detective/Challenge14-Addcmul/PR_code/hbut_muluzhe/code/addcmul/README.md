# addcmul

提交团队: 湖北工业大学
提交者: muluzhe


## 算子实现介绍

- **多核分核**：`blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), 32/sizeof(T))`，每核处理连续段。
- **UB 预算**：float32 = 4 队列×2 槽×4B = 32B/元素；float16 = 4 队列×2 槽×2B + 3 个 float32 work buffer×4B = 28B/元素。`ubFactor = FloorAlign(ubSize/bytesPerElem, alignElements)`。
- **双缓冲流水**：`BUFFER_NUM=2`，CopyIn→Compute→CopyOut 三级重叠。
- **对齐搬运**：对齐尾块用 `DataCopy`，非对齐用 `DataCopyPad`（`DataCopyExtParams` 按字节）。
- **float16 精度路径**：`Cast`(half→float32, CAST_NONE) → `Mul` → `Muls` → `Add` → `Cast`(float32→half, CAST_RINT)，用 float32 中间计算匹配 float64 参考实现。
- **tilingKey**：half=0 → `Addcmul&amp;lt;half&amp;gt;`；float=1 → `Addcmul&amp;lt;float&amp;gt;`。
