# exercises

提交团队: 湖北大学
提交者: gcw_H7sZe82x


## 算子实现介绍

功能：`y[i] = max(x, 0) + negative_slope * min(x, 0)`，支持 float32 / float16，属性 `negative_slope` 默认 0.01。

Tiling（`op_host/leakyrelu_tiling.cpp`）

分核、对齐、UB 分片公式与 Abs 完全一致；额外通过 `context-&gt;GetAttrs()-&gt;GetAttrPointer&lt;float&gt;(0)` 读取 `negative_slope`，写入 TilingData 的 `negativeSlope` 字段下发到 kernel（属性缺失时取 0.01）。

TilingData（`op_kernel/leakyrelu_tiling_data.h`）

在原有三个字段后新增 `float negativeSlope = 0.01f;`，作为 host 与 kernel 之间传递运行时属性。

Kernel（`op_kernel/leakyrelu.h`）

- `Init`：除偏移/长度/队列初始化外，把 `negativeSlope` 转为模板类型 `T` 存入 `scalarValue_`；
- `Process`：与 Abs 相同的分片流水；
- `Compute`：调用 AscendC `LeakyRelu(dst, src, scalar, count)`，一条向量指令完成 `x &lt; 0 ? slope*x : x`。

关键点：属性在 host 侧读取并以 TilingData 下发（不能由 kernel 直接读属性）、scalar 需转成输入 dtype、float16 下斜率按 half 精度参与计算、同样使用 `DataCopyPad` 处理非对齐尾块。
