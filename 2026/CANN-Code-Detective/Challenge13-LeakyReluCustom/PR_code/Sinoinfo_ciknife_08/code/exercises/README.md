# exercises

提交团队: 赛诺信致软件(北京)技术有限公司
提交者: ciknife


## 算子实现介绍

# Challenge13-LeakyReluCustom：LeakyReLU 算子实现

基于 Ascend C 实现 `y = max(x, 0) + negative_slope * min(x, 0)`，目标平台 Ascend 910B，支持 float32/float16、ND 格式、任意 shape。

**修改文件（3 个）**：`op_kernel/leakyrelu_tiling_data.h`（新增 negativeSlope 字段）、`op_host/leakyrelu_tiling.cpp`（Tiling + 属性读取）、`op_kernel/leakyrelu.h`（Kernel）。

**属性链路**：op_def 注册 `negative_slope` → Tiling 经 `GetAttrs()-&gt;GetAttrPointer&lt;float&gt;(0)` 读取 → 写入 tilingData → kernel 使用。

**Tiling**：ubFactor 按 UB 容量取满（输入/输出双缓冲共 4 buffer），并封顶 255 次 repeat；核数 = min(硬件核数, ⌈totalNum/1024⌉) 防小数据过度切分；blockFactor 按 32 字节对齐，保证核间不共享数据块；小数据单循环完成。

**Kernel**：双缓冲三段流水（CopyIn→Compute→CopyOut，MTE2/Vector/MTE3 并行）；DataCopy 按 32B 整块拷贝、尾部向上取整；计算用向量化组合 `Maxs(y,x,0) → Mins(x,x,0) → Muls(x,x,slope) → Add(y,y,x)`，原地复用输入缓冲，无额外 UB 占用、无标量读写，舍入顺序与 golden 公式一致。

**精度**：fp32 与 golden 完全一致；fp16 最大相对误差 6.9e-4，低于社区 2^-10 阈值。本地 13 组功能模拟（slope=0.01/0.1/0、正负输入、大 shape、非对齐尾块、极小 shape）全部通过。
