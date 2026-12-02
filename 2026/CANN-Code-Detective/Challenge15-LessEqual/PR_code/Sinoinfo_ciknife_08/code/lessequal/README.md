# lessequal

提交团队: 赛诺信致软件(北京)技术有限公司
提交者: ciknife


## 算子实现介绍

基于 Ascend C 实现 `y[i] = (x1[i] &lt;= x2[i]) ? 1 : 0`，目标平台 Ascend 910B；输入 float32/float16、ND 格式，**输出 bool（1 字节/元素）**——系列首个输出类型与输入不同的算子。CANNJudge 验证集通过。

**修改文件（2 个）**：`op_host/less_equal_tiling.cpp`（Tiling）、`op_kernel/less_equal.h`（Kernel）；tests 及其余模板文件未改动。

**Tiling**：totalNum 为 shape 逐维乘积；UB 预算按真实占用建模——4 个输入 buffer（两路 VECIN 各双缓冲）× typeSize + 2 个输出 buffer × 1B + 1 个 half 中转 buffer × 2B，并按 256B 对齐放大后做收缩校验，另封顶单指令 255 次 repeat；核数 = min(硬件核数, ⌈totalNum/1024⌉) 防小数据过度切分；blockFactor 按 32B 对齐保证核间不共享数据块；fp16→mode0(half)、fp32→mode1(float) 分发。

**Kernel**：双输入队列 + int8 输出队列 + `TBuf&lt;VECCALC&gt;` 中转缓冲；CopyIn 两路 `DataCopy` 按 32B 整块搬运、尾部向上取整；Compute 按题目要求用 **Compare + Select + Duplicate** 数据通路：`Compare(LE)` 生成 int8 掩码 → `Duplicate(1)` 复用 x1 缓冲构造真值 → `Select(VSEL_TENSOR_SCALAR_MODE)` 按掩码取 1/0 → `Cast` 落到 1 字节输出；双缓冲三段流水，尾核/空核安全保护。

**关键工程点（真机限制规避）**：
1. `Cast` 无 float→uint8 重载，按官方 less 算子链路 `float→half→int8`（fp16 直接 `half→int8`），中转用 TBuf；
2. `Compare/Select` 的 count 须 256B 对齐，buffer 分配与 UB 预算均按对齐后尺寸计算，避免越界；
3. 对齐放大产生的尾部元素先用 `Duplicate(0)` 填确定值再参与比较，防止未初始化数据污染掩码；
4. 输出载体用 `int8_t`（0/1 比特位与 bool 一致），满足验证集 rtol=atol=0 的精确比对。

**验证**：CANNJudge 验证集 PASS；本地 ASan 功能仿真 12 组（judge 形状、2M 大 shape、非对齐尾块、相等/±0 边界、单元素）全部零失配。
