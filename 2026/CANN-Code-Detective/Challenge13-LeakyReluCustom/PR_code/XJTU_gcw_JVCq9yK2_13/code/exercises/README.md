# exercises

提交团队: 西安交通大学
提交者: gcw_JVCq9yK2

## 算子介绍：LeakyReLU 自定义算子 (Ascend C)

本项目实现了基于华为昇腾 Ascend C 架构的高性能自定义算子 `LeakyReLU`。

### 1. 数学原理
LeakyReLU 激活函数的数学表达式如下：

$$y = \begin{cases} x, & \text{if } x \ge 0 \\ \alpha x, & \text{if } x < 0 \end{cases} = \max(x, 0) + \alpha \cdot \min(x, 0)$$

其中 $\alpha$（`negative_slope`）为负半轴斜率参数。

### 2. 实现方案
- **Host 侧 (op_host)**：
  - 在 `leakyrelu_tiling.cpp` 中解析输入张量形状与属性 `negative_slope`。
  - 计算总数据量 `totalLength`、设置单核切分块数 `tileNum`，并将属性值 `negativeSlope` 填入 `LeakyreluTilingData` 结构体，下发至 Kernel 侧。
  - 设置多核并发（`BlockDim = 8`）。
- **Kernel 侧 (op_kernel)**：
  - 采用 Ascend C 矢量编程范式，利用双缓冲（Double Buffering）流水线机制（CopyIn -> Compute -> CopyOut）。
  - 使用临时缓冲区 `zeroBuf` 与 `negBuf`，通过 `Duplicate`, `Max`, `Min`, `Mul`, `Add` 矢量指令实现复合激活运算。
  - 支持多核独立寻址与分块处理，兼顾计算吞吐量与 UB 空间利用率。
- **测试验证 (tests)**：
  - 包含完整的 Kernel UT 单测与 Host 侧 Tiling 验证。
