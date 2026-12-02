# 代码侦探 Challenge 11 · Sqrt 算子（Ascend C）

- 参赛账号：ududhbsbj
- 提交邮箱：zzt123456756@qq.com
- 目标硬件：Ascend 910B（ascend910b）
- 数据类型：FP32 / FP16，ND 格式，shape (8, 2048)，约束 x[i] ≥ 0

## 实现说明

基于官方 `Template` 工程结构补全 Sqrt 逐元素平方根算子：

- `op_host/sqrt_tiling.cpp`：获取输入 dtype → 读取平台 UB 大小与 AIV 核数 →
  按 32 字节对齐计算 `blockFactor`（多核切分）、`ubFactor`（UB 双缓冲容量）、
  `usedCoreNum`（SetBlockDim）→ 按 dtype 选择 tilingKey。
- `op_host/sqrt_def.cpp` / `sqrt_infershape.cpp`：算子注册（1 输入 1 输出，FP32/FP16）与形状推导。
- `op_kernel/sqrt.h` / `sqrt.cpp`：`CopyIn → Compute → CopyOut` 三段式流水，
  `TPipe`/`TQue` 双缓冲队列管理，核心计算 `AscendC::Sqrt` 逐元素求 √x。
- `tests/ut`、`examples`：单元测试与 aclnn 调用示例。

算子满足 y[i] = √x[i]，多核按 GetBlockIdx 切分 GM 地址，UB 循环搬运，Double Buffer 覆盖搬运延迟。
