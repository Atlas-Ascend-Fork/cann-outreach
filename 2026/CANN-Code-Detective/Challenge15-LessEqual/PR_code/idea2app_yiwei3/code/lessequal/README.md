# lessequal

提交团队: 成都码酱信息科技有限公司
提交者: yiwei3


## 算子实现介绍

### LessEqual 算子实现介绍

#### 1. 整体架构与数据类型支持

本算子基于 Ascend C 实现逐元素比较运算 $y = (x_1 \le x_2)$，输出为 `bool`（底层按 `uint8_t` 存储）。

* **Host 侧（`op_host`）**：完成算子注册、Shape 推导与 Tiling 切分，根据输入数据类型通过 `tilingKey` 分发至 `half`（fp16）和 `float`（fp32）两个模板实例。
* **Kernel 侧（`op_kernel`）**：采用经典的 `CopyIn -&gt; Compute -&gt; CopyOut` 三段式流水线结构，并显式声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 以纯 Vector 模式运行。

#### 2. 核心计算逻辑

针对输入浮点型、输出布尔型的异构类型特点，在 UB 内通过以下向量指令链完成计算（计算长度按 128 元素对齐以满足向量指令要求）：

1. **`Compare`（`CMPMODE::LE`）**：对 `x1` 和 `x2` 执行逐元素小于等于比较，生成比特掩码 `maskLocal`。
2. **`Select`（`VSEL_TENSOR_TENSOR_MODE`）**：根据 `maskLocal` 从预填充的 `1.0` / `0.0`（`half` 类型）张量中选择结果。
3. **`Cast`（`RoundMode::CAST_NONE`）**：将 `half` 结果转换为 `uint8_t` 写入输出队列并搬出至 GM。

#### 3. 关键性能优化

针对 910B 硬件特性与小 Shape 场景下的微秒级开销瓶颈，进行了以下针对性优化：

* **核数收敛与负载均衡**：将最大启用核数限制为 **4 核**（并按 128 元素对齐切分），避免拉起全部 Vector 核带来的调度、I-Cache 加载及同步头开销，同时提升单核 DMA 搬运粒度。
* **纯 Vector 调度**：通过 `KERNEL_TYPE_AIV_ONLY` 消除混合模式下的额外核启动开销。
* **单缓冲与输入队列合并**：采用 `BUFFER_NUM = 1` 提升单次 UB 利用率、降低队列维护开销；将 `x1`、`x2` 合并至同一个 `inputQueueX`（连续分配 `2 * ubLength_` 空间），减少一半的核内硬件同步（`SetFlag`/`WaitFlag`）。
* **搬运与填充并行**：将 `trueBuf`（1.0）与 `falseBuf`（0.0）的 `Duplicate` 填充从 `Init()` 移至首次 `CopyIn` 发射之后、`Compute` 之前，利用 MTE2 搬运间隙并行执行 Vector 填充，隐藏常量初始化延迟。

#### 4. 验证结果

* **精度**：所有测试点输出错误占比均为 `0.00%`，全部 Pass。
* **性能**：相比初始全核版本（`9.18μs` / `10.88μs`），最终版本耗时优化至 **`4.66μs` / `4.47μs**`，性能提升超过 50%。
