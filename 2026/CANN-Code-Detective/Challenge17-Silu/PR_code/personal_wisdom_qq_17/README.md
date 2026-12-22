# Challenge17 · Silu 算子实现（wisdom_qq，个人开发者）

## 功能

SiLU 激活：`y = x · sigmoid(x)`。x 单输入，fp32 / fp16，形状 `(8, 2048)`，ND 格式；输出 y 与输入同 dtype 同形状。

## 差异化技术路线

1. **输出 Tensor 复用为中间结果**：先 `Sigmoid(y, x)` 直接把激活结果落在 y 的 VECOUT 缓冲上，再 `Mul(y, y, x)` 原地加权——dst 与第一源操作数同块 LocalTensor（与第 16 期 PASS 的原地 Max 同款别名模式），全程无临时 Tensor / TBuf，UB 预算仅 2 条队列 × BUFFER_NUM × sizeof(T)（fp32 16B/元素、fp16 8B/元素），单核可承载更大的 tile。
2. **指令链最短**：Sigmoid（1 条）+ Mul（1 条），每元素仅两次向量访存；单输入结构下无第二、第三输入队列的搬运开销。
3. **大 tile 窗口切分（差异化）**：单核目标 32768 元素（更大 tile 减少 kernel 侧循环与队列调度开销），窗口与 tile 按 512 元素粒度对齐；核数按平台 AIV 数动态收敛，末核窗口按 totalNum 钳位。
4. **搬运策略**：对齐段 DataCopy 快路径；尾段 DataCopyPad 只搬运 `cnt*sizeof(T)` 有效字节，不越界读写相邻张量。
5. **模板选择**：tilingKey 按 dtype 选择 half / float 模板实例（`ASCENDC_TPL_SEL_PARAM`），workspace 为 0。

## 验证

cannjudge Challenge17-SiluCustom 判题机 **PASS**（submissionId 见讨论帖评论）：fp32 / fp16 precision_ratio = 1。

## 交付内容

`code/exercises/` 为开源仓规范化算子包（op_host / op_kernel / examples / samples / tests）。
