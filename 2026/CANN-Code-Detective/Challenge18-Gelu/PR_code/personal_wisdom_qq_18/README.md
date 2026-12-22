# Challenge18 · Gelu 算子实现（wisdom_qq，个人开发者）

## 功能

Gelu 激活（tanh 近似）：`y = 0.5 · x · (1 + tanh(sqrt(2/pi) · (x + 0.044715 · x³)))`。x 单输入，fp32 / fp16，形状 `(8, 2048)`，ND 格式；输出 y 与输入同 dtype 同形状。

## 差异化技术路线

1. **标量指令替代常量向量广播（差异化）**：多项式常量 0.044715 / sqrt(2/pi) / 1 / 0.5 全部经 `Muls/Adds` 标量指令注入，无需 Duplicate 常量向量，比"常量向量在一块临时 Tensor 上依次复用"少一类缓冲，全链路仅 9 条指令（官方提示的常量向量路线约 12 条）。
2. **两块 TBuf<VECCALC> 交替复用**：tbA 做多项式累加器（x³ → 加权 → +x → 缩放），tbB 承接 Tanh 结果（dst≠src，规避一元 API 原地别名的不确定语义）；Tanh 结果 Adds +1 后与 x 相乘，最后 Muls 0.5 直写 y 的 VECOUT 缓冲。
3. **大 tile 窗口切分（差异化）**：单核目标 32768 元素（更大 tile 减少 kernel 侧循环与队列调度开销），窗口与 tile 按 512 元素粒度对齐；核数按平台 AIV 数动态收敛，末核窗口按 totalNum 钳位。
4. **搬运策略**：对齐段 DataCopy 快路径；尾段 DataCopyPad 只搬运 `cnt*sizeof(T)` 有效字节，不越界读写相邻张量。
5. **模板选择**：tilingKey 按 dtype 选择 half / float 模板实例（`ASCENDC_TPL_SEL_PARAM`），workspace 为 0。

## 验证

cannjudge Challenge18-GeluCustom 判题机 **PASS**（submissionId 见讨论帖评论）：fp32 / fp16 precision_ratio = 1。

## 交付内容

`code/exercises/` 为开源仓规范化算子包（op_host / op_kernel / examples / samples / tests）。
