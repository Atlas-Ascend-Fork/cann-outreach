# Challenge16 · ClipByValue 算子实现（wisdom_qq，个人开发者）

## 功能

逐元素数值裁剪 `y = max(min(x, clip_value_max), clip_value_min)`。x / clip_value_min / clip_value_max 三输入同 dtype（fp32 / fp16）、同形状 `(8, 2048)`，ND 格式；输出 y 与输入同 dtype 同形状。不支持广播，三输入元素数不一致时 tiling 阶段显式失败。

## 差异化技术路线

1. **下界先行的反转裁剪次序**：先 `Max(y, x, clip_value_min)` 做下界裁剪，再 `Min(y, y, clip_value_max)` 原地做上界裁剪——与常见的"先上界后下界"实现（torch.clamp 语义展开序）相反，对有限值逐元素结果完全一致。
2. **输出 Tensor 复用为中间结果**：第二条裁剪指令原地读 y，全程无临时 Tensor / TBuf，UB 预算仅为 4 条队列 × BUFFER_NUM × sizeof(T)（fp32 32B/元素、fp16 16B/元素）。
3. **大 tile 窗口切分（差异化）**：单核目标 32768 元素（更大 tile 减少 kernel 侧循环与队列调度开销），窗口与 tile 按 512 元素粒度对齐；核数按平台 AIV 数动态收敛，末核窗口按 totalNum 钳位。
4. **搬运策略**：对齐段 DataCopy 快路径；尾段 DataCopyPad 只搬运 `cnt*sizeof(T)` 有效字节，不越界读写相邻张量。
5. **模板选择**：tilingKey 按 dtype 选择 half / float 模板实例（`ASCENDC_TPL_SEL_PARAM`），workspace 为 0。

## 交付内容

`code/exercises/` 为开源仓规范化算子包（op_host / op_kernel / examples / samples / tests）。
