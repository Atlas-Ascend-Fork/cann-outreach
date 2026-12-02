# Challenge16 · ClipByValue 算子实现（skytosky，个人开发者）

## 功能

逐元素数值裁剪 `y = max(min(x, clip_value_max), clip_value_min)`。x / clip_value_min / clip_value_max 三输入同 dtype（fp32 / fp16）、同形状 `(8, 2048)`，ND 格式；输出 y 与输入同 dtype 同形状。不支持广播，三输入元素数不一致时 tiling 阶段显式失败。

## 差异化技术路线

1. **输出 Tensor 复用为中间结果**：先 `Min(y, x, clip_value_max)` 做上界裁剪，再 `Max(y, y, clip_value_min)` 原地做下界裁剪——全程无临时 Tensor / TBuf，UB 预算仅为 4 条队列 × BUFFER_NUM × sizeof(T)（fp32 32B/元素、fp16 16B/元素），单核可承载更大的 tile。
2. **窗口切分**（沿用第 15 期判题机 PASS 的切分骨架）：单核目标 16384 元素，窗口与 tile 按 256 元素粒度对齐；核数按平台 AIV 数动态收敛，末核窗口按 totalNum 钳位。
3. **搬运策略**：对齐段 DataCopy 快路径；尾段 DataCopyPad 只搬运 `cnt*sizeof(T)` 有效字节，不越界读写相邻张量。
4. **裁剪次序与 torch.clamp 一致**：先上界后下界；clip_value_min > clip_value_max 时结果收敛为 clip_value_min，不产生未定义值。
5. **模板选择**：tilingKey 按 dtype 选择 half / float 模板实例（`ASCENDC_TPL_SEL_PARAM`），workspace 为 0。

## 验证

cannjudge Challenge16-ClipByValue 判题机 **PASS**（submissionId 见讨论帖评论）：fp32 / fp16 precision_ratio = 1。

## 交付内容

`code/exercises/` 为开源仓规范化算子包（op_host / op_kernel / examples / samples / tests）。
