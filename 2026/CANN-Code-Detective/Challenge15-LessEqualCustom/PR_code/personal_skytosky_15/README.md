# Challenge15 · LessEqual 算子实现（skytosky，个人开发者）

## 功能

逐元素计算 `y = (x1 <= x2)`，输出 `bool`（1 字节/元素）。x1/x2 支持 fp32 / fp16，shape `(8, 2048)`，格式 ND；不支持广播，元素数不一致时 tiling 阶段显式失败。

## 差异化技术路线

与「输入原生精度比较 → half 域标量 Select → half→uint8」路线不同，本实现：

1. **统一 float 比较域**：fp16 输入先 `Cast(half→float, CAST_NONE)` 无损升精度，所有 dtype 在 fp32 域执行 `Compare(CMPMODE::LE)`，避免 fp16 比较的舍入差异。
2. **张量-张量 Select**：`Duplicate` 构造 one/zero 两个 float 常量张量，`Select(VSEL_TENSOR_TENSOR_MODE)` 依位掩码选取 1.0f / 0.0f。
3. **两级 Cast**：A2 的 Cast 不支持 float→uint8，故先 `float→half(CAST_NONE)` 再 `half→uint8(CAST_RINT)`。
4. **流水同步**：每个向量 API 后显式 `PipeBarrier<PIPE_V>()`；count 按 256 元素对齐；对齐段 DataCopy 快路径、尾段 DataCopyPad。
5. **切分策略**：单核目标 16384 元素，窗口及 tile 按 256 元素粒度对齐；tile 按 dtype 相关的 UB 预算折算（fp32 40B/元素、fp16 32B/元素，含裕量）。
6. **NaN 语义**：Compare 硬件语义与 `torch.less_equal` 一致（NaN 比较恒 false）。

## 验证

cannjudge Challenge15-LessEqualCustom 判题机 **PASS**（第 1 次提交通过，submissionId `6b06480f85ad43bbe0722fa6`）：

- fp32：6.16 ms，precision_ratio = 1
- fp16：6.24 ms，precision_ratio = 1

## 交付内容

`code/exercises/` 为开源仓规范化算子包（op_host / op_kernel / examples / samples / tests）。
