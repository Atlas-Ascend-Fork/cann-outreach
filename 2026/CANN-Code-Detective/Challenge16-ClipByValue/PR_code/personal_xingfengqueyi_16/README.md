# Challenge16 · ClipByValue 算子实现（xingfengqueyi，个人开发者）

## 功能

逐元素数值裁剪 `y = max(min(x, clip_value_max), clip_value_min)`。x / clip_value_min / clip_value_max 三输入同 dtype（fp32 / fp16）、同形状 `(8, 2048)`，ND 格式；输出 y 与输入同 dtype 同形状。

## 实现要点

1. **输出 Tensor 复用为中间结果**：先 `Min(y, x, clip_value_max)` 做上界裁剪，再 `Max(y, y, clip_value_min)` 原地做下界裁剪——全程无临时 Tensor / TBuf，UB 预算仅为 4 条队列 × `BUFFER_NUM` × sizeof(T)，单核可承载更大 tile。
2. **三输入队列编排**：三条 `TQue<VECIN>`（x / clip_value_min / clip_value_max）+ 一条 `TQue<VECOUT>`（y），`BUFFER_NUM = 2` 双缓冲；CopyIn 三次 `AllocTensor / DataCopyPad / EnQue`，Compute 按序 DeQue 并 FreeTensor。
3. **Tiling**：dtype → tilingKey（fp16/bf16 → MODE_0，float → MODE_1）；totalNum 逐维相乘；`blockFactor = ceil(totalNum / coreNum)` 多核切分；ubFactor 按 4 条队列 × 双缓冲均分 UB 并做 32 元素对齐；workspace = 0。
4. **多核与尾块收敛**：GM 起始地址按 `GetBlockIdx() * blockFactor`，末核按剩余元素数收敛；UB 内按 `ubLength` 推进，末块按剩余收敛，保证尾部数据不丢失。
5. **裁剪次序与 torch.clamp 一致**：先上界后下界；`clip_value_min > clip_value_max` 时结果收敛为 clip_value_min，不产生未定义值。

## 验证

- CANNJudge 判题机 Challenge16-ClipByValue：**PASS**（fp32 / fp16 两测试点 precision_ratio = 1）
- 本地 A2（Ascend 910B3，CANN 9.0.0，aarch64）：
  - `bash build.sh` 编译打包通过；
  - `bash build.sh -u`：op_host tiling UT 4 项 PASSED + kernel CPU 仿真 UT PASSED + 精度比对 `mismatched=0/16384`；
  - `bash build.sh -e`：安装算子包后 aclnn 示例真机 NPU 运行 `PASS: y.bin, mismatched=0/16384`。

## 交付内容

`code/exercises/` 为开源仓规范化算子包（op_host / op_kernel / examples / samples / tests）。
