# clipbyvalue

提交团队: 吉林大学
提交者: LiangYu


## 算子实现介绍

基于 Ascend C 在 ascend910b 上实现 ClipByValue 算子（y = max(min(x, clip_value_max), clip_value_min)），支持 float16 与 float32、ND 格式：
- Tiling 策略（op_host/clip_by_value_tiling.cpp）：校验三输入与输出 dtype 及形状一致性（兼容标量与空张量），按 MIN_SPLIT_THRESHOLD=1024 与向量对齐粒度（fp16 按 128、fp32 按 64）计算分核数与 blockFactor；按 3 路 VECIN + 1 路 VECOUT 共 8 份双缓冲 UB 预算计算 ubFactor，并按 dtype 选择 schMode 模板参数。
- Kernel 实现（op_kernel/clip_by_value.h）：使用 3 条 VECIN 队列（x、clip_value_min、clip_value_max）与 1 条 VECOUT 队列（y）组成 BUFFER_NUM=2 双缓冲流水线；Compute 内先执行 AscendC::Min(yLocal, xLocal, maxLocal) 再原地执行 AscendC::Max(yLocal, yLocal, minLocal)，复用输出 Tensor 作为中间结果无需额外 TBuf；32B 对齐块使用 DataCopy，非对齐尾块使用 DataCopyPad。
- 验证结果：CANNJudge 提交 1721064（2/2 测试点 Pass，输出误差占比均为 0.00%，耗时 6.65μs / 6.20μs）。
