# clipbyvalue

提交团队: 湖北工业大学
提交者: muluzhe


## 算子实现介绍

ClipByValue 算子（`y = max(min(x, clip_value_max), clip_value_min)`，支持 float32/float16）在 `op_host/clip_by_value_tiling.cpp` 中按输入 shape 连乘得到 totalNum、以每核 4096 元素计算 blockFactor/blockDim（8×2048 时使用 4 个 AIV 核）并按 32B 对齐设置 ubFactor 与 dtype 对应的 tilingKey，在 `op_kernel/clip_by_value.h` 中使用单块 UB 缓冲并原地复用 x 作为输出，先搬入 x 与 clip_value_max 并置 MTE2_V 事件，使 clip_value_min 的搬运与首次 Min 计算重叠，再执行 Max 完成两次裁剪，32B 对齐时用 DataCopy、尾块用 DataCopyPad 保证任意 shape 正确，并对输入输出设置 L2 持久化提示；官方 16384 元素样例结果完全一致，多 shape（1～1049600、1D～4D、对齐与非对齐）float32/float16 回归通过，平台两个测试点均 Pass、precision_ratio=1，官方最好计时约 4.58μs/4.22μs。
