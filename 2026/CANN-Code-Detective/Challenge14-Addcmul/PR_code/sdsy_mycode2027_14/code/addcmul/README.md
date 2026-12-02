# addcmul

提交团队: 山东商业职业技术大学
提交者: 徐若菡


## 算子实现介绍

三输入组合计算算子 y = input + value * x1 * x2 的 Ascend C 实现。
Tiling 策略：按 dtype 选择 tilingKey（fp32/fp16），核间按 32B（BLOCK_SIZE）对齐切分 blockFactor，核内按 UB 可用字节与四路队列的缓冲区开销折算 ubFactor；数据量较小时按 MIN_SPLIT_THRESHOLD 收敛用核数，避免小 shape 下的启动开销。
Kernel 策略：input/x1/x2 三条 VECIN 队列 + 一条 VECOUT 队列做双缓冲流水，A2、B2 两块临时 UB 上依次执行 Mul(x1,x2)、Duplicate(value)、Mul、Add，等价于 input + value*x1*x2；fp16 分支先 Cast 到 fp32 再计算、最后 CAST_RINT 回 half 以控制精度误差；尾块使用 DataCopyPad 防止越界访问。
