# exercises

提交团队: 个人
提交者: weixin_48384182


## 算子实现介绍

单核实现；UB 切分按 32B 对齐，totalLength 对齐到 BLOCK_SIZE 整数倍，尾块用 DataCopyPad 兜底；negative_slope 由 op_def 注册、Tiling 读取后经 tilingData 下发，kernel 以 Maxs/Mins/Muls/Add 组合实现 y=max(x,0)+α·min(x,0)，fp16 走 fp32 升精度计算后 RINT 回合。
