# addcmul

提交团队: 广州市技师学院
提交者: jaysonzhao


## 算子实现介绍

8核并行，blockFactor按32B元素倍数向上对齐保证每核GM起始地址对齐；核内ubFactor=2048分段，三输入DataCopyPad双缓冲流水（VECIN×3+VECOUT×1），尾块按真实字节数搬运不越界；half路径升float计算、单次舍入回half对齐float64参考语义；Muls→Add转移间显式插入PipeBarrier&lt;PIPE_V&gt;同步屏障，修复cce-auto-sync编译器pair-wise依赖盲区的漏插同步问题（0.49%误差根因）。判题2/2 Pass，输出错误占比0.00%。
