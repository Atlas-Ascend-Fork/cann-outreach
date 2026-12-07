# logaddexp

提交团队: 神州鲲泰
提交者: Jessewtu


## 算子实现介绍

数值稳定公式 │ m=max(x,y); z=m+ln(1+exp(-|x-y|))，仅对 ≤0 取 exp，float32 不溢出（等价 logaddexp）
kernel 结构  │ TPipe + 3 个 TQue（双缓冲），DataCopyPad 处理非对齐尾块，按 GetBlockIdx()*blockFactor 分核        精度         │ float 原地向量链；half 分支 Cast→float 计算→CAST_RINT 回写（保证模板可编译）                    tiling       │ blockFactor=CeilAlign(CeilDiv(N,core),32B对齐)；ubFactor=FloorAlign(0.9*UB/24B,对齐)；空张量防除零
