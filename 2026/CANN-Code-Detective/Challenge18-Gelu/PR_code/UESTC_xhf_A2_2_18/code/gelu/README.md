# gelu

提交团队: 电子科技大学
提交者: xhf_A2_2


## 算子实现介绍

实现 tanh 近似 Gelu。Tiling 按 32B 对齐划分多核任务并根据 UB 容量选取分块；FP16 先转换为 FP32 计算多项式及 tanh，再转回原类型；通过双缓冲队列和尾块 DataCopyPad 安全搬运。CANNJudge FP32、FP16 两个验证点均 Pass，输出错误占比 0.00%。
