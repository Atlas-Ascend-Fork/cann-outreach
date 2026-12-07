# softmax

提交团队: 北京中关村学院
提交者: chenxiao_song@zju.edu.cn


## 算子实现介绍

本算子按标准 ACLNN 工程实现（op_host 负责 tiling、op_kernel 负责计算，非 kernel 直调）。Host 侧先把 dim 归一化为正索引，将输入视为 [outer, axis, inner]
  三维布局：inner==1 时按行切分到各 AIV 核并分块处理，inner&gt;1 时按 outer × ⌈inner/innerBlock⌉ 任务切核。Kernel 侧采用数值稳定的三遍法 softmax：第一遍求
  axis 方向最大值，第二遍求 exp(x−max) 的和，第三遍归一化并写回；末轴连续路径用 ReduceMax/ReduceSum 按 UB 分块归约，跨步路径按 inner 分块搬入后对每列做向量
  Max/Sub/Exp/Add/Div。全程 fp32 中间计算，最后按 tilingKey（0/1/2）Cast 回 fp16/fp32/bf16，UB 缓冲按块大小对齐分配。
