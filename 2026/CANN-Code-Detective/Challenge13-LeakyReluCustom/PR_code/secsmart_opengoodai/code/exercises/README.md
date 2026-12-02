# exercises

提交团队: 闪捷信息科技有限公司
提交者: opengoodai


## 算子实现介绍

Tiling策略：实测小数据点多核反而慢，采用2核切分（每核blockFactor，尾核兜底），ubFactor按UB容量与队列深度计算并32元素对齐。
Kernel实现：三级流水（CopyIn(i+1)的MTE2与Compute/CopyOut(i)的VEC/MTE3并行）；Compute利用数学等价式 y=max(x, negative_slope*x)（slope∈(0,1)），以Mul+Max两条向量指令完成LeakyReLU，斜率张量启动时生成一次复用；fp16/fp32经tilingKey分发；尾块用DataCopyPad。真机（Atlas A2, CANN 9.1.0）全量数值验证通过。
