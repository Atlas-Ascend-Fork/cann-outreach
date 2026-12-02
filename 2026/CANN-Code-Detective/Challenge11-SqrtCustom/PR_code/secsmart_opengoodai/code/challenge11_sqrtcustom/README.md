# challenge11_sqrtcustom

提交团队: 闪捷信息科技有限公司
提交者: opengoodai


## 算子实现介绍

Tiling策略：分级多核切分（实测totalNum&lt;32768用16核、否则20核最优），blockFactor按8元素对齐，尾核兜底；ubFactor按UB容量与队列深度计算并32元素对齐。
Kernel实现：三级流水（CopyIn(i+1)的MTE2与Compute/CopyOut(i)的VEC/MTE3并行），Compute单条CANN 9.1简单接口Sqrt(dst,src,count)完成逐元素开方；fp16/fp32经tilingKey分发；尾块用DataCopyPad。真机（Atlas A2, CANN 9.1.0）全量数值验证通过（fp32/fp16均0误差）。
