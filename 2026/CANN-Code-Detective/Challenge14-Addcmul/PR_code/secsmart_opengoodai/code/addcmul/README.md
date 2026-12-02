# addcmul

提交团队: 闪捷信息科技有限公司
提交者: opengoodai


## 算子实现介绍

Tiling策略：按元素总数分级多核切分，totalNum&lt;32768用16核、否则20核（实测小数据16核最优、大数据20核最优），blockFactor按8元素对齐，尾核兜底剩余元素；ubFactor按UB容量与队列深度计算并32元素对齐。
Kernel实现：三级流水（CopyIn(i+1)的MTE2与Compute/CopyOut(i)的VEC/MTE3并行），Compute为Mul/Mul/Add三指令完成y=input+value*x1*x2；fp16与fp32通过tilingKey分发两个模板实例；尾块不足32B用DataCopyPad。真机（Atlas A2, CANN 9.1.0）全量数值验证通过。
