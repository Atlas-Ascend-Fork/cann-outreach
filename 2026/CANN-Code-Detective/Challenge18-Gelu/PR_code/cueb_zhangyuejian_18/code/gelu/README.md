# gelu

提交团队: 首都经济贸易大学密云分校
提交者: ZHANGYUEJIAN


## 算子实现介绍

用恒等式 1+tanh(u)=2/(1+exp(-2u)) 把 Gelu 化为 y=x/(1+exp(-2u))，并将系数并入 -2k(x+0.044715x^3)=x(a+b*x^2)，fp32 只需 7 条向量指令：Mul-&gt;Muls-&gt;Adds-&gt;Mul-&gt;Exp-&gt;Adds-&gt;Div；fp16 先 Cast 升 fp32 计算，最后 CAST_RINT 转回。16384 个元素按 4 核均分，每核 4096 个，单核一块放得下 UB：静态排布 x|y|3 块 fp32 工作区，硬事件同步，不走 TPipe/TQue。kernel 入口直接从 GM 读 tiling 字段，tilingKey 按 dtype 区分 fp16/fp32。CANNJudge 判题 fp32 4.587us、fp16 4.597us，两用例 PASS。
