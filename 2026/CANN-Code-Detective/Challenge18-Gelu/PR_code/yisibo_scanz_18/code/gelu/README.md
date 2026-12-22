# gelu

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

基于 RunFixed2048 固定直线快路径实现 GELU(tanh) 算子：8 条向量指令（Mul/Muls/Add/Exp/Adds/Div），恒等变形 y=x/(1+exp(-1.5958*(x+0.044715*x^3)))；fp16 走 f32 中间量保精度；8核x2048 分核，VECIN/VECOUT 静态排布 + 8-burst DataCopyParams + 出口 MTE3_S。
