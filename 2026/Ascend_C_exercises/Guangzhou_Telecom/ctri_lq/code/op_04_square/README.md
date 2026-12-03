# op_04_square

提交团队: 电信研究院
提交者: gcw_97TbTvGV


## 算子实现介绍

Square 算子逐元素计算 y=x*x，支持 fp16/fp32；tiling 多核与 UB 分块，kernel 用 Mul 同址连乘实现。
