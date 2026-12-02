# addcmul

提交团队: 上海杉达学院
提交者: nebulamiao


## 算子实现介绍

y = input + value*x1*x2：Mul→Muls(value)→Add，value 属性经 Tiling 读入 tilingData 下发；三条 VECIN 队列按核切分，DataCopyPad 处理非对齐尾块，双缓冲。
