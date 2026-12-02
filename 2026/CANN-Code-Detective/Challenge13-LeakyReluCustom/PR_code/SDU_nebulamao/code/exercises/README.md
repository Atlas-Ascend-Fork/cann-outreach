# exercises

提交团队: 上海杉达学院
提交者: nebulamiao


## 算子实现介绍

y = max(x,0) + slope*min(x,0)：Relu/Mins 精确、仅 Muls 一次舍入，避免相近数相减的抵消误差（fp16 尤为明显）；negative_slope 属性由 Tiling 读入 tilingData 下发 kernel；DataCopyPad 处理尾块，双缓冲。
