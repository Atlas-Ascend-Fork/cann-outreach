# addcmul

提交团队: 武汉贞坤电子有限公司
提交者: TangYunCheng


## 算子实现介绍

Addcmul 算子基于 Ascend C 实现：host 侧按 32B 对齐切分总元素与 UB 块，将 value 属性随 tiling 下发并选 dtype 对应 tilingKey；kernel 侧三路输入独立队列双缓冲，流水执行 Mul、Muls、Add 得到 y = input + value·x1·x2
