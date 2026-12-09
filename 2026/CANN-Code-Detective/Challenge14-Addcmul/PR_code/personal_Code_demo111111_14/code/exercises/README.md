# exercises

提交团队: 个人开发者
提交者: Code_demo111111


## 算子实现介绍

tiling 负责计算总元素数量、按 32B 对齐进行多核切分和 UB 切分，并把 value 属性写入 tiling；kernel 中 float32 直接执行 Mul→Muls→Add 计算，float16 先升为 float32 计算，再按 RINT 舍入回 float16；infershape 补充了广播形状推导。按你的要求，tests/、samples/ 完全未改动。由于本机没有 CANN，尚未编译；我用 numpy 复刻了 tiling 和 kernel 计算，覆盖验证结果正常。
