# exercises

提交团队: 吉林大学
提交者: LiangYu


## 算子实现介绍

从 Tiling 读取 negative_slope 并分块下发，在核内执行逐元素 LeakyReLU。半精度输入先提升至 float32 计算，最后转换回输入类型。两个评测点均通过。
