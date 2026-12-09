# addcmul

提交团队: 吉林大学
提交者: LiangYu


## 算子实现介绍

三个输入张量按核分块读入，使用 Tiling 传入的 value 计算 input + value × x1 × x2。半精度输入使用单精度中间值，最后转换回输入类型。两个评测点均通过。
