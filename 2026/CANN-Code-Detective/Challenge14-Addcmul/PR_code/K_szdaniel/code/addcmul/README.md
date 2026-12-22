# addcmul

提交团队: 个人
提交者: szdaniel


## 算子实现介绍

基于 Ascend C 实现 Addcmul；依据核数与输入长度分块，使用 256 元素 tile，float16 使用 float32 中间计算。
