# lessequal

提交团队: 个人开发者
提交者: weixin_48190404


## 算子实现介绍

LessEqual 算子逐元素判断 x1 是否小于等于 x2，输出 bool 张量；基于 Ascend C，用 Compare 位掩码与 Select 选出 0/1，再转为 uint8 写出，支持 float32 和 float16 输入。
