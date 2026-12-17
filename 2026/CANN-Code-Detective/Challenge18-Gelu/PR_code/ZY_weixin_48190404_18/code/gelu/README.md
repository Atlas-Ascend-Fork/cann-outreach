# gelu

提交团队: 个人开发者
提交者: weixin_48190404


## 算子实现介绍

float32 版本全程用浮点数链式计算，并用一个临时 buffer 接收 Sigmoid 的输出；float16 版本先 Cast 转成 float、计算完再转回 half，共用 20B/元素的 UB 估算。
