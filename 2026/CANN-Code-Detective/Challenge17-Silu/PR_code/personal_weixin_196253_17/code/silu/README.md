# silu

提交团队: 个人开发者
提交者: weixin_196253


## 算子实现介绍

SiLU 基于 Ascend C 单输入双缓冲队列实现：先 Sigmoid 生成门控，再 Mul 乘回 x，输出 Tensor 复用为中间结果，无需额外 TBuf，两步复合完成激活计算。
