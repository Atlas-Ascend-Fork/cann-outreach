# lessequal

提交团队: 个人
提交者: weixin_48384182


## 算子实现介绍

采用多核切分与UB分块循环调度，每核按blockFactor逐块处理，Compare在原dtype上逐元素比较生成位掩码，Select在half域选1/0，Cast转uint8写回GM输出bool。
