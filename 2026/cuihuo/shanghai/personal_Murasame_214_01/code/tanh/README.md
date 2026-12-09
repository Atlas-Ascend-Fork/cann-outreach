# tanh

提交团队: 个人开发者
提交者: Murasame_214


## 算子实现介绍

单输入单输出逐元素 Tanh。按总元素数做多核切分，尾核处理非对齐尾块；UB 内按 32B 对齐分块，使用 Ascend C 向量 Tanh 计算，完成 CopyIn/Compute/CopyOut 流水。
