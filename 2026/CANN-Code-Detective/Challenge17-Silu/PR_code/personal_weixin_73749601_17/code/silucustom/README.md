# silucustom

提交团队: 个人
提交者: Cola_Coder


## 算子实现介绍

SiLU 激活算子：y = x · sigmoid(x)，光滑非饱和激活函数。单输入结构：多核切分按 MIN_SPLIT_THRESHOLD=1024 控制每核最少数据量，blockFactor = CeilAlign(CeilDiv(totalNum, usedCores), 16) 对齐到 16 元素粒度（兼容 float16/float32 的 32B 搬运对齐），ubFactor 按输入/输出双队列 × Double Buffer 预算并预留 UB 余量，SetBlockDim 按实际所需核数启动。

kernel 采用 CopyIn→Compute→CopyOut 三段式流水 + 双缓冲；复合计算复用挑战 07 的 Sigmoid 指令再接一次 Mul：先 Sigmoid(y, x) 得到 sigmoid(x)，再 Mul(y, x, y) 合成 y = x·sigmoid(x)——输出 Tensor 直接复用为中间结果，全程无需临时 Tensor。tilingKey 按 dtype 区分 float16/float32 模板实例。尾核数据量按剩余元素数截断防止越界。实现与已合入的挑战 07 Sigmoid 工程同构（同一多核切分与流水框架），Sigmoid+Mul 均为 910B 支持的 half/float 矢量指令。
