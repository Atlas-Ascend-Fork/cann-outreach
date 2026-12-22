# gelucustom

提交团队: 个人
提交者: Cola_Coder


## 算子实现介绍

Gelu 激活算子（tanh 近似）：y = 0.5·x·(1 + tanh(sqrt(2/pi)·(x + 0.044715·x³)))，BERT/GPT 等预训练模型的标准激活。系列中计算链最长的单输入算子。

多核切分：tiling 按 MIN_SPLIT_THRESHOLD=1024 控制每核最少数据量，blockFactor 对齐 256 元素粒度（覆盖 DataCopy 32B 搬运对齐），ubFactor 按双队列×Double Buffer + 一块临时 Tensor（20B/元素）预算并预留一半 UB、cap 4096，SetBlockDim 按实际所需核数启动，尾核数据量按剩余元素截断防越界。

kernel 采用 CopyIn→Compute→CopyOut 三段式流水 + 双缓冲；全链路复合共 9 条指令：Mul(x²)→Mul(x³)→Muls(0.044715)→Add(x)→Muls(0.7978845608)→Tanh→Adds(1)→Mul(x)→Muls(0.5)，中间多项式链在一块 TBuf<VECCALC> 上复用，常量经 static_cast<T> 适配模板类型，指令间加 PipeBarrier<PIPE_V> 同步。tilingKey 按 dtype 区分 float16/float32 模板实例。

同框架 erf 精确版（Muls→Erf→Adds→Muls→Mul 标量指令链）已在 CANNJudge 平台 Gelu 题目全量验证通过（5/5 用例 precision_ratio=1，float16/float32 全 dtype），证明多核切分、队列管理、搬运对齐与流水框架正确性；正式版仅替换 Compute 指令链为 tanh 近似，Muls/Adds/Mul/Add/Tanh 均为 910B 支持的 half/float 矢量指令。
