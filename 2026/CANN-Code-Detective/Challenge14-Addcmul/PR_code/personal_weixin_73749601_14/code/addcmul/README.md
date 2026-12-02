# addcmul

提交团队: 个人
提交者: Cola_Coder


## 算子实现介绍

系列首个三输入算子：三条 VECIN 队列 CopyIn 编排（各队列独立 AllocTensor-&gt;DataCopy-&gt;EnQue）、三路 GM 按 GetBlockIdx() 切分；op_def 注册 value 属性，Tiling 经 GetAttrs()-&gt;GetAttrPointer&lt;float&gt;(0) 读取并写入 tilingData.value 下发。多核切分：tiling 按 MIN_SPLIT_THRESHOLD=1024 控制每核最少数据量，blockFactor = CeilDiv(totalNum, usedCoreNum)，ubFactor 按 4 条双缓冲队列+mulBuf/valueBuf 两个临时 Tensor 并预留一半 UB 给高阶 API 临时空间预算。kernel 采用 CopyIn→Compute→CopyOut 三段式流水，TBuf&lt;VECCALC&gt; 分配 mulBuf/valueBuf，Mul(x1*x2)、Duplicate 广播 value、Mul 缩放、Add 合成 y = input + value*x1*x2。实际分块 cap 到 4096 元素并向上对齐到 32B，对齐走 DataCopy 快路径，非对齐尾部回退 DataCopyPad。CANNJudge 验证集 PASS（precision_ratio=1）。
