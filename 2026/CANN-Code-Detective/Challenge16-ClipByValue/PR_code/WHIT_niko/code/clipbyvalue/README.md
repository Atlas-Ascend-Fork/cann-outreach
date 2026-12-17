# clipbyvalue

提交团队: 芜湖职业技术大学
提交者: CAA3172


## 算子实现介绍

基于 Ascend C 开源仓规范化实现 ClipByValue（y = max(min(x, clip_value_max), clip_value_min)）。

【核函数 op_kernel】
- 三输入三队列编排：x / clip_value_min / clip_value_max 各一条 VECIN 队列，y 一条 VECOUT 队列，BUFFER_NUM=1。
- 复合计算：Min(y, x, clip_max) 后接 Max(y, y, clip_min)，输出 Tensor 复用为中间结果，无需临时 Tensor/TBuf。
- 多核切分：按 GetBlockIdx()/GetBlockNum() 均分，每核 GM 起始地址按 blockStart 偏移，末核钳位。
- UB 分块：tileLength = CeilAlign(CeilDiv(blockLength, tileNum), 32)，循环 tileNum×BUFFER_NUM 次，DataCopyPad 搬入搬出。

【Tiling op_host】
- 校验三输入 dtype 一致（float32/float16）。
- 按 dtype 选择 tilingKey：float16 -&gt; schMode 0（ClipByValue&lt;half&gt;），float32 -&gt; schMode 1（ClipByValue&lt;float&gt;）。
- shape 逐维相乘得 totalLength，tileNum=8；大 shape 按核数多核启动，小 shape 单核避免空转；workspace 置 0。

目前验证集 2/2 测试点 PASS，误差占比 0.00%。
