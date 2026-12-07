# op_01_sub

提交团队: 宁波大学
提交者: 潘奥


## 算子实现介绍

多核切分：启动 8 个 AI Core，每核处理 totalLength / 8 个连续元素，通过 GetBlockIdx() 定位各自的 Global Memory 区间，互不重叠。
核内分块：每核再切成 tileNum × BUFFER_NUM（8×2）块，逐块循环处理。单块长度 tileLength = blockLength / tileNum / BUFFER_NUM，用 TPipe 为输入/输出队列分配 UB 内存。
