# op_01_sub

提交团队: 广东技术师范大学
提交者: gcw_pTYC4haY


## 算子实现介绍

使用多核（最多 8 核）实现，每核处理 totalLength / blockDim 个连续元素；UB 切分按 32B 对齐，单块 2048 个元素。
Tiling 策略：totalLength 对齐到 BLOCK_SIZE（32B）的整数倍，按核数均分，保证每核数据量为 32B 整数倍。
