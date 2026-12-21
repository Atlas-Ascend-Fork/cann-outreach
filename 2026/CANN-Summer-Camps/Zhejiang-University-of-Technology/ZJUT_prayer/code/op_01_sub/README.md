# op_01_sub

提交团队: 浙江工业大学
提交者: gcw_rtwVY5DI


## 算子实现介绍

使用多核（最多 8 核）实现，UB 切分按 32B 对齐。
Tiling 策略：totalLength 按可用核数均分得到 blockLength，核数向下对齐到能整除 totalLength 的值，避免尾块；
每核内再按 tileNum=8 分块，块长 tileLength = blockLength / tileNum / BUFFER_NUM；
fp32 每块 8 元素、fp16 每块 16 元素，保证每次 DataCopy 的字节数为 32B 的整数倍。
采用 double buffer（BUFFER_NUM=2），CopyIn / Compute / CopyOut 三级流水：
DataCopy 从 GM 搬入 x、y 至 UB，AscendC::Sub 计算 z = x - y，再 DataCopy 搬回 GM。
