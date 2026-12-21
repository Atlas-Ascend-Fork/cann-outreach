# op_01_mul

提交团队: 首都经济贸易大学
提交者: 王一钦


## 算子实现介绍

基于 Ascend C 实现矢量乘法 Mul（z = x * y，形状 [8,2048]，支持 fp32/fp16）。使用 8 个 Vector Core 并行，每核 blockLength = totalLength / blockNum 均分数据；核内 tileNum=8、BUFFER_NUM=2 做 Double Buffer，单次处理 tileLength = blockLength/8/2 = 128 个元素（fp32 512B、fp16 256B，均满足 32B 对齐）。采用 CopyIn/Compute/CopyOut 三段式流水，TPipe + TQue(VECIN/VECOUT) 管理 UB，核心计算调用 AscendC::Mul。实测 2/2 测试点通过，误差 0%，耗时 7.04us / 6.94us。
