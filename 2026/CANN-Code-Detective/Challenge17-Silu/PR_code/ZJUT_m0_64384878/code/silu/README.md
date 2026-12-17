# silu

提交团队: 浙江工业大学
提交者: m0_64384878


## 算子实现介绍

Silu 算子实现说明：
1. Tiling（Host 侧）：按 dtype 取元素字节数（float32=4B、float16=2B），以 32B（BLOCK_SIZE）对齐计算每核处理元素数 blockFactor，blockDim = Ceil(totalLength / blockFactor)；UB 按 double buffer 规划（2 份输入 + 2 份输出），ubFactor = FloorAlign(ubSize / (dtypeSize * 4), 32B 对齐元素数)，写入 tilingData 下发 kernel；按 dtype 选择 tilingKey（float16 走 MODE_0，float32 走 MODE_1）。
2. Kernel（Device 侧）：按 blockIdx 切分 GM 偏移，DataCopy 搬入 UB；核心是 Sigmoid + Mul 两步复合——先把 Sigmoid 结果直接算到输出 Tensor，再与输入 Tensor 就地相乘得到 y = x * sigmoid(x)，即复用输出 Tensor 作中间结果，省掉额外 UB 缓冲；结果搬回 GM，尾块单独处理长度。
