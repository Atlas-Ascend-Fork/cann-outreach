# exercises

提交团队: 浙江工业大学
提交者: m0_64384878


## 算子实现介绍

LeakyReLU 算子实现说明：
1. Tiling（Host 侧）：从 op_def 注册的 negative_slope 属性读取（缺省 0.01），按 dtype 取元素字节数（float32=4B、float16=2B），以 32B（BLOCK_SIZE）对齐计算每核处理元素数 blockFactor，blockDim = Ceil(totalLength / blockFactor)；UB 按 double buffer 规划（2 份输入 + 2 份输出），ubFactor = FloorAlign(ubSize / (dtypeSize * 4), 32B 对齐元素数)，随 totalNum / blockFactor / ubFactor / negativeSlope 写入 tilingData 下发 kernel。
2. Kernel（Device 侧）：按 blockIdx 切分 GM 偏移，DataCopy 搬入 UB，用 Maxs / Mins / Muls / Add 计算 y = max(x, 0) + negative_slope * min(x, 0)，再搬回 GM；按 dtype 选择 tilingKey（float16 走 MODE_0，float32 走 MODE_1），支持多核并行与尾块长度处理。
