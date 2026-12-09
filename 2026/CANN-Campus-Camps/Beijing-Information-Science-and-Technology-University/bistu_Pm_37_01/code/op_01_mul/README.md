# op_01_mul

提交团队: 北京信息科技大学
提交者: Pm_37


## 算子实现介绍

8 核切分：每核处理 2048 个元素；单核内按 256 元素为一块（float32 为 1KB，满足 32B 对齐）分块，使用 TPipe + TQue（VECIN/VECOUT，双 buffer）流水，DataCopy 将 x/y 由 GM 搬入 UB，AscendC::Mul 完成矢量乘法后再 DataCopy 搬回 GM。host 侧 run_kernel 由 TensorGroupInfo 推导 totalLength，按 TILE_LENGTH 向上对齐计算每核 blockLength 并下发 tiling，再按输入 dtype 选择 float/half 模板实例，以 8 个 block 直接启动核函数 mul_custom。
