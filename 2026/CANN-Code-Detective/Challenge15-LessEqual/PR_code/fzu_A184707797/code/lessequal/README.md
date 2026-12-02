# lessequal

提交团队: 福州大学
提交者: 韩化勇


## 算子实现介绍

本算子按题目规格实现逐元素 LessEqual：输入 x1、x2 为 ND 格式的 float16 或 float32 张量，形状均为 (8, 2048)，输出为同形状 bool 张量。Host 侧校验输入输出形状、数据类型和格式，并根据 AIV 核数、UB 容量及 tile 配置生成 tiling 参数。Kernel 在输入原精度上调用 Compare（CMPMODE::LE）生成比较掩码，再通过 tensor-scalar Select 选择 1 或 0，最后转换为 uint8_t 写入 bool 输出。Ascend 910B3 上当前配置为 4 个 block、每块 4096 个元素。UB 资源估算与输入队列、1 字节输出队列、Select 临时区及 Compare 掩码的实际缓冲布局一致。
