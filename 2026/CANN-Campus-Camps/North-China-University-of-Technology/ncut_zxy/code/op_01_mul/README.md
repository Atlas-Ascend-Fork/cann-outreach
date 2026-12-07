# op_01_mul

提交团队: 北方工业大学
提交者: 周新洋


## 算子实现介绍

矢量乘法（Mul）算子实现介绍

本算子基于 Ascend C 在昇腾 NPU 上实现逐元素矢量乘法 z = x × y，输入 x、y 与输出 z 形状均为 (8, 2048)，数据格式 ND，支持 float32 和 float16 两种类型。算子采用模板类设计，由 host 侧按输入 dtype 选择 float 或 half 实例化，复用同一套搬运、计算、回写逻辑。

整体遵循 GM → UB → 向量计算 → UB → GM 的流水模型：CopyIn 阶段把当前分块的 x、y 从 Global Memory 拷贝到片上 Local Memory；Compute 阶段调用 AscendC::Mul 对两个 LocalTensor 做逐元素相乘，结果写入输出张量；CopyOut 阶段把结果写回 GM 对应位置。每个核按 tile 分块循环处理，并通过 Double Buffer（BUFFER_NUM = 2）提升搬运与计算的流水重叠效率。

切分参数由 MulCustomTilingData 保存 totalLength（总元素个数 8×2048）和 tileNum（单核块数 8）。Init 中按核数算出单核长度 blockLength，再得到单块长度 tileLength，各核通过 GetBlockIdx 定位自己在 GM 中的起始偏移，避免读写重叠；同时用 TPipe 为 x、y 输入队列（VECIN）和 z 输出队列（VECOUT）分配 UB 缓冲区。

核心计算为 AscendC::Mul (zLocal, xLocal, yLocal, tileLength)，按元素完成 z = x × y，结果入队后释放输入张量，避免内存泄漏。host 侧 run_kernel 先按维度乘积得到总元素数，再读取 dtype：fp16 实例化 mul_custom&lt;half&gt;，fp32 实例化 mul_custom&lt;float&gt;，最终以 8 个核在指定 stream 上启动。

该算子在官方 Add 模板基础上改造，保留了多核切分、队列流水和泛型类型支持，仅将核心指令由 Add 替换为 Mul，内存分配与释放成对出现，可同时兼容 float32 与 float16 数据。
