# silu

提交团队: 中山大学
提交者: happyjacket


## 算子实现介绍

基于 Ascend C 开源仓模板实现 SiLU 激活算子 y = x · sigmoid(x)，支持 float32/float16。

Tiling 策略：按输入 dtype 选择模板 key（float16 → schMode0，float32 → schMode1）；多核切分 blockDim = min(可用 AIV 核数, ceil(totalNum/32))，每核 blockFactor 按 32 元素对齐；ubFactor 由 UB 容量与队列缓冲数推算并 32 元素对齐，尾部不足一个 tile 时按实际有效长度处理。

Kernel 实现：单输入单输出，采用 VECIN/VECOUT 双缓冲队列；GM↔UB 使用 DataCopyPad 搬运，尾部不足 32 元素时由 padding 处理并按有效长度写回；计算使用官方融合 API AscendC::Silu，即 x/(1+exp(-x))，输出 Tensor 复用为中间结果以减少一次 UB 读写。

验证：Host UT、Kernel UT 通过，精度比对 MERE/MARE=0；CANNJudge 平台评测 PASS。
