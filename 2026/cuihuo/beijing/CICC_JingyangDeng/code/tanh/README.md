# tanh

提交团队: 中金公司
提交者: NE_Insomnia


## 算子实现介绍

基于 Ascend C Direct Invocation 实现：run_kernel 从 TensorGroupInfo 取 dtype 与 shape 计算总元素数，按核心数把数据做 32B 对齐切分，并按 dtype 启动tanh_fp32 / tanh_fp16 向量核。核内用 TPipe + TQue 双缓冲完成 GM→UB 搬运，调用昇腾内置 AscendC::Tanh&lt;T&gt;（公式 (e^2x-1)/(e^2x+1)）计算，再写回 GM；单核内按 2048元素分块循环，兼顾 UB 容量与多核并行。
