# op_03_relu

提交团队: 中电鸿信信息科技有限公司
提交者: 徐声健


## 算子实现介绍

relu 算子的实现与 sub 基本同构：单输入逐元素算子 z = max(x, 0)，host 侧 run_kernel 根据张量形状和数据类型（fp32/fp16）计算 tiling，把总元素数按 32B
  对齐切分到多核并启动核函数，核内 KernelRelu 用 TPipe 加 VECIN/VECOUT 双缓冲队列循环执行 DataCopy 把 x 分块搬入 UB、调用 AscendC::Relu(dstLocal, srcLocal, curLength) 完成激活（也可用 Max 与全零张量实现）、再把结果搬回 GM，尾核/尾块用 min 截断防越界，由于只是与 0 比较取大、无累加和类型转换，精度上没有风险，整体可完全复用 sub 的工程骨架，只需把Compute 里的 Sub 换成 Relu 并去掉一个输入通道。
