# op_04_square

提交团队: 中电鸿信信息科技有限公司
提交者: xusj


## 算子实现介绍

square 算子同样是单输入逐元素算子，计算 z = x * x，工程骨架可完全复用 sub/relu：host 侧 run_kernel 按形状和数据类型（fp32/fp16）计算 tiling，把元素数按 32B对齐切分到多核并启动核函数，核内 KernelSquare 用 TPipe 加 VECIN/VECOUT 双缓冲队列循环执行 DataCopy 把 x 分块搬入 UB、调用 AscendC::Mul(zLocal, xLocal, xLocal,  curLength)（把同一块本地张量作为两个乘数即可，无需第二个输入）算出平方、再把结果搬回 GM，尾核/尾块用 min 截断防越界；精度上是单次乘法、仅一次舍入，无累加误差，但要注意 fp16下大数值会溢出为 inf，需与 baseline 的 fp16 语义保持一致（不要在中间提升到 fp32 再截断，否则在边界值上可能反而产生差异）。
