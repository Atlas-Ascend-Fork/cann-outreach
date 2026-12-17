# gelu

提交团队: skytosky_18
提交者: skytosky


## 算子实现介绍

Ascend C Gelu tanh近似算子：op_host按dtype选择tilingKey并做32B对齐多核切分与UB预算tiling，op_kernel采用CopyIn/Compute/CopyOut三段式Double Buffer流水线，复用一块TBuf临时Tensor完成x^3多项式、Exp复合Tanh与加权计算。
