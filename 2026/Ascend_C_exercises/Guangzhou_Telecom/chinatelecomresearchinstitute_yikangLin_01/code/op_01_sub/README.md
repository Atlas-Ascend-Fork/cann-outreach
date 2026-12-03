# op_01_sub

提交团队: 中国电信研究院
提交者: yikangLin


## 算子实现介绍

Sub 算子计算 `z = x - y`。`run_kernel` 从 `info_x.tensors[0]` 读取 shape 和 dtype，按 `availableCoreNum` 把数据切到各核，每核以 4096 个元素为 tile 执行 `CopyIn → Compute → CopyOut`。`float32` 直接做 `Sub`；`float16` 先升到 `float32` 计算，再转回 `float16`。
