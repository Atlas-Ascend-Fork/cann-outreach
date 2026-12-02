# challenge11_sqrtcustom

提交团队: 西安交通大学
提交者: gcw_JVCq9yK2

## 算子实现介绍

基于 Ascend C 完成逐元素平方根算子 `Sqrt`（`y[i] = sqrt(x[i])`）的 `op_host` Tiling 与 `op_kernel` 核函数实现：
- `op_host/sqrt_tiling.cpp`：读取输入张量 dtype，通过 `ASCENDC_TPL_SEL_PARAM` 选择对应精度模板实例，累乘输入维度得到 `totalLength`，设置 `tileNum = 8`、多核并发 `SetBlockDim(8)` 及 workspace。
- `op_kernel/sqrt.h` & `op_kernel/sqrt.cpp`：采用 `CopyIn -> Compute -> CopyOut` 三段式 Vector 流水线与 `BUFFER_NUM = 2` 双缓冲机制，按核号 `GetBlockIdx()` 切分 Global Memory，调用 `AscendC::Sqrt` 完成逐元素平方根计算。
