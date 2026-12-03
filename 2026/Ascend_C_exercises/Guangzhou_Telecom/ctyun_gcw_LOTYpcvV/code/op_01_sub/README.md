# op_01_sub

提交团队: 天翼云科技有限公司
提交者: gcw_LOTYpcvV


## 算子实现介绍

- 直调启动：run_kernel 从 info_x.tensors[0] 读取 numDims/shape 求总元素数，按 availableCoreNum 切核（clamp 到 [1, total]，余数全部并入最后一个核），dtype 为 1 启动 sub_custom&lt;half&gt;，否则 sub_custom&lt;float&gt;。
  - Kernel：每核按 blockLength 连续切分，单核内再分 8 块循环；TPipe + 三组 TQue（2 buffer 双缓冲），三段流水 CopyIn → Sub → CopyOut。
  - 对齐：将 tile 长度按 32B（fp32=8、fp16=16 元素）向上对齐后 InitBuffer，GM/UB 搬运统一用 DataCopyPad + DataCopyExtParams（Ext 版），避免非 32B 尾部被静默截断；AscendC::Sub 只对实际 count 个元素计算。
  - 覆盖：本地 harness 验证 fp32/fp16 的 (8,2048)，并额外用 (1,16381) 验证余数切核与尾块；比对误差 fp32 ≤1e-6、fp16 ≤1e-3。
