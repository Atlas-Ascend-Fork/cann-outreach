# op_03_relu

提交团队: 天翼云科技有限公司
提交者: gcw_LOTYpcvV


## 算子实现介绍

op_host/relu_tiling.cpp
  - 读取 x 的 StorageShape 求 totalNum；dtype 映射 schMode（fp16→RELU_TPL_SCH_MODE_0，fp32→RELU_TPL_SCH_MODE_1），调用 ASCENDC_TPL_SEL_PARAM。
  - 多核切分：blockFactor = CeilAlign(CeilDiv(totalNum, 8), 32B 对齐元素数)，usedCoreNum 按实际数据量收敛后 SetBlockDim。
  - UB 切分：ubFactor = min(blockFactor / 8, UB 可容纳量)，双缓冲按 4 个 tensor 预算并预留 8KB；同时声明 workspace slot（0）。
  
  op_kernel/relu.h
  - NsRelu::Relu&lt;T&gt;：Init 用 totalNum/blockFactor 计算本核 blockLength（尾核自动截断，空核跳过），按 ubFactor 分块。
  - TQue 双缓冲 + CopyIn → Compute → CopyOut 流水；Compute 调用 AscendC::Relu(yLocal, xLocal, len)（Vector max(x,0)）。
  - 搬运统一用 DataCopyPad，兼容非 32B 对齐尾块，避免 DataCopy 静默截断。

  op_kernel/relu.cpp：保留 TILING_KEY_RELU_MODE_0/1 + if constexpr 分派 Relu&lt;half&gt; / Relu&lt;float&gt;，未改动。
  aclnn 接口由 npu_op_code_gen 从 relu_def.cpp（FLOAT/FLOAT16）自动生成，随 RUN 包安装。


  op_kernel/relu.cpp：保留 TILING_KEY_RELU_MODE_0/1 + if constexpr 分派 Relu&lt;half&gt; / Relu&lt;float&gt;，未改动。
  aclnn 接口由 npu_op_code_gen 从 relu_def.cpp（FLOAT/FLOAT16）自动生成，随 RUN 包安装。
