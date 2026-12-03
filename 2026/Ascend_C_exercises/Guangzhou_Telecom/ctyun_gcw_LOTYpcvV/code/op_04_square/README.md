# op_04_square

提交团队: 天翼云科技有限公司
提交者: gcw_LOTYpcvV


## 算子实现介绍

op_kernel/square.h — NsSquare::Square&lt;T&gt;
  - Init：按 totalNum/blockFactor 计算本核 blockLength（min(blockFactor, totalNum - blockFactor*blockIdx)，尾核自动缩短、空核直接返回），tileLength = ubFactor，按 UB 分块。
  - 双缓冲 TQue + CopyIn → Compute → CopyOut 三段流水。
  - Compute 使用 AscendC::Mul(yLocal, xLocal, xLocal, len) 同址连乘，即 x*x，支持 half/float 模板实例。
  - 搬运统一 DataCopyPad，尾块非 32B 对齐安全。

  op_host/square_tiling.cpp
  - 读取输入 StorageShape 求 totalNum；dtype 映射 schMode（fp16→SQUARE_TPL_SCH_MODE_0，fp32→SQUARE_TPL_SCH_MODE_1），ASCENDC_TPL_SEL_PARAM 保持 tilingKey 分派不变。
  - 多核切分：blockFactor = CeilAlign(CeilDiv(totalNum, 8), 32B 对齐元素数)，usedCoreNum 收敛后 SetBlockDim。
  - UB 切分：ubFactor = min(blockFactor/8, UB 容量上限)，按 dtype 字节数（2/4）和双缓冲 4 个 tensor 预算，预留 8KB；workspace 声明为 0。

  其余配套
  - op_kernel/square.cpp：TILING_KEY_SQUARE_MODE_0/1 + if constexpr 实例化 Square&lt;half&gt;/Square&lt;float&gt;，分派方式未改。
  - square_def.cpp / square_infershape.cpp：float32、float16 单输入单输出，输出形状同输入。
  - aclnn 由 npu_op_code_gen 自动生成；examples/test_aclnn_square.cpp 同时验证 fp32/fp16，整数输入（平方 ≤900，half 精确可表示），逐元素比对后打印 PASSED。
