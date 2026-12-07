# logaddexp

提交团队: 软通计算机有限公司
提交者: kkkwb


## 算子实现介绍

Kernel 采用数值稳定的 z = max(x,y) + ln(1 + exp(-|x-y|))：先取逐元素最大值，再计算
  |x-y|、exp(-|x-y|)、ln(1+t)，全程不会直接构造 exp(x)+exp(y)，因此大数输入也不会在 float32 上溢。计算复用
   x 的 UB 数据块做原地运算（Sub→Abs→Muls(-1)→Exp→Adds(1)→Ln→Add），只占用 x、y、z 三块缓冲；三个 TQue
  各配双缓冲，通过 EnQue/DeQue 自动完成 MTE2→Vector→MTE3 的流水重叠。

  Tiling 侧按输入 shape 求总元素数，按“每核至少 4096
  元素”确定实际核数，小规模输入减少核启动开销、大规模输入用满 AIV 核；blockFactor/ubFactor 均按 32B（8 个
  float）对齐。UB 分块按 3 张量 × 2 缓冲计算，并限制单块最大 7168 个元素（172KB，低于 2201 架构 184KiB
  上限）。搬运统一使用 DataCopyPad，按实际元素数下发，尾块和非对齐长度不会越界；ubFactor 只作提示，kernel
  内仍会按剩余长度二次裁剪。fp32 走 tilingKey=1 分支，infershape 直接令输出 shape 等于输入 shape。
