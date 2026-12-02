# challenge12_abscustom

提交团队: 赛诺信致软件(北京)技术有限公司
提交者: ciknife


## 算子实现介绍

实现方式（与第 11 期 Sqrt 已 PASS 方案同构，仅计算指令换为 AscendC::Abs）：
- Tiling：totalNum=shape 逐维乘积；ubFactor 按 UB 容量取满（输入/输出双缓冲共 4 buffer）；核数=min(硬件核数, ⌈totalNum/1024⌉) 防小数据过度切分；blockFactor 按 32 字节对齐保证核间不共享数据块；fp16→mode0/half、fp32→mode1/float 分发。
- Kernel：双缓冲三段流水（CopyIn→Compute→CopyOut，MTE2/Vector/MTE3 并行）；DataCopy 按 32B 整块拷贝、尾部向上取整（末核尾部 ≤31B 落在 512B 分配余量内）；向量化 Abs(dst, src, count) 批量计算，无标量读写；尾核/空核安全保护。
