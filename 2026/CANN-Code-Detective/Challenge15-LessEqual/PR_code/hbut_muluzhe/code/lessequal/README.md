# lessequal

提交团队: 湖北工业大学
提交者: muluzhe


## 算子实现介绍

本算子实现逐元素比较 `y = (x1 &lt;= x2)`，支持 float32、float16、int32、int8 输入并输出 bool 张量（无广播、完全精确）；Host 侧 Tiling 按 AIV 核数均分数据、按 256B 对齐切分并依据 dtype 设置 4 种 tilingKey，Device 侧采用 `TPipe + TQue` 双缓冲流水完成 CopyIn、Compute、CopyOut；其中 float32/float16 直接调用 `Compare(CMPMODE::LE)`，int32 因 910B 仅支持 EQ 比较而采用 `Max(x1,x2)==x2` 等价判断，int8 先 `Cast` 到 half 再比较，`Compare` 的位压缩掩码再经 `Select` 展开为 half 0/1 并 `Cast` 为 bool 字节；同时通过多核并行、双缓冲流水、大块 `DataCopy` 加尾部 `DataCopyPad` 以及 `Select`/`Max` 的 Level 0 批量多 repeat 接口进行性能优化，最终在 CPU 仿真与真实 910B3 NPU 上 4 种 dtype 均逐字节验证通过。
