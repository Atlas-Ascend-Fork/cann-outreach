# op_01_sub

提交团队: 成都微光星游
提交者: shake1050


## 算子实现介绍

优化算法：
1	buffer 从「元素数」改成「字节数」：每 buffer 16 KB，fp16 tile 4096→8192 elems	原版 fp16 只用 3×2×8 KB = 48 KB UB，MTE 事务数多一倍	fp16 事务数减半，主要收益
2	热路径改用 DataCopy（blockCount=1, blockLen=512×32 B），只有每个核最后一个不满 tile 用 DataCopyPad	省掉 pad 参数/掩码路径；所有满 tile 都是 32 B 对齐	视版本 0~10%
3	循环拆成「满 tile 循环 + 尾部一次」，循环内不再算 n 和三元判断	热循环少分支、少地址计算	~1%
4	保留 32 B 对齐切分（perCore 向上取整到 8/16 elems）	保证每个核的起始 GM 地址 32 B 对齐，满 tile 才能走快速路径	必需前提
5	新增 static_assert 校验 tile/对齐关系；去掉无用的 &lt;cmath&gt;	防止调 TILE_BYTES 时踩坑
