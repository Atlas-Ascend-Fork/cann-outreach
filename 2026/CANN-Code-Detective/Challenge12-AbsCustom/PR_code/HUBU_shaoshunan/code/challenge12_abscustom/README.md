# challenge12_abscustom

提交团队: 湖北大学
提交者: gcw_H7sZe82x


## 算子实现介绍

Tiling（op_host/abs_tiling.cpp）

TilingData 三个字段：totalNum（总元素数）、blockFactor（每核元素数）、ubFactor（单次 UB 处理元素数）。

    从输入描述取 totalNum，按 dtype 计算 32B 对齐粒度 alignNum = 32 / typeSize；
    元素数小于 1024 时退化为单核，否则按 AIV 核数切分：
    blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignNum)，blockDim = CeilDiv(totalNum, blockFactor)；
    ubFactor = FloorAlign(0.75 * ubSize / (2 队列 × 2 缓冲 × typeSize), alignNum)，再与 blockFactor 取小，保证 UB 留有余量；
    float16/bf16 设 tilingKey = MODE_0，float32 设 tilingKey = MODE_1。

Kernel（op_kernel/abs.h）

    Init：用 GetBlockIdx() 计算本核起始偏移与 blockLength_，绑定输入/输出 GlobalTensor，按 ubLength_ * sizeof(T) 初始化 UB 双缓冲队列；
    Process：按 ubFactor 分片循环，逐片执行 CopyIn → Compute → CopyOut，最后一片按实际剩余元素数裁剪；
    CopyIn/CopyOut：使用 DataCopyPad（字节长度），支持尾块非 32B 对齐；
    Compute：调用 AscendC::Abs 逐元素求绝对值（显式命名空间，避免与类名 Abs 冲突）。

关键点：多核偏移与尾块裁剪、UB 双缓冲流水、DataCopyPad 保证任意长度正确、tilingKey 与模板实例 abs&amp;lt;0/1&amp;gt; 对应。
