# addcmul

提交团队: 南京农业大学
提交者: JonSnow


## 算子实现介绍

本算子（Addcmul）基于 Ascend C 实现`y = input + value * x1 * x2` 的三输入融合计算，支持 float32 与 float16。

多核切分：按 8 个 AI Core 均分，每核 2048 个元素；核内不再二次分块（tileNum=1），一次 DataCopy 搬完整段，减少小块搬运与队列同步带来的额外开销。

UB 编排：input、x1、x2、y 四条队列各占 8KB，另加两块临时 Tensor 用于中间结果，总占用约 48KB，远低于 UB 容量上限。

计算流程：先用 Mul 求 x1×x2，再用 Muls 乘以标量属性 value，最后用 Add 与 input 相加，三步向量指令完成融合，避免多次读写 GM。

属性与模板：value 由 host 侧 tiling 读取后写入 TilingData 下发至 kernel；kernel 入口采用非类型模板参数 schMode，配合 TilingKey 分发 float/half 两条分支，无需额外 workspace。
