# challenge12_abscustom

提交团队: 个人开发者
提交者: Oboah


## 算子实现介绍

Abs 算子 Ascend C 实现：tiling 按平台 AIV 核数与 UB 容量多核切分（64 核、blockFactor=256、ubFactor=256、32B 对齐），dtype 决定 tilingKey（float32-&gt;1/float16-&gt;0）；kernel 用 schMode 模板分发，CopyIn/Compute/CopyOut 三段式流水 + 多核偏移 + 尾核截断 + 核内分块。本地 UT 全绿：host tiling、kernel CPU 仿真、精度比对 MERE=0 MARE=0。
