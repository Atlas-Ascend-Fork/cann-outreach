# QuantBatchMatmulV3Pertoken

上海交通大学 · Papaverradicatum_

## 算子实现

本算子在昇腾 910B 上执行 INT8 批量矩阵乘。Cube 在 INT32 域完成点积累加，Vector 将结果转为 FP32，依次乘以逐列和逐行的缩放因子，最后转为 FP16。输入支持 2 至 6 维广播和两个矩阵各自的转置。

主机根据矩阵大小、广播步长和可用核数划分计算。小矩阵采用 Cube 与 Vector 协同执行的 MIX 内核。对有足够独立输出块的大矩阵，Cube 使用 128×128 输出块，Vector 分段读取 INT32 结果并完成反量化。完整输出窗口的临时空间上限为 64 MiB，分配失败时按现有回退条件缩小窗口或改用其他路径。

CANNJudge 提交 `1625416` 通过 20 个测试点。内核文件的 SHA-256 为 `496aaed744b360c22490861f68a5de96212c6dfad8cd9ba061d117257473dd29`。[评测回执](https://cannjudge.cn/ascend_sh/ascend_hackathon/quantbmmv3p/submission/6b0baee985ad43bbe0af3b60)
