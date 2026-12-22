# gelu

提交团队: 电子科技大学
提交者: StudentXHF


## 算子实现介绍

基于 Ascend C 实现 tanh 近似 Gelu。Host 按 AIV 核数和 UB 容量分块，FP16 与 FP32 分别选择模板 0 和 1。Kernel 采用双缓冲，FP16 输入升至 FP32 计算，四个常量按顺序复用同一向量，Tanh 由 Ascend C 管理独立的临时空间，非对齐尾段按有效字节写回。CANNJudge 复测 [2039315](https://cannjudge.cn/cann_code_detective/challenge18-gelu/gelu/submission/6b2519bd85ad43bbe0a23d24) 通过 2/2，两个测试点输出错误占比均为 0.00%。使用 AI 辅助编码与检查。
