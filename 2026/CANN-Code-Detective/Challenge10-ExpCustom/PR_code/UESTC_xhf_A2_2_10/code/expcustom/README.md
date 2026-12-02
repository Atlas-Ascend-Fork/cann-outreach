# expcustom

提交团队: 电子科技大学
提交者: xhf_A2_2


## 算子实现介绍

基于 Ascend C 完成 Exp 自然指数算子，支持 float32/float16。Host 按 AIV 核数和 32B 对齐进行多核切分，预留 8KiB UB 后按输入输出双缓冲计算 UB 分块，按 schMode 分发；Kernel 完成 GM/UB 搬运、AscendC::Exp 计算和尾块 DataCopyPad。CANNJudge 提交 1072818，2/2 PASS，两个测试点输出错误占比均为 0.00%。
