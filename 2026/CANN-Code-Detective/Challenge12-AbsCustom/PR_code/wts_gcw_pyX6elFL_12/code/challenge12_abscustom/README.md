# challenge12_abscustom

提交团队: 梧桐森智能科技（东莞）有限公司
提交者: sws168


## 算子实现介绍

实现 Challenge12 Abs 算子，支持 ND 格式 (8, 2048) 的 float32/float16 输入，逐元素计算绝对值并保持输入形状与类型。

Host 按输入类型选择 schedule key，依据 AIV 核数与 UB 容量按 32 字节对齐切分，配置零 workspace。Kernel 使用输入/输出双缓冲队列完成 CopyIn → AscendC::Abs → CopyOut，裁切每核有效范围，非对齐尾块通过 DataCopyPad 搬运。形状推导校验指针并复制输入形状。

CANNJudge 提交 1145635：Pass，2/2，两个测试点的输出错误占比均为 0.00%。平台未公开每个测试点的 dtype、shape 和运行环境。本机没有 CANN 编译环境，未运行 SDK UT；本地补充的负数、零、无穷值及非整块长度测试尚未执行，未包含在本次平台提交中。

评测记录：https://cannjudge.cn/cann_code_detective/challenge12-abscustom/challenge12-abscustom/submission/6aebaf591dac5d235b914362
活动：https://gitcode.com/cann/cann-learning-hub/issues/935
