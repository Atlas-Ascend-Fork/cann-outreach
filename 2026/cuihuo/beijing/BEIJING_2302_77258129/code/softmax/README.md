# softmax

提交团队: 北京中关村学院
提交者: 蔡静楠


## 算子实现介绍

实现支持 FP16、FP32、BF16 的 Softmax 算子，支持负轴与非末轴归约。Host 侧通过 outer、axis、inner 分解并分配分块任务；Kernel 侧使用 FP32 中间计算、减最大值的稳定归一化及 DataCopyPad 尾块搬运。末轴按长度选择单块或分块归约，非末轴按 inner 块并行。构建成功，本地样例 mismatched=0/1048576，CANNJudge 提交 1557021 的 20 个用例全部 Pass。
