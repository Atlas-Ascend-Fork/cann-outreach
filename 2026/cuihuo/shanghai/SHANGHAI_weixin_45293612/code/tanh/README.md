# tanh

提交团队: 上海创智学院
提交者: 贺新宇


## 算子实现介绍

淬火行动上海创智学院场 Tanh 算子。支持 FP16 与 FP32，按 AIV 核数和 UB 容量切分，按有效长度搬运尾块。CANNJudge 4/4 通过，Ascend 910B2C 官方样例 mismatched=0/16384。
