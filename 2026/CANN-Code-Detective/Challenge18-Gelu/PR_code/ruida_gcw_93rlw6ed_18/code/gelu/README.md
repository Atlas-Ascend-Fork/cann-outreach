# gelu

提交团队: 瑞达房产中介
提交者: 王必军


## 算子实现介绍

按 GELU tanh 近似公式实现；Host 根据张量规模、AI Vector Core 数与 UB 容量进行 tiling；单算子 kernel 支持 FP32/FP16，FP16 使用 sigmoid 等价计算路径。已在 Ascend910_9382/CANN 9.2.2 完成 13 组本地精度验证，CANNJudge 验证集 2/2 Pass。
