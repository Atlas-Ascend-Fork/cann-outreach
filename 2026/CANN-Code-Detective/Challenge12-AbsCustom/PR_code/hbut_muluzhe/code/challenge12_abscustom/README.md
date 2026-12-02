# challenge12_abscustom

提交团队: 湖北工业大学
提交者: muluzhe


## 算子实现介绍

abs_def.cpp：声明输入输出及 dtype/format；abs_infershape.cpp：输出 shape 直接继承输入。
abs_tiling.cpp：根据总元素数、dtype、AIV 核数和 UB 容量计算分块。按每核 2048 元素分配核数并封顶硬件核数，blockFactor 按 32B 对齐，ubFactor 限制在 UB 可容纳范围内；同时生成 half/float 两种 tilingKey。

abs.h：
每个 AI Vector 核按 blockIdx × blockFactor 确定 GM 读写偏移。
DataCopy 将输入从 GM 搬入 UB，非 32B 对齐尾部改用 DataCopyPad。
通过 MTE2_V 同步后，调用硬件 Abs 在 UB 内原地计算绝对值。
通过 V_MTE3 同步后，将结果 DataCopy 写回 GM。
单轮可完成时走精简快速路径，大输入自动进入多轮循环；尾核元素不足时按实际数量处理，空任务直接返回。
