# softmax_test

提交团队: 上海交通大学
提交者: michellebao


## 算子实现介绍

本算子实现采用稳定的 Softmax 计算流程，先沿指定维度求最大值，再对输入减去最大值后计算指数，最后除以指数和，从而避免大数指数运算造成溢出。`run_kernel` 根据 Tensor 的 shape、dtype 和 dim 计算外部维度、归约长度及内部步长，并按可用 AI Core 数量分配任务。设备端通过 GlobalTensor 访问输入输出数据，支持 float32、`float16` 和 bfloat16，中间计算统一使用 float，完成后再转换为目标数据类型。算子同时支持负维度索引和任意归约轴。
