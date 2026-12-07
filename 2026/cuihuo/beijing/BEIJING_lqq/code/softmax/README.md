# softmax

提交团队: 北京中关村学院
提交者: 李翘企


## 算子实现介绍

基于课程 Softmax 空工程完成 Ascend C 算子实现。支持 float16、float32、bfloat16 三种类型，1～5 维 ND 输入，dim 默认 -1，支持负轴及内部非末轴。

将输入按 outer/reduce/inner 分解：末轴按行分块，非末轴按列分块并进行多核调度；使用 DataCopyPad 处理非对齐输入和尾块。采用减最大值的稳定计算，float32 中间计算后转回输入类型，覆盖大值域及 Inf/NaN 场景。

验证：CANNJudge 提交 1539408，20/20 个测试点全部 Pass。保留课程工程结构与接口。
