# tanh

提交团队: 华为技术有限公司
提交者: llkk1011


## 算子实现介绍

模板化 TanhBody&lt;T&gt;：按 32B 对齐给每核切连续数据块，TPipe+TQue 双缓冲，DataCopy/DataCopyPad 搬运，调用 AscendC::Tanh（fp16 内部转 fp32 计算）；tanh_custom 按 dtype 分派 fp32/fp16，grid=availableCoreNum
