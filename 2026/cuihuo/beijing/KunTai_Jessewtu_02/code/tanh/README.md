# tanh

提交团队: 神州鲲泰
提交者: Jessewtu


## 算子实现介绍

KernelTanh&lt;T&gt;模板支持fp16/fp32;按核连续切分并按16 元素（32B）对齐，分块2048 元素，DataCopy搬入 →AscendC::Tanh(dst，src,count) → DataCopy搬出；run_kernel 从 TensorGroupInfo 取 totalLength/dtype，按min(可用核数，8，totalLength/16)启动tanh_custom&lt;&lt;&lt;blockNum, nullptr, stream&gt;&gt;&gt;
