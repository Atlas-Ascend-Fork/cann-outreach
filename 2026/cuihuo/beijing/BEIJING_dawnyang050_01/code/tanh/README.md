# tanh

提交团队: 软通动力信息技术（集团）股份有限公司
提交者: 杨贻斐


## 算子实现介绍

多核切分，每核按 1024 个元素起分。tile 长度 4096，双缓冲。DataCopyPad 搬入搬出，计算使用 AscendC::Tanh。支持 float32 和 float16，shape 为 {8,2048}。
