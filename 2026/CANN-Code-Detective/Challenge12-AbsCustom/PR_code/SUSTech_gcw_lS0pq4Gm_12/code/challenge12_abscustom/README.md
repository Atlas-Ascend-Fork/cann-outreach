# challenge12_abscustom

提交团队: 南方科技大学
提交者: Wenfeng Zhou


## 算子实现介绍

【代码侦探Challenge12】独立实现 Abs：按输入 dtype 和 shape 计算 tiling，按 AIV 核数切分并按32字节对齐；输入、输出各双缓冲，使用 DataCopyPad Ext 搬运有效元素并调用 AscendC::Abs，处理核间和UB尾块。官方 CANNJudge 提交1178705，两测试点均 Pass、输出错误占比0%。仅修改算子host与kernel源码，官方只读测试保持原样。
