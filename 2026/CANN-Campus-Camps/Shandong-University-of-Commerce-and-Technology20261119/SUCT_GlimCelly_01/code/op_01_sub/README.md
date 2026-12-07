# op_01_sub

提交团队: 山东商业职业技术大学
提交者: GlimCelly


## 算子实现介绍

8核并行实现，每核处理2048个元素；核内按 tileNum=8、BUFFER_NUM=2 切分，
单块128元素；提供 float/half 双分支，DataCopy 按32B对齐搬运，
使用 AscendC::Sub 完成矢量减法。
