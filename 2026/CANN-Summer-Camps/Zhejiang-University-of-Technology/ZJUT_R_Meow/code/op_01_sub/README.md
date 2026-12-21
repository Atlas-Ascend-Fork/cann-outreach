# op_01_sub

提交团队: 浙江工业大学
提交者: 谢艳蓉


## 算子实现介绍

使用多核并行实现，8核同时计算
Tiling策略：totalLength均分到8个核，单核内再切分为8个Tile，采用double buffer（BUFFER_NUM=2）
每次搬运的数据块长度满足32B对齐
