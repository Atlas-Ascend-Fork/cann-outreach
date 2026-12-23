# op_01_sub

提交团队: 山东大学
提交者: 张果果


## 算子实现介绍

使用 Ascend C 多核矢量减法，UB 切分按 32B 对齐，tiling 自动选取 core 数并均匀切分 totalLength
