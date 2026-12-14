# op_01_sub

提交团队: 香港科技大学（广州）
提交者: Xinyue Hu


## 算子实现介绍

基于 Ascend C 编程语言实现 Sub 矢量减法算子（z = x - y），支持 float32/float16，采用 8 核并行与单核分块（tileNum=8, BUFFER_NUM=2）策略。
