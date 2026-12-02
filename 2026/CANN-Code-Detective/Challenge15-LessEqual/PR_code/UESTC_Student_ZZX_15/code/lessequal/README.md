# lessequal

提交团队: 电子科技大学
提交者: Student_ZZX


## 算子实现介绍

实现逐元素 LessEqual。按输入类型和 UB 容量分配核与 tile，通过 Compare + Select 生成 0/1，按每元素 1 字节输出 bool；处理非整块与空闲核。CANNJudge 1626400 两个测试点均通过，输出错误占比均为 0.00%。
