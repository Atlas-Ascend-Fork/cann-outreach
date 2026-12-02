# addcmul

提交团队: 电子科技大学
提交者: Student_ZZX


## 算子实现介绍

实现 Addcmul：三路输入独立 VECIN 双缓冲队列，按硬件核数和 UB 容量进行 32B 对齐分块，DataCopyPad 处理尾块；value 属性经 Tiling 下发。float16 转 float 完成乘加后再转回，float32 直接计算。三输入要求相同形状和类型，不支持广播。CANNJudge 提交 1378267 Pass。
