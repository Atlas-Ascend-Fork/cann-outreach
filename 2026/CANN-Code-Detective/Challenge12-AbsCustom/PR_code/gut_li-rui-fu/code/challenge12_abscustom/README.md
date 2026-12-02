# challenge12_abscustom

提交团队: 桂林理工大学
提交者: Feng_Li_Qiu


## 算子实现介绍

Tiling策略：按每核2048元素进行均分，把(8,2024),分成8块，blockFactor按32B对齐，符合ubFactor=blockFactor的单块则一次性直接搬完，节省MTE2,MTE3的搬运时间。
kernel策略：单块直接走TBuf + 原地Abs，只申请一块UB，两次SetFlag/WaitFlag,不走TQue队列；32B对齐用DataCopy，尾块用DataCopyPad；大shape自动切换为TQue  双缓冲流水
