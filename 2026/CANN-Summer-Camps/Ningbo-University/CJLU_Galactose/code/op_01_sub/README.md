# op_01_sub

提交团队: 中国计量大学
提交者: 匡奕菲


## 算子实现介绍

[CANN训练营 - 宁波大学专场]Sub算子实现：基于 Ascend C 实现矢量减法 z = x - y。按 32B 对齐切分多核任务，使用 TQue/TPipe 与 DataCopyPad 完成 GM↔UB 数据搬运及尾块处理，支持 float32 和 float16。
