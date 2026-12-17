# gelu

提交团队: 山东商业职业技术大学
提交者: 徐若菡


## 算子实现介绍

Gelu tanh/高性能实现：op_host 按 dtype 下发 tilingKey、多核 32B 对齐切分+按 UB 折算 ubFactor；kernel 双缓冲流水，向量指令复合实现，fp16 升 fp32 计算后 CAST_RINT 回写，尾块 DataCopyPad。
