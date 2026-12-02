# expcustom

提交团队: 山东商业职业技术大学
提交者: 徐若菡


## 算子实现介绍

按 dtype 选择 fp32/fp16 模板实例；多核按 32B 对齐切分 blockFactor，核内按 UB 容量折算 ubFactor；kernel 用 1 条 VECIN + 1 条 VECOUT 双缓冲流水，fp32 直接调用向量 Exp，fp16 升 fp32 计算后 CAST_RINT 回写，尾块走 DataCopyPad。
