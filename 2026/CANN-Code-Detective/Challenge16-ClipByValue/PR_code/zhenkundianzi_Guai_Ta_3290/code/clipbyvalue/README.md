# clipbyvalue

提交团队: 武汉贞坤电子有限公司
提交者: TangYunCheng


## 算子实现介绍

ClipByValue 算子实现 y=max(min(x,clip_max),clip_min)：Tiling 按 32B 对齐切分，依据核数与 UB 容量计算 blockFactor、ubFactor 与核数，并按 dtype 选 tilingKey；Kernel 用四条双缓冲队列经 DataCopyPad 搬入 x/min/max，Min、Max 两步向量计算后搬出，支持 fp16/fp32 与尾部非对齐。
