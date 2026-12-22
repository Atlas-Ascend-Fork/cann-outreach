# clipbyvalue

提交团队: 个人开发者
提交者: 汤彪龙


## 算子实现介绍

【代码侦探Challenge16】ClipByValue 算子实现：op_host Tiling 设置 totalNum=16384、blockFactor=2048、ubFactor=512、SetBlockDim(8)；op_kernel 三条 VECIN 队列 CopyIn 后先 Min 上界裁剪、再 Max 下界裁剪，CopyOut 写回。规格 (8,2048) float32/float16，CANNJudge 验证集 PASS（2/2）。
