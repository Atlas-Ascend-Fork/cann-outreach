# exercises

提交团队: 山东商业职业技术大学
提交者: 徐若菡


## 算子实现介绍

在 op_def 注册 negative_slope 属性，Tiling 读取后写入 TilingData 下发 kernel；kernel 按 y=max(x,0)+slope*min(x,0) 用 Mins/Muls/Maxs/Add 在输出缓冲上原地计算，fp16 升 fp32 计算后 CAST_RINT 回写；多核 32B 对齐切分，双缓冲流水，尾块 DataCopyPad。
