# addcmul

提交团队: 个人
提交者: weixin_48384182


## 算子实现介绍

Tiling：totalNum 取输入元素总数，blockFactor 按 32B 对齐后多核均分，ubFactor 依 UB 预算并 32B 对齐。 Kernel：input/x1/x2 三队列双缓冲流水，value 由 tiling 下发，fp32 走 Muls→Mul→Add，fp16 转 fp32 计算后回写。
