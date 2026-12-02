# lessequal

提交团队: 武汉贞坤电子有限公司
提交者: TangYunCheng


## 算子实现介绍

LessEqual 算子基于 Ascend C 在昇腾 910B 上实现：Host 侧 tiling 按输入 dtype（float16/float32）选 tilingKey，将 16384 个元素以 256 对齐切分到多核，每核再按 UB 容量分块；Kernel 侧对每块用 DataCopyPad 搬入 x1、x2，经 Compare 得到 uint8 比较掩码，再在 half 域用 Duplicate 生成全 1 向量并 Select 出 0/1 值，最后由 Cast 把 half 转成 uint8（bool）输出。
