# addcmul

提交团队: 中山大学
提交者: 钟彦淳


## 算子实现介绍

Addcmul 算子实现围绕 y = input + value * x1 * x2 展开：Tiling 侧从输入 shape 求总元素数，按 8 核切分（每核 2048 元素，含 32B 对齐与尾部处理），把 value 属性连同 totalNum / blockFactor / ubFactor 写入 AddcmulTilingData，并按 dtype 选择 tilingKey（fp16-&gt;0、fp32-&gt;1）；Kernel 侧每个核用静态 UB 偏移把 input、x1、x2、y（fp16 另加 3 个 float 临时 tile）依次排布，通过固定 event 手动 SetFlag/WaitFlag 串起 MTE2-&gt;V-&gt;MTE3 流水，fp32 直接做 Mul-&gt;Muls-&gt;Add，fp16 先 Cast 到 float 计算再 CAST_RINT 回 half 以保证精度。
