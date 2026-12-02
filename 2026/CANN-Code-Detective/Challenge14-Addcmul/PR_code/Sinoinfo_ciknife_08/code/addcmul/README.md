# addcmul

提交团队: 赛诺信致软件(北京)技术有限公司
提交者: ciknife


## 算子实现介绍

实现方式：
- 属性链路：Tiling 经 GetAttrs()-&gt;GetAttrPointer&lt;float&gt;(0) 读取 value → 写入 tilingData → kernel 使用。
- Tiling：沿用前几期已 PASS 方案，UB 预算改为 8 个 buffer（3 输入 + 1 输出各双缓冲）；核数=min(硬件核数, ⌈N/1024⌉)、blockFactor 32B 对齐防核间踩踏、ubFactor 封顶 255 repeat。
- Kernel：三条 VECIN 队列 CopyIn 编排（同轮三路 DataCopy，32B 整块、尾部向上取整）；Compute 按题目提示用 Mul/Mul/Add + Duplicate：Mul(y,x1,x2) → Duplicate(x1Local, value) 复用 x1 缓冲广播标量 → Mul(y,y,x1) → Add(y,input,y)，全向量化、原地复用、无额外 UB 占用；双缓冲三段流水，尾核/空核保护。
