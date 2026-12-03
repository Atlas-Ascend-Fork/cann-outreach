# op_01_sub

提交团队: 中国电信股份有限公司研究院
提交者: gaoxiangkevin


## 算子实现介绍

1. 多核按 512B 单元均衡切分 — kernel.asc:229-248
    - host 用 availableCoreNum 动态定核；以 512B 对齐单元（fp32=128 元素、fp16=256 元素）均分，前
  extraUnits 个核多领一个单元，末核吸收不足一个单元的余数。
    - 每个核 GM 起始地址恒为 512B 对齐；已用 Python 模型对 1、127、128、511、16384、16385、10⁹+7
  等规模验证：区间连续、无重叠、无遗漏。
  2. 真正的双缓冲流水 — kernel.asc:86-120
    - 预热 tile0；循环内先 CopyIn(i+1) 再 Compute(i)/CopyOut(i)，使 MTE2 与 Vector、MTE3
  稳态重叠；尾块也提前预取。
    - 队列深度 BUFFER_NUM=2 与手动预取配合，避免样例中"开了 2 buffer 却当成 1 用"的问题。
  3. 按字节定义 tile，而非按元素 — kernel.asc:44,52-53
    - 固定 16KB/UB tile（fp32=4096、fp16=8192 元素），处于高效 DMA 区间；3 队列 × 2 缓冲 × 16KB =
  96KB，仅占 910B 约 192KB 可用 UB 的一半，留足余量。
  4. 主路径无对齐分支 / 仅尾块走 Pad — kernel.asc:123-143,158-172
    - 满 tile 的字节数恒为 32B 整数倍，走廉价 DataCopy；只有单个尾部 tile 在非 32B 对齐时走
  DataCopyPad。
    - 所有搬运起始地址仍为 512B 对齐（tile 边界是 tile 字节数的整数倍），Pad 只处理长度不对齐。
  5. API 对齐参考样例的 CANN 9.0 写法：TQue&lt;AscendC::QuePosition::VECIN/VECOUT, 2&gt;（原 TPosition
  改为参考样例使用的 QuePosition）；Process 显式区分"整 tile 循环 + 尾块"。

  流水分析结论

  - Step 1 Tiling：单核内 UB split = 16KB tile；核间按 512B 单元均匀切分。
  - Step 2（卡间）/ Step 3（核间同步）：sub 为纯 elementwise，无通信、无跨核同步，跳过。
  - Step 4 单核流水：elementwise 属典型访存 Bound（算术强度 &lt;2
  FLOPs/byte）。已具备双缓冲、连续对齐大块搬运、无尾块污染主路径；对当前 8×2048 样例（总量 64KB，单核
  &lt;1 个 tile）实际由启动/调度开销主导，双缓冲不构成收益也不构成损失。
