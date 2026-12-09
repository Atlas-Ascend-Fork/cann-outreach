# CANNBot 昇腾算子黑客松 2026 — 参赛作品

**参赛者**：meowuuu（2991322544@qq.com）
**平台**：Ascend 910B (dav-2201) / CANN 9.1.0 / AscendC
**工具链**：CANNBot（AscendC 算子开发 Agent 工作流）

本目录为 2026 昇腾算子黑客松的参赛作品与过程记录，全部代码在 910B4 工位机
真机验证，结论均附实测证据。

---

## 作品一：AddRmsNormQwen3（算子手术赛，Track 1）

`AddRmsNormQwen3/AddRmsNormQwen3_kernel_v27.asc`

Qwen3 融合残差归一化算子（x = x1 + x2; rms = sqrt(mean(x^2)+eps);
y = x * rstd * gamma）的 AscendC 单内核实现。

**优化路径**（v1 → v27，共 27 个版本，逐版本真机验证）：

- v4：块级双缓冲 Load(b+1)/Compute(b)/Store(b) + 多核按块切分
- v16：rstd 输出队列化（修复跨核竞态）+ 两步 Newton + 真双缓冲
- v22c：连续布局 + 核利用守卫
- v24：门控式小用例直通路径（cols 48-64 收益区实证）
- v27：单块直通快路径——每核 ≤1 块时绕过 TQue，3 次搬运合并 1 个
  MTE2_V 同步、3 路输出合并 1 个 V_MTE3 同步

**关键经验**：平台测试点以 K=1/10 小用例为主，固定开销（队列操作+同步）
的边际价值极高（35-52 分/μs）；"强制走旧路径"的对照实验是分离新路径
收益与构建布局噪声的关键手段。

**平台成绩**：16/16 全部 Pass；提交号 sub 1627323，得分 45.10（榜单 #37）。
`main_multicase_test.asc` 为 11 用例本地 harness（含 golden 校验）。

---

## 作品二：Softmax（向量算子生成赛）

`Softmax/kernel.asc`

K 行批量 + 双缓冲 + 32B 对齐 UB 切片的 vector 实现，本地 54/54 用例通过。
`main_multicase_test.asc` 为对应 harness。

---

## 作品三：QuantBatchMatmulV3Pertoken（W8A8 动态量化 batch matmul）

双内核架构（同 stream 顺序发射）：

- 内核 1（cube）：`Matmul<int8,int8,int32>` → `IterateAll(GlobalTensor<int32_t>)`
  写 GM scratch（L0C→GM 直写是本工具链唯一可用出路，fixpipe v2 的
  `copy_matrix_cc_to_cbuf` 不接受 `__cbuf__ half*`）
- 内核 2（vector）：nChunk=2048 分块读回 → Cast fp32 → ×scale[n]
  ×pertoken[m] → Cast fp16 → 写 y

Host 侧完成 shape 解析（transpose 影响 M/K/N 取法）、batch 广播
（≤5 维右对齐）、tiling 生成、双 launch。17 用例 harness 已就绪。

**当前状态**：cube 装载/累加通路仍在攻坚中（E2 单点诊断已把问题从
"布局错"修正为"装载/累加通路错"），反量化内核与 harness 已验证可靠。
本作品尚在完善中，未纳入本次提交的源码。

---

## 复现方式

```bash
# VM（910B / CANN 9.1.0）
cp -f main_multicase_test.asc main.asc   # CMake 只编 main.asc
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd build && cmake .. && make -B -j4      # 必须 make -B：VM 时钟跳变会
                                         # 让普通 make 静默跳过重建
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64
./sample
```
