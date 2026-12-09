# clipbyvalue

提交团队: 赛诺信致软件(北京)技术有限公司
提交者: ciknife


## 算子实现介绍

实现方案：双路径 Kernel

路径一：固定直线快路径（甜点形状专用，16384 元素）

运行时判据 totalNum==16384 &amp;&amp; blockFactor==2048 &amp;&amp; GetBlockNum()==8 命中后进入 8 核 × 2048 单发直线执行，无循环、无流水同步：

- 静态 UB 布局：LocalTensor(TPosition, offset, count) 手工排布 3 入（VECIN）+ 1 出（VECOUT），相邻区让出 256B 避免 MTE2/MTE3 同区读写竞争；完全绕开 TPipe/TQue，省掉 InitBuffer / EnQue / DeQue 的全部固定开销——小数据量场景该开销占比显著；
- 多 burst 整块搬运：DataCopyParams{8, blockLen} 一条指令描述 8 个相邻 burst（fp32 一次 8KB / fp16 一次 4KB），减少 MTE2 指令数；
- 计算链仅 2 条向量指令：Min(x, x, clipMax) 上界裁剪（dst==src0 完全重叠原地合法）→ Max(y, x, clipMin) 下界裁剪写输出区，无 TBuf、无临时 Tensor；
- 手工最小同步：固定 event ID（EVENT_ID0/ID2，避开保留段）的 SetFlag/WaitFlag（MTE2_V → V_MTE3）两对，无多余屏障。

路径二：通用双缓冲流水（任意 shape 兜底）

判据未命中时回落到标准三段式流水：

- 4 条 TQue（3×VECIN + 1×VECOUT）、BUFFER_NUM=2 双缓冲，CopyIn→Compute→CopyOut 跨迭代由 MTE2/Vector/MTE3 并行重叠；
- 混合拷贝：32B 对齐段走 DataCopy 快路径，非对齐尾段走字节精确 DataCopyPad（DataCopyExtParams{1, bytes, 0, 0, 0}），不越界读 GM、无需填脏尾；
- 健壮性：空核/尾核保护（blockLength==0 时 Init/Process 早退）、buffer 按 32B 数据块向上取整分配。

精度

Min/Max 为精确选择指令（无舍入），fp16/fp32 均在自身 dtype 域计算，与 golden 逐位一致，零精度风险；tilingKey 按 dtype 分派 half/float 实例（MODE_0/MODE_1）。

Tiling 实现

- 核数策略（真机扫描定档）：cores = min(coreNum, ⌈totalNum / WORKLOAD_PER_CORE⌉)，WORKLOAD_PER_CORE=2048，blockFactor 按 256 元素对齐。judge 形状 (8,2048)=16384 元素 → 8 核 × 2048，与 kernel 固定快路径判据严格对齐；SetBlockDim(useCoreNum) 与实际切分一致，避免空核启动。
- UB 预算按三输入精确建模：4 队列 × 双缓冲 = 8 buffer，另计高阶 API scratch 裕量（fp32 40B/元素、fp16 24B/元素），并受 255-repeat 上限（255×256B/typeSize）与 UB 预留双重约束取小；下发 totalNum / blockFactor / ubFactor。
- 调优过程：真机四点扫描（32 核满核 13.95μs → 1 核深流水 5.84 → 2 核×4096 tile 4.96 → 8 核静态直线单发），确认小数据三输入算子的主要开销是每核固定成本与核间 skew；kernel 换用静态直线结构后每核固定开销趋零，最优核数由 2 核右移至 8 核，最终定档 8 核 × 2048。

验证

- judge 实测：全部测试点 PASS，输出错误占比 0.00%（tp1 fp32 / tp2 fp16）。
- 本地验证：clang 语法检查（host C++11 / kernel C++17）+ mock 功能仿真（ASan）共 6 配置 × 8 形状全 PASS：覆盖固定直线路径（fp32 / fp16 / min&gt;max 退化）与通用流水路径（2M 大 shape、非对齐尾块、单元素、±0、相等边界），零误差、无越界。
