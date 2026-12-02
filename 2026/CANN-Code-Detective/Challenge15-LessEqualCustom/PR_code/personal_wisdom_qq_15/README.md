# CANN-Code-Detective Challenge 15 · LessEqual

- 参与者：wisdom_qq（个人开发者）
- 日期：2026-11-25

## 一、题目要求

实现 LessEqual 比较算子：`y = (x1 <= x2)`，逐元素比较并输出 bool（1 字节/元素）。输入 x1/x2 为 float32 / float16，形状 (8, 2048)，ND 格式。本题是系列首个**输出类型与输入不同**的算子，要求按 Ascend C 开源仓工程规范交付。

## 二、工程结构

```
exercises/
├── op_host/    # 算子注册（y 注册为 ge::DT_BOOL）、形状推导、tiling
├── op_kernel/  # Compare + Select + Cast 数据通路与 dtype 模板分发
├── examples/   # aclnn 两段式样例
├── samples/    # npu 用例与参考实现（float64 中间比较）
└── tests/ut/   # tiling UT + kernel CPU 仿真 UT
```

## 三、设计要点（本实现独立完成）

1. **异构输出数据通路**：`Compare(CMPMODE::LE)` 产 uint8 位掩码（8 元素/字节）→ `Select(VSEL_TENSOR_SCALAR_MODE)` 在 half 域展开为 1.0f/0.0f（Atlas A2 上 Select 仅支持 half/float，故以 half 作中间域）→ `Cast(half→uint8, CAST_RINT)` 得干净 0/1 字节。输出队列 `InitBuffer` 按 `sizeof(uint8_t)` 分配，`GlobalTensor<uint8_t>` 独立寻址。
2. **向量流水同步**：Compare/Select/Cast 均按 256 元素对齐的 count 执行（多算部分不写出），每个向量 API 之后显式 `PipeBarrier<PIPE_V>()`，消除掩码写读竞争（首轮实测缺屏障时出现 0.59% 竞态错位）。
3. **切分算法**：单核目标工作量 32768 元素 → 窗口向下对齐 256 元素粒度（同时覆盖 bool 输出 32B 对齐与 count 对齐）→ 越限回退向上对齐 → tile 按 UB 实际容量折算（16×sizeof(T) 字节预算，含掩码/常量/Select 中间张量）。
4. **x1/x2 一致性校验**：tiling 侧逐维相乘比较两输入元素数，不一致显式返回 GRAPH_FAILED（明确不支持广播），从 host 层杜绝 kernel 按统一窗口越界读取。
5. **搬运鲁棒性**：对齐段走 DataCopy 快路径，未对齐段回退 DataCopyPad（CANN 9.0.0 的 `DataCopyPadExtParams` 无 `padValue` 成员）；冗余核 / 空张量防护。
6. **NaN 语义**：NaN 参与比较恒为 false，与 `torch.less_equal` 一致，由 Compare 指令硬件语义直接保证。

## 四、验证

- op_host UT：tilingData 三 int64 词 + tilingKey 用例。
- kernel UT：CPU 仿真用例。
- cannjudge 平台：fp32 / fp16 两用例全部 Pass（precision_ratio = 1，fp32 5.75 ms / fp16 5.04 ms）。
