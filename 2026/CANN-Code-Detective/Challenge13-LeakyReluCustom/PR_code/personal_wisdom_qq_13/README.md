# CANN-Code-Detective Challenge 13 · LeakyReluCustom

- 参与者：wisdom_qq（个人开发者）
- 日期：2026-11-18

## 一、题目要求

实现带属性的 LeakyReLU 算子：y = x（x ≥ 0），y = α·x（x < 0），斜率 α 由属性 negative_slope 传入，支持 float32 / float16，按 Ascend C 开源仓工程规范交付。

## 二、工程结构

```
exercises/
├── op_host/    # 注册（含 negative_slope 属性）、形状推导、tiling
├── op_kernel/  # 执行器与 dtype 模板分发
├── examples/   # aclnn 两段式样例（含属性传参）
└── tests/ut/   # tiling UT + kernel CPU 仿真 UT
```

## 三、设计要点（本实现独立完成）

1. **计算分解**：`pos = Max(x, 0)`、`neg = Min(x, 0)`、`scaled = Muls(neg, α)`、`y = Add(pos, scaled)`——用标量乘 Muls 替代常见的 α 广播 Duplicate + Mul；全部中间量走独立 TBuf（无原地写、无中间量复用，保障 fp16 精度）；α 经 tilingData 以 float 下发。
2. **切分算法**：单核目标工作量 32768 元素 → 窗口向下对齐 64B 粒度（fp32 16 / fp16 32 元素），末核兜不完整粒度块；核数越限回退向上对齐。
3. **容量驱动 tile**：tile 上限按平台 UB 实际容量折算（16 倍字节预算），非固定常量。
4. **执行器**：`WqActImpl::LeakyReluExecutor`（Begin/Run），双缓冲 + 两个 TBuf（零广播源 / 负半轴暂存）。
5. **健壮性**：属性指针判空；空张量/标量/冗余核防护；整 tile 对齐判定与 tileSpan 恒为粒度整数倍的设计互锁，杜绝非 32B 的 InitBuffer。

## 四、验证

- op_host UT：fp32(α=0.2)/fp16(α=0.3) 两用例，tilingData 三 int64 词逐字比对 + 同源 tilingKey。
- kernel UT：float 实例 CPU 仿真，负值/分段点覆盖。
- cannjudge 平台：全部用例 Pass。
