# CANN-Code-Detective Challenge 12 · AbsCustom

- 参与者：wisdom_qq（个人开发者）
- 日期：2026-11-18

## 一、题目要求

实现逐元素绝对值算子 Abs：y[i] = |x[i]|，支持 float32 / float16，按 Ascend C 开源仓工程规范交付完整算子包。

## 二、工程结构

```
challenge12_abscustom/
├── op_host/    # 注册、形状推导、tiling
├── op_kernel/  # 执行器与 dtype 模板分发
├── examples/   # aclnn 两段式样例
└── tests/ut/   # tiling UT + kernel CPU 仿真 UT
```

## 三、设计要点（本实现独立完成）

1. **复合计算路径**：不使用内建 Abs 指令，改用 `neg = Muls(x, -1)` + `y = Max(x, neg)` 复合得到绝对值（额外占用一个 TBuf 镜像缓冲）。
2. **切分算法**：单核目标工作量 32768 元素 → 窗口跨度向下对齐 64B 粒度（fp32 16 元素 / fp16 32 元素），末核吸收不完整粒度块；核数越限时回退向上对齐。
3. **容量驱动 tile**：tile 上限 = min(核窗口, UB 实际容量 / 16 倍预算折算)，非固定常量。
4. **执行器**：`WqAbsImpl::AbsExecutor`，Begin/Run 两段式；整 tile 对齐 DataCopy，末批 DataCopyPad 精确回写。
5. **边界**：空张量、标量（0 维视作 1 元素）、±0 与冗余核均有防护。

## 四、验证

- op_host UT：fp32/fp16 两用例，tilingData int64 逐字比对 + 同源 tilingKey 断言。
- kernel UT：float 实例 CPU 仿真，含 ±0 与正负交替输入。
- cannjudge 平台：全部用例 Pass。
