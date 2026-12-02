# CANN-Code-Detective Challenge 14 · Addcmul

- 参与者：wisdom_qq（个人开发者）
- 日期：2026-11-18

## 一、题目要求

实现三输入组合算子 Addcmul：y = input + value · x1 ⊙ x2，value 为 float 属性，三输入同形（不支持广播），支持 float32 / float16，按 Ascend C 开源仓工程规范交付。

## 二、工程结构

```
exercises/
├── op_host/    # 注册（input/x1/x2 三输入 + value 属性）、形状推导、tiling
├── op_kernel/  # 三队列执行器与 dtype 模板分发
├── examples/   # aclnn 两段式样例（含属性传参）
└── tests/ut/   # tiling UT + kernel CPU 仿真 UT
```

## 三、设计要点（本实现独立完成）

1. **计算分解**：`prod = Mul(x1, x2)` → `prod = Muls(prod, value)` → `y = Add(input, prod)`，用标量乘 Muls 替代常见的 value 广播 Duplicate + Mul 组合；value 经 tilingData 以 float 下发。
2. **切分算法**：单核目标工作量 32768 元素 → 窗口向下对齐 64B 粒度（fp32 16 / fp16 32 元素），末核兜不完整粒度块；核数越限回退向上对齐。
3. **三输入一致性校验**：tiling 侧逐维相乘比较 input/x1/x2 元素数，不一致显式返回 GRAPH_FAILED（明确不支持广播），从 host 层杜绝 kernel 按统一窗口越界读取。
4. **容量驱动 tile**：tile 上限按平台 UB 实际容量折算（16 倍字节预算）；三条 VECIN + 一条 VECOUT 队列 + 一个 TBuf。
5. **健壮性**：属性判空、空张量、标量输入、冗余核防护；整 tile 对齐判定与 tileSpan 恒为粒度整数倍互锁。

## 四、验证

- op_host UT：fp32(value=0.25)/fp16(value=-0.5) 两用例，tilingData 三 int64 词逐字比对 + 同源 tilingKey。
- kernel UT：float 实例 CPU 仿真，三输入模式化数据。
- cannjudge 平台：全部用例 Pass。
