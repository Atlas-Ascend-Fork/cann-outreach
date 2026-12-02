# CANN-Code-Detective Challenge 11 · SqrtCustom

- 参与者：wisdom_qq（个人开发者）
- 日期：2026-11-18

## 一、题目要求

实现逐元素开方算子 Sqrt：对输入张量 x 的每个元素求平方根，输出 y[i] = √x[i]（要求 x[i] ≥ 0），支持 float32 与 float16 两种精度，按 Ascend C 开源仓工程规范组织算子包。

## 二、工程结构

```
challenge11_sqrtcustom/
├── op_host/    # 算子注册、形状推导、tiling 计算
├── op_kernel/  # device 侧执行器与模板分发
├── examples/   # aclnn 两段式调用样例
└── tests/ut/   # op_host tiling UT 与 kernel CPU 仿真 UT
```

## 三、设计要点（本实现独立完成）

1. **两级切分**：host 侧按"单核目标工作量 32768 元素"决定启动核数，单核窗口跨度向下对齐到 64B 搬运粒度（fp32 16 元素 / fp16 32 元素），不完整粒度块由末核兜底；对齐后若核数超出平台上限则回退为向上对齐。
2. **容量驱动的 tile**：单次 UB 往返上限由平台 UB 实际容量折算（预留 16 倍字节预算），不使用固定常量。
3. **执行器结构**：`WqSqrtImpl::SqrtExecutor` 以 `Begin/Run` 两段式组织，核内按 tile 步进循环，整 tile 走对齐 DataCopy、末批走 DataCopyPad 精确回写。
4. **模板分发**：tilingKey 由 `ASCENDC_TPL_SEL_PARAM` 按 dtype 自动生成，float / float16 各编译一个实例。
5. **边界防护**：空张量、标量输入（0 维 shape 按 1 元素）、多余核空转均有处理。

## 四、验证

- op_host UT：2 个用例（fp32/fp16），tilingData 按 int64 逐字比对，期望 tilingKey 与实现同源计算。
- kernel UT：CPU 仿真直跑 float 实例，输出与 golden 用 compare_data.py 比对。
- cannjudge 平台：全部用例 Pass。
