# Challenge 13 · LeakyReLU（Ascend C / 开源仓规范化算子）

- 提交账号：`ududhbsbj`（个人开发者）
- 提交邮箱：`zzt123456756@qq.com`
- 目标硬件：Ascend 910B（`ascend910b`）
- 数据类型：FP32 / FP16，ND，判题 shape `(8, 2048)`
- 属性：`negative_slope`（alpha，参考值 0.01）

## 实现说明

基于官方 `Template/code_add` 工程骨架，**独立**完成 LeakyReLU 单输入 + 标量属性算子：

`y[i] = max(x[i], 0) + alpha * min(x[i], 0)`

1. **属性链路**（本期新增知识点）：`op_host/leakyrelu_def.cpp` 用
   `this->Attr("negative_slope").Float()` 注册属性 → `leakyrelu_tiling.cpp` 用
   `context->GetAttrs()->GetAttrPointer<float>(0)` 读取并判空 → 写入
   `LeakyreluTilingData.negativeSlope` → kernel 侧经 tilingData 取用。
2. **OpDef / InferShape**：单输入 x、单输出 y，同 dtype 同 shape；InferShape
   对空输入/空输出显式返回 `GRAPH_FAILED`，不静默上报成功。
3. **Tiling**：按 dtype 用 `ASCENDC_TPL_SEL_PARAM` 选择模板实例；总元素数用
   uint64 累乘并做零/溢出校验；按 32B 对齐粒度自适应分核（`SetBlockDim`），
   workspace 显式为 0。
4. **Kernel**：`CopyIn → Compute → CopyOut` 三段式 + `TQue` 双缓冲；Compute 用
   `Duplicate` 分别构造 0 与 alpha 向量，配 `Max / Min / Mul / Add` 完成复合计算。
   `zeroBuf` / `slopeBuf` / `negBuf` 各自独立，避免 buffer 复用带来的同步隐患。
5. **精度与数据鉴别力**：UT 输入覆盖正、负、零、正负零、`1e-4`、`-1e4` 交替，
   逐元素与 CPU golden 比对；examples 里做 D2H 回拷 + 逐元素最大绝对误差校验。

## 验证边界（如实标注）

- 本仓库提交的是**源码与工程**；平台 CANNJudge 的 `PASS` 由官方判题环境产出，
  这里不填写任何未实跑的验证编号、不编造编译或上板结果。
- 本地已做：算子语义的 CPU 数值参考实现比对、源码静态一致性检查、UT 用例设计。
- 未做（无 NPU / 无对应 CANN 工具链）：`build.sh` 全量编译、aclnn 样例上板运行、
  kernel UT 在 tikicpulib 上执行。这些由官方判题环境完成。

## 目录

`code/exercises/`：`op_host/`（def / infershape / tiling）、`op_kernel/`（kernel + tiling 结构）、
`examples/`（两段式 ACLNN 调用 + 精度校验）、`samples/`（case / golden / 生成校验）、
`tests/ut/`（host tiling UT + kernel UT）、`build.sh`、`CMakeLists.txt`。
