# 个人开发者

## 团队信息

- 提交者: skytosky
- 身份: 个人开发者
- 单位: 个人

## 成员

- skytosky (skytosky): 提交者

## 本期提交说明

- 期号：代码侦探第 13 期（Challenge 13 · LeakyReLU Custom）
- 算子：逐元素 LeakyReLU 激活算子 `Leakyrelu`，
  `y[i] = max(x[i], 0) + negative_slope * min(x[i], 0)`
- 目录：`code/exercises/`（官方初始模板工程 + 补全的实现文件）
- ★ 本期特色：**首次引入算子属性 `negative_slope`**，
  下发链路为 `op_host/leakyrelu_def.cpp`（注册属性）
  → `op_host/leakyrelu_tiling.cpp`（`context->GetAttrs()->GetAttrPointer<float>(0)` 读出）
  → `op_kernel/leakyrelu_tiling_data.h`（`LeakyreluTilingData::negativeSlope`）
  → `op_kernel/leakyrelu.h`（`Init()` 读出、`Compute()` 使用）
- 补全范围（4 个文件）：
  - `op_kernel/leakyrelu_tiling_data.h`：新增 `float negativeSlope` 属性下发字段
  - `op_host/leakyrelu_tiling.cpp`：dtype 选择 tilingKey（`ASCENDC_TPL_SEL_PARAM`）、
    属性读取与下发、totalLength 计算、`TILE_NUM = 8`、`SetBlockDim(8)`、workspace 配置
  - `op_kernel/leakyrelu.h`：`Init` / `CopyIn` / `Compute` / `CopyOut` / `Process` 全部实现。
    `BUFFER_NUM = 2` 双缓冲；复合计算 `Duplicate(0) → Max → Min → Duplicate(α) → Mul → Add`；
    两块 `TBuf<VECCALC>` 临时 Tensor 复用（先广播 0/后复用为 α）
  - `op_kernel/leakyrelu.cpp`：实例化 `NsLeakyrelu::Leakyrelu<DT_X>` 并调用 `Init` / `Process`
- UT 说明：`tests/ut/op_kernel/test_leakyrelu.cpp` 与 tilingData 字段定义、
  op_host TILE_NUM 口径保持一致，无需其他改动
