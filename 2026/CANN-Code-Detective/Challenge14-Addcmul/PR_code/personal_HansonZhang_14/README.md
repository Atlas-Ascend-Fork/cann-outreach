# 个人开发者

## 团队信息

- 提交者: HansonZhang
- 身份: 个人开发者
- 单位: 个人

## 成员

- HansonZhang (HansonZhang): 提交者

## 本期提交说明

- 期号：代码侦探第 14 期（Challenge 14 · Addcmul）
- 算子：三输入组合计算算子 `Addcmul`，
  `y[i] = input[i] + value * x1[i] * x2[i]`，`value` 为标量属性（默认 1.0）
- 目录：`code/exercises/`（官方初始模板工程 + 本人补全的文件）
- ★ 本期两个特色：
  1. **系列首个三输入算子**：三条 `TQue<VECIN>` 队列的 InitBuffer 分配、
     CopyIn 中三次 `AllocTensor → DataCopy → EnQue` 编排、Compute 中按序 DeQue 并统一
     FreeTensor；四条 `GlobalTensor`（三输入 + 一输出）按同一口径用 `GetBlockIdx()`
     设置每核 GM 起始地址。
  2. **属性 `value` 的下发链路**：
     `op_host/addcmul_def.cpp`（`this->Attr("value").Float()` 注册）
     → `op_host/addcmul_tiling.cpp`（`context->GetAttrs()->GetAttrPointer<float>(0)` 读出）
     → `op_kernel/addcmul_tiling_data.h`（`AddcmulTilingData::value`）
     → `op_kernel/addcmul.h`（`Init()` 读出、`Compute()` 使用）。
- 补全范围：
  - `op_kernel/addcmul_tiling_data.h`：新增 `float value` 属性字段
    （+`uint32_t reserved` 占满结构体尾部填充，见文件头注释）
  - `op_kernel/addcmul.h`：`Init` / `CopyIn` / `Compute` / `CopyOut` / `Process` 全部实现
  - `op_host/addcmul_tiling.cpp`：totalNum / blockFactor / ubFactor / blockDim 计算 +
    属性读取与下发 + tilingKey 选择
  - `op_host/addcmul_infershape.cpp`：形状推导（输出同 shape + 三输入一致性校验）
- **官方单测的两处同步修改**（均为该文件自带 TODO 明文要求的动作，详见 PR 正文）：
  - `tests/ut/op_host/test_addcmul_tiling.cpp`：`expectTilingData` 占位串 `"0 1 0 "`
    按真实 tiling 更新为 `"16384 256 256 1056964608 "`（文件内 TODO 原文：修改 tiling
    逻辑后请更新）
  - `tests/ut/op_kernel/test_addcmul.cpp`：为新增的 `value` 字段补一行 fixture 赋值
    （文件内 TODO 原文：修改 TilingData 结构后请更新字段名和赋值）。
    **只补输入构造，未改任何断言。**
- 其余文件（`op_host/addcmul_def.cpp`、`op_kernel/addcmul.cpp`、
  `op_kernel/addcmul_tiling_key.h`、`examples/**`、`samples/**`、构建脚本、
  `tests/ut/common/**` 等）**逐字节未改**。
- 输入输出：input / x1 / x2 → y，shape (8, 2048)，支持 float32 / float16，ND 格式
- 验证：见 PR 正文「## 验证说明」一节（**本机无 NPU，未做实机验证，如实说明**）
