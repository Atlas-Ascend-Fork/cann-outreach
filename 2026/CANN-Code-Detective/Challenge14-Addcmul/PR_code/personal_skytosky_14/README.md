# 个人开发者

## 团队信息

- 提交者: skytosky
- 身份: 个人开发者
- 单位: 个人

## 成员

- skytosky (skytosky): 提交者

## 本期提交说明

- 期号：代码侦探第 14 期（Challenge 14 · Addcmul）
- 算子：三输入组合计算算子 `Addcmul`，
  `y[i] = input[i] + value * x1[i] * x2[i]`
- 目录：`code/exercises/`（与官方模板同构的完整开源仓工程 + 全部实现）
- ★ 本期特色：**系列首个三输入算子**，
  - 三条 `TQue<VECIN>` 队列的 `InitBuffer` 分配，`CopyIn` 中三次
    `AllocTensor / DataCopy / EnQue` 编排，`Compute` 中按序 `DeQue` 并 `FreeTensor`
  - 三输入一输出四路 Global Memory 均按 `GetBlockIdx()` 做每核切分
  - 属性 `value` 链路：`op_host/addcmul_def.cpp`（注册属性）
    → `op_host/addcmul_tiling.cpp`（`GetAttrPointer<float>(0)` 读出）
    → `op_kernel/addcmul_tiling_data.h`（`AddcmulTilingData::value`）
    → `op_kernel/addcmul.h`（`Init()` 读出、`Compute()` 使用）
- 实现要点：
  - `op_host/addcmul_tiling.cpp`：dtype 选择 tilingKey（`ASCENDC_TPL_SEL_PARAM`）、
    属性读取与下发、totalLength 计算、`TILE_NUM = 8`、`SetBlockDim(8)`、workspace 配置
  - `op_kernel/addcmul.h`：复合计算
    `Mul(x1*x2) → Duplicate(value) → Mul(×value) → Add(+input)`；
    两块 `TBuf<VECCALC>` 临时 Tensor（乘积中间结果 + value 广播）
  - `BUFFER_NUM = 2` 双缓冲
- UT 说明：`tests/ut/op_kernel/test_addcmul.cpp`（三输入 GM 分配 + tilingData 构造）、
  `tests/ut/op_host/test_addcmul_tiling.cpp`（三输入描述 + 属性注入）、
  `tests/ut/op_kernel/addcmul_data/gen_data.py`（三输入模式 golden）均已适配三输入
