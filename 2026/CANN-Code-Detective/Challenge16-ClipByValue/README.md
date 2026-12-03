# Challenge 16 · ClipByValue —— 数值裁剪算子

## 题目背景

数值裁剪（Clamp/ClipByValue）是防止数值溢出与梯度爆炸的基础手段：`y = max(min(x, clip_value_max), clip_value_min)`，在梯度裁剪、激活限制、数值稳定性处理中大量出现。

本题为开源仓规范化算子开发：基于 Ascend C 在昇腾 NPU 上完成 ClipByValue 算子的 Tiling 函数（op_host 侧）与核函数实现（op_kernel 侧）。本题与挑战 14 同为三输入结构，复习三条 VECIN 队列的编排；kernel 内复用挑战 13 的 `Min/Max` 指令连续两次裁剪即可，输出 Tensor 可复用为中间结果，无需属性与临时 Tensor。

## 算子描述

| 项目 | 说明 |
| :--- | :--- |
| 输入 | `x`、`clip_value_min`、`clip_value_max`：float32 / float16 张量，ND 格式，形状 `(8, 2048)` |
| 输出 | `y`：与输入同 dtype、同形状 |
| 计算 | `y[i] = max(min(x[i], clip_value_max[i]), clip_value_min[i])` |

## 涉及知识点

本题覆盖 Ascend C 开源仓算子开发的核心知识点：

- **开源仓工程结构**：`op_host`（算子注册 / 形状推导 / Tiling）、`op_kernel`（核函数）、`tests/ut`（单元测试）、`examples`（aclnn 调用示例）
- **三输入队列管理（复习挑战 14）**：三条 `TQue<VECIN>` 队列的 InitBuffer 分配、CopyIn 三连 DataCopy、Compute 按序 DeQue/FreeTensor
- **Tiling 函数**（`ClipByValueTilingFunc`）：获取输入 dtype → `ASCENDC_TPL_SEL_PARAM` 按 tilingKey 选择模板实例 → shape 各维相乘得到 `totalLength` → 设置 `tileNum` → `SetBlockDim` 配置启动核数 → 配置 workspace
- **核函数入口**：`__global__ __aicore__` 声明、`REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT` 解析 tiling 数据
- **Vector 编程范式**：`CopyIn → Compute → CopyOut` 三段式流水线
- **多核数据切分**：`blockLength = totalLength / GetBlockNum()`，三个输入与一个输出均按 `GetBlockIdx()` 设置每核 GM 起始地址
- **裁剪指令（复习挑战 13）**：`Min`（上界裁剪）+ `Max`（下界裁剪），输出 Tensor 复用作中间结果，无需 TBuf
- **性能优化**：调整 `tileNum`、`BUFFER_NUM = 2` 实现 Double Buffer 双缓冲

## 代码编写

1. 用 AtomGit 账号登录 [CANNJudge 平台](https://cannjudge.cn/home)
2. 加入《代码侦探》小组，完成 [Lesson16_clipbyvalue](https://cannjudge.cn/cann_code_detective/challenge16-clipbyvaluecustom) 答案编写，操作详见 [gitcode 讨论 #287](https://gitcode.com/org/cann/discussions/287)
3. 通过平台验证并提交 PR

特别注意：

- ✅ 通过验证集：提交代码后验证通过显示 "PASS"
- ✅ 提交开源仓：填写邮箱、学校/企业代码缩写（后续作为目录，只支持英文、数字、下划线）、学校/企业全称、个人英文标识（gitcode 用户名去掉 @，例如"wx234234234"），按照指引创建令牌并签署 CLA

## 推荐学习路径

1. 先学习 [Ascend C 算子编程基础（第 2 章）](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/ascendc_operator_development/02_AscendC_basic)，掌握核函数开发与 Vector 编程范式
2. 再学习 [开源仓算子开发（第 6 章）](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.03_operator_development_based_on_opensource_repo.ipynb)，掌握开源仓工程结构与 Tiling 开发
3. 复盘挑战 13（LeakyRelu 的 Min/Max）与挑战 14（Addcmul 的三队列），本题是两者的组合应用
