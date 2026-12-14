# Challenge 18 · Gelu —— tanh 近似的全链路复合激活算子

## 题目背景

Gelu（Gaussian Error Linear Unit）以标准正态分布的累积函数平滑门控输入，是 BERT、GPT 等预训练模型的标准激活。工程实现普遍采用 tanh 近似公式：`y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`，在精度损失可接受的情况下将超越函数化为多项式 + tanh。

本题为开源仓规范化算子开发：基于 Ascend C 在昇腾 NPU 上完成 Gelu 算子的 Tiling 函数（op_host 侧）与核函数实现（op_kernel 侧）。本题是系列中**计算链最长的单输入算子**：三次多项式展开、`Tanh`、多次 `Mul/Add` 全链路复合，常量向量（0.044715 / sqrt(2/pi) / 1 / 0.5）在一块临时 Tensor 上依次复用，是激活家族的收官综合题。

## 算子描述

| 项目 | 说明 |
| :--- | :--- |
| 输入 | `x`：float32 / float16 张量，ND 格式，形状 `(8, 2048)` |
| 输出 | `y`：与输入同 dtype、同形状 |
| 计算 | `y[i] = 0.5 * x[i] * (1 + tanh(0.7978845608 * (x[i] + 0.044715 * x[i]^3)))` |

## 涉及知识点

本题覆盖 Ascend C 开源仓算子开发的核心知识点：

- **开源仓工程结构**：`op_host`（算子注册 / 形状推导 / Tiling）、`op_kernel`（核函数）、`tests/ut`（单元测试）、`examples`（aclnn 调用示例）
- **Tiling 函数**（`GeluTilingFunc`）：获取输入 dtype → `ASCENDC_TPL_SEL_PARAM` 按 tilingKey 选择模板实例 → shape 各维相乘得到 `totalLength` → 设置 `tileNum` → `SetBlockDim` 配置启动核数 → 配置 workspace
- **核函数入口**：`__global__ __aicore__` 声明、`REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT` 解析 tiling 数据
- **Vector 编程范式**：`CopyIn → Compute → CopyOut` 三段式流水线
- **多核数据切分**：`blockLength = totalLength / GetBlockNum()`，`SetGlobalBuffer` 按 `GetBlockIdx()` 设置每核 GM 起始地址
- **全链路复合计算**：`Mul`（x³）→ `Duplicate`（常量广播）→ `Mul/Add`（多项式）→ `Tanh`（复习挑战 08）→ `Mul`（加权），共约 12 条指令、两块 `TBuf<VECCALC>` 临时 Tensor 交替复用
- **常量管理（本期新增）**：`constexpr` 常量经 `static_cast<DT_X>` 适配模板类型；常量广播向量在一块 TBuf 上依次复用，控制 UB 占用
- **性能优化**：调整 `tileNum`、`BUFFER_NUM = 2` 实现 Double Buffer 双缓冲

## 代码编写

1. 用 AtomGit 账号登录 [CANNJudge 平台](https://cannjudge.cn/home)
2. 加入《代码侦探》小组，完成 [Lesson18_gelu](https://cannjudge.cn/cann_code_detective/challenge18-gelucustom) 答案编写，操作详见 [gitcode 讨论 #287](https://gitcode.com/org/cann/discussions/287)
3. 通过平台验证并提交 PR

特别注意：

- ✅ 通过验证集：提交代码后验证通过显示 "PASS"
- ✅ 提交开源仓：填写邮箱、学校/企业代码缩写（后续作为目录，只支持英文、数字、下划线）、学校/企业全称、个人英文标识（gitcode 用户名去掉 @，例如"wx234234234"），按照指引创建令牌并签署 CLA

## 推荐学习路径

1. 先学习 [Ascend C 算子编程基础（第 2 章）](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/ascendc_operator_development/02_AscendC_basic)，掌握核函数开发与 Vector 编程范式
2. 再学习 [开源仓算子开发（第 6 章）](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.03_operator_development_based_on_opensource_repo.ipynb)，掌握开源仓工程结构与 Tiling 开发
3. 复盘挑战 08（Tanh 的 exp 复合）与挑战 17（Silu 的两步复合），本题是“多项式 + tanh + 加权”的完整收官
