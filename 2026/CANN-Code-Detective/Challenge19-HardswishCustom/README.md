# Challenge 19 · HardswishCustom —— 分段线性近似激活算子

## 题目背景

本题要求基于 Ascend C 编程语言进行开源仓规范化算子开发，在昇腾 NPU 硬件上实现 HardswishCustom 激活算子。HardswishCustom 用分段线性函数近似 Swish，避免了 Sigmoid 的指数开销，是 MobileNetV3、YOLO 系列的常用激活。本题全程只有加、乘与裁剪三类指令，不涉及超越函数，重点在于多步复合的顺序编排与输出缓冲的复用。

## 算子描述

| 项目 | 说明 |
| :--- | :--- |
| 输入 | `x`：float32 / float16 张量，ND 格式，形状 `(8, 2048)` |
| 输出 | `y`：与输入同 dtype、同形状 |
| 计算 | `y = x * clamp(x + 3, 0, 6) / 6` |

## 涉及知识点

- **开源仓工程结构**：`op_host` 注册 / Tiling、`op_kernel` 核函数、`tests/ut`、`examples`
- **Tiling 函数**：dtype → `totalLength` → `tileNum` → `SetBlockDim`
- **本期要点**：`Adds(3)` → `Max` / `Min` 裁剪到 [0, 6] → `Mul` → `Muls(1/6)` 四步串联
- **缓冲复用**：输出 Tensor 复用为中间结果，减少额外 TBuf 占用
- **性能优化**：常量广播复用，Double Buffer

## 代码编写

1. 用 AtomGit 账号登录 [CANNJudge 平台](https://cannjudge.cn/home)
2. 加入《代码侦探》小组，完成 [Challenge19_HardswishCustom](https://cannjudge.cn/cann_code_detective/challenge19-hardswishcustom) 答案编写，操作详见 [gitcode 讨论 #287](https://gitcode.com/org/cann/discussions/287)
3. 通过平台验证并提交 PR

特别注意：

- ✅ 通过验证集：提交代码后验证通过显示 "PASS"
- ✅ 提交开源仓：填写邮箱、学校/企业代码缩写（后续作为目录，只支持英文、数字、下划线）、学校/企业全称、个人英文标识（gitcode 用户名去掉 @，例如"wx234234234"），按照指引创建令牌并签署 CLA

## 推荐学习路径

1. 先学习 [Ascend C 算子编程基础（第 2 章）](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/ascendc_operator_development/02_AscendC_basic)，掌握核函数开发与 Vector 编程范式
2. 再学习 [开源仓算子开发（第 6 章）](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.03_operator_development_based_on_opensource_repo.ipynb)，掌握开源仓工程结构与 Tiling 开发
3. 对照 `Max` / `Min` 的用法，把裁剪区间写死为 [0, 6]，体会"加常数 → 裁剪 → 乘 → 乘常数"的指令串联。
