# Challenge 13 · Leakyrelu —— 经典激活算子

基于 Ascend C 在昇腾 NPU 上实现的 `Leakyrelu` 算子（开源仓规范化算子开发，CANN Code Detective 第 13 期）。

## 算子说明

| 项目 | 说明 |
| :--- | :--- |
| 输入 | `x`：float32 / float16 张量，ND 格式，形状 `(8, 2048)` |
| 属性 | `negative_slope`：float，必选，负半轴斜率 α（参考值 0.01） |
| 输出 | `y`：与 `x` 同 dtype、同形状 |
| 计算 | `y[i] = max(x[i], 0) + negative_slope * min(x[i], 0)` |

LeakyReLU 是对 ReLU 的经典改进：负半轴不再置零，而是乘以一个小的斜率 α，从而缓解 ReLU 的"神经元死亡"问题。本算子是系列首个带属性的算子：属性在算子定义（op_def）中注册，由 Tiling 函数读取并写入 tilingData 下发，kernel 侧经 tilingData 取用；kernel 内部通过 `Duplicate / Max / Min / Muls / Add` 复合计算实现，需要管理临时 LocalTensor。

## 实现要点

- **属性链路**：op_def 中 `this->Attr("negative_slope").FloatAttr(REQUIRED)` 注册 → Tiling 中 `context->GetAttrs()->GetAttrPointer<float>(0)` 读取（空指针防护，缺省 0.01f）→ 写入 `LeakyreluTilingData.negativeSlope` 字段 → kernel 侧经 tilingData 使用
- **Tiling 函数**（`LeakyreluTilingFunc`）：获取输入 dtype → `ASCENDC_TPL_SEL_PARAM` 按 tilingKey 选择模板实例（float → 第 0 实例，float16 → 第 1 实例）→ shape 各维相乘得到 `totalLength` → 设置 `tileNum = 16` → `SetBlockDim(8)` 配置启动核数 → workspace 大小配置为 0
- **多核数据切分**：`blockLength = totalLength / GetBlockNum()`，输入与输出均按 `GetBlockIdx()` 设置每核 GM 起始地址
- **CopyIn → Compute → CopyOut 三段式流水线**：一条 `TQue<QuePosition::VECIN, BUFFER_NUM>` 队列 + 一条 `TQue<QuePosition::VECOUT, BUFFER_NUM>` 队列
- **复合计算指令**：`Duplicate`（0 广播）→ `Max`（正半轴 `max(x, 0)`，直接写入 VECOUT 队列的 `AllocTensor` 结果）→ `Min`（负半轴 `min(x, 0)`，写入 negBuf）→ `Muls`（`α * min(x, 0)`，原位复用 negBuf）→ `Add`（求和）。两块 `TBuf<TPosition::VECCALC>` 临时 Tensor（zeroBuf + negBuf）完成全部中间量，无需额外 cast：`Max/Min` 不产生舍入，half 输入下仅 `Muls/Add` 两次舍入，精度满足 2^-10 阈值
- **性能优化**：`tileNum` 可调、`BUFFER_NUM = 2` 实现 Double Buffer 双缓冲

## 目录结构

```
.
├── CMakeLists.txt               # 工程构建入口（package: leakyrelu_custom）
├── build.sh                     # 编译运行脚本（支持 -u UT / -e example）
├── op_host/                     # host 侧
│   ├── leakyrelu_def.cpp        # 算子注册（1 输入 1 输出 + negative_slope 属性）
│   ├── leakyrelu_infershape.cpp # 形状推导
│   └── leakyrelu_tiling.cpp     # Tiling 实现
├── op_kernel/                   # device 侧
│   ├── leakyrelu_tiling_data.h  # TilingData 结构（totalLength / tileNum / negativeSlope）
│   ├── leakyrelu_tiling_key.h   # 模板参数定义（DT_X: float / float16）
│   ├── leakyrelu.h              # kernel 类（VECIN/VECOUT 双队列 + 两 VECCALC 临时）
│   └── leakyrelu.cpp            # 核函数入口
├── tests/ut/                    # 单元测试（op_host tiling UT + op_kernel 仿真 UT）
├── examples/                    # aclnn 调用示例（test_aclnn_leakyrelu）
└── samples/                     # 样例数据（case.json / reference.py / sample.py）
```

## 编译与验证

```bash
# 编译（需 NPU 或 CANN 9.0.0 环境，推荐 Atlas A2 / ascend910b）
bash build.sh

# 运行 UT（op_host tiling UT + op_kernel CPU 仿真 UT + 精度比对）
bash build.sh -u

# 运行 aclnn 调用示例（需 NPU）
bash build.sh -e
```

本地数据链路：`samples/sample.py generate` 生成输入与 golden → kernel UT 运行输出 `output/y.bin` → `samples/sample.py verify` 与 golden 按 `rtol=atol=tol=1e-4` 精度比对。

## 提交说明

1. 用 AtomGit 账号登录 [CANNJudge 平台](https://cannjudge.cn/home)，加入《代码侦探》小组，完成 [Lesson13_leakyrelu](https://cannjudge.cn/cann_code_detective/challenge13-leakyrelucustom) 答案编写，验证通过显示 PASS；
2. 将代码按 `2026/CANN-Code-Detective/Challenge13-LeakyReluCustom/<学校企业缩写>_<个人英文标识>_13/` 目录提交 PR 至 cann-outreach 仓库，PR 标题带 `【代码侦探Challenge13】` 前缀；
3. 在当期 issue 下方按格式回复 PR 链接，渠道信息填写：公众号；
4. 提交流程参考 [gitcode 讨论 #287](https://gitcode.com/org/cann/discussions/287)。
