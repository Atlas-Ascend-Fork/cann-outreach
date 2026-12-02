# Challenge 14 · Addcmul —— 三输入组合计算算子

基于 Ascend C 在昇腾 NPU 上实现的 `Addcmul` 算子（开源仓规范化算子开发，CANN Code Detective 第 14 期）。

## 算子说明

| 项目 | 说明 |
| :--- | :--- |
| 输入 | `input`、`x1`、`x2`：float32 / float16 张量，ND 格式，形状 `(8, 2048)` |
| 属性 | `value`：float，必选，乘积缩放系数（默认参考值 1.0） |
| 输出 | `y`：与输入同 dtype、同形状 |
| 计算 | `y[i] = input[i] + value * x1[i] * x2[i]` |

本算子是系列首个三输入算子：三条 `TQue<VECIN>` 队列的 CopyIn 编排、三路 Global Memory 按核切分，加上标量属性 `value` 的下发；kernel 内通过 `Mul / Duplicate / Mul / Add` 复合计算实现。

## 实现要点

- **属性链路**：op_def 中 `this->Attr("value").FloatAttr(REQUIRED)` 注册 → Tiling 中 `context->GetAttrs()->GetAttrPointer<float>(0)` 读取 → 写入 `AddcmulTilingData.value` 字段 → kernel 侧经 tilingData 使用
- **Tiling 函数**（`AddcmulTilingFunc`）：获取输入 dtype → `ASCENDC_TPL_SEL_PARAM` 按 tilingKey 选择模板实例（float → 第 0 实例，float16 → 第 1 实例）→ shape 各维相乘得到 `totalLength` → 设置 `tileNum = 16` → `SetBlockDim(8)` 配置启动核数 → workspace 大小配置为 0
- **多核数据切分**：`blockLength = totalLength / GetBlockNum()`，三个输入与一个输出均按 `GetBlockIdx()` 设置每核 GM 起始地址
- **三输入队列管理**：三条 `TQue<QuePosition::VECIN, BUFFER_NUM>` 队列，CopyIn 中三次 `AllocTensor / DataCopy / EnQue` 编排，Compute 中按序 DeQue 并 FreeTensor
- **复合计算指令**：`Mul`（x1×x2）、`Duplicate`（value 广播）、`Mul`（×value）、`Add`（+input），两块 `TBuf<TPosition::VECCALC>` 临时 Tensor
- **性能优化**：`tileNum` 可调、`BUFFER_NUM = 2` 实现 Double Buffer 双缓冲

## 目录结构

```
.
├── CMakeLists.txt               # 工程构建入口（package: addcmul_custom）
├── build.sh                     # 编译运行脚本（支持 -u UT / -e example）
├── op_host/                     # host 侧
│   ├── addcmul_def.cpp          # 算子注册（3 输入 1 输出 + value 属性）
│   ├── addcmul_infershape.cpp   # 形状推导
│   └── addcmul_tiling.cpp       # Tiling 实现
├── op_kernel/                   # device 侧
│   ├── addcmul_tiling_data.h    # TilingData 结构（totalLength / tileNum / value）
│   ├── addcmul_tiling_key.h     # 模板参数定义（DT_X: float / float16）
│   ├── addcmul.h                # kernel 类（三 VECIN 队列 + 两 VECCALC 临时）
│   └── addcmul.cpp              # 核函数入口
├── tests/ut/                    # 单元测试（op_host tiling UT + op_kernel 仿真 UT）
├── examples/                    # aclnn 调用示例（test_aclnn_addcmul）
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

本地数据链路：`samples/sample.py generate` 生成三路输入与 golden → kernel UT 运行输出 `output/y.bin` → `samples/sample.py verify` 与 golden 按 `rtol=atol=tol=1e-4` 精度比对。

## 提交说明

1. 用 AtomGit 账号登录 [CANNJudge 平台](https://cannjudge.cn/home)，加入《代码侦探》小组，完成 [Lesson14_addcmul](https://cannjudge.cn/cann_code_detective/challenge14-addcmulcustom) 答案编写，验证通过显示 PASS；
2. 将代码按 `2026/CANN-Code-Detective/Challenge14-Addcmul/<学校企业缩写>_<个人英文标识>_14/` 目录提交 PR 至 cann-outreach 仓库，PR 标题带 `【代码侦探Challenge14】` 前缀；
3. 在当期 issue（cann-learning-hub #1027）下方按格式回复 PR 链接，渠道信息填写：线上宣发：GitCode CANN 社区活动页面；
4. 提交流程参考 [gitcode 讨论 #229](https://gitcode.com/org/cann/discussions/229)，答题操作详见 [讨论 #287](https://gitcode.com/org/cann/discussions/287)。
