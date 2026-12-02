# Challenge 11 · Sqrt —— 逐元素平方根算子

基于 Ascend C 在昇腾 NPU 上实现的 `Sqrt` 算子（开源仓规范化算子开发，CANN Code Detective 第 11 期）。

## 算子说明

| 项目 | 说明 |
| :--- | :--- |
| 输入 | `x`：float32 / float16 张量，ND 格式，形状 `(8, 2048)`，约束 `x[i] ≥ 0` |
| 属性 | 无 |
| 输出 | `y`：与 `x` 同 dtype、同形状 |
| 计算 | `y[i] = √x[i]` |

> 输入约束：`x[i] ≥ 0`。平方根仅对非负实数有定义，样例数据生成时输入采样区间取 `[0, 100]` 以满足该约束。

本算子是单输入单输出、无属性的基础逐元素算子：一条 `TQue<VECIN>` 队列 + 一条 `TQue<VECOUT>` 队列，无 TBuf 临时 Tensor，kernel 内通过 `AscendC::Sqrt` 指令逐元素计算平方根。

## 实现要点

- **Tiling 函数**（`SqrtTilingFunc`）：获取输入 dtype → `ASCENDC_TPL_SEL_PARAM` 按 tilingKey 选择模板实例（float → 第 0 实例，float16 → 第 1 实例）→ shape 各维相乘得到 `totalLength` → 设置 `tileNum = 16` → `SetBlockDim(8)` 配置启动核数 → workspace 大小配置为 0；对 `GetInputDesc / GetInputShape / GetTilingData / GetWorkspaceSizes` 判空，异常时返回 `GRAPH_FAILED`
- **核函数入口**：`__global__ __aicore__` 声明，`REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT` 解析 tiling 数据
- **多核数据切分**：`blockLength = totalLength / GetBlockNum()`，输入与输出均按 `GetBlockIdx()` 设置每核 GM 起始地址
- **Vector 编程范式**：`CopyIn → Compute → CopyOut` 三段式流水线，`TPipe / TQue`、`InitBuffer` 分配 UB、`AllocTensor / FreeTensor`、`EnQue / DeQue`
- **计算指令**：`DataCopy` 数据搬运 + `AscendC::Sqrt` 逐元素平方根
- **性能优化**：`tileNum` 可调、`BUFFER_NUM = 2` 实现 Double Buffer 双缓冲

## 目录结构

```
.
├── CMakeLists.txt               # 工程构建入口（package: sqrt_custom）
├── build.sh                     # 编译运行脚本（支持 -u UT / -e example）
├── op_host/                     # host 侧
│   ├── sqrt_def.cpp             # 算子注册（1 输入 1 输出，无属性）
│   ├── sqrt_infershape.cpp      # 形状推导
│   └── sqrt_tiling.cpp          # Tiling 实现
├── op_kernel/                   # device 侧
│   ├── sqrt_tiling_data.h       # TilingData 结构（totalLength / tileNum）
│   ├── sqrt_tiling_key.h        # 模板参数定义（DT_X: float / float16）
│   ├── sqrt.h                   # kernel 类（单 VECIN 队列 + 单 VECOUT 队列）
│   └── sqrt.cpp                 # 核函数入口
├── tests/ut/                    # 单元测试（op_host tiling UT + op_kernel 仿真 UT）
├── examples/                    # aclnn 调用示例（test_aclnn_sqrt）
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

1. 用 AtomGit 账号登录 [CANNJudge 平台](https://cannjudge.cn/home)，加入《代码侦探》小组，完成 [Lesson11_sqrt](https://cannjudge.cn/cann_code_detective/challenge11-sqrtcustom) 答案编写，验证通过显示 PASS；
2. 将代码按 `2026/CANN-Code-Detective/Challenge11-SqrtCustom/<学校企业缩写>_<个人英文标识>_11/` 目录提交 PR 至 cann-outreach 仓库，PR 标题带 `【代码侦探Challenge11】` 前缀；
3. 在当期 issue 下方按格式回复 PR 链接，渠道信息填写：线上宣发：GitCode CANN 社区活动页面；
4. 提交流程参考 [gitcode 讨论 #287](https://gitcode.com/org/cann/discussions/287)，答题操作详见同一讨论帖。
