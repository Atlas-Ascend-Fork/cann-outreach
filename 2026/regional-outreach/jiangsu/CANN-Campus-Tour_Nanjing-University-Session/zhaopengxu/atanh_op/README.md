# atanh 自定义算子（AscendC）

基于 AscendC 框架实现的 `atanh` 自定义算子，遵循 CANN 8.x 自定义算子目录规范。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名 | `Atanh`（kernel 入口小写 `atanh`） |
| 输入 | 1 个，`float16`，4 维 `[N4, N3, N2, N1]`，各维 > 0 |
| 输出 | 1 个，`float16`，shape 与输入一致 |
| 数据格式 | ND |
| 计算 | `atanh(x) = 0.5 * ln((1 + x) / (1 - x))`，中间计算用 fp32，输出 fp16 |
| 框架 | AscendC（CANN 8.x，支持 910A / 910B / 310 系列） |

## 目录结构

```
atanh_op/
├── CMakeLists.txt            # 顶层构建
├── build.sh                  # 一键构建 + 安装到 $ASCEND_HOME/opp/custom_op/atanh
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── atanh_tiling.h        # tiling 数据结构（host/kernel 共用）
│   └── atanh_ascendc.cpp     # AscendC kernel 实现（入口 atanh）
├── op_host/
│   ├── CMakeLists.txt
│   ├── atanh_def.cpp         # 算子注册（tiling 函数）
│   ├── atanh_shape.cpp       # shape 推断
│   ├── atanh_type.cpp        # 数据类型推断
│   └── atanh_tiling.cpp      # tiling 实现 + pipe buffer 声明
├── op_graph/
│   ├── CMakeLists.txt
│   └── atanh.cc              # graph 注册（shape/type 推断）
├── op_proto/
│   └── atanh.proto           # 算子 proto（目录完整性用，可忽略）
└── test/
    ├── build_model.py        # 生成测试 ONNX + 输入/参考数据
    ├── run.sh                # atc 编译为 .om
    └── run_acl.py            # 运行 .om 并与 CPU 参考结果比对
```

## 实现要点

### Kernel 计算流程（op_kernel/atanh_ascendc.cpp）

对每个 tile（8192 个 fp16 元素）：

1. `DataCopy`：GM(fp16) → UB `tIn`
2. `Cast`：`tIn`(fp16) → `tA`(fp32)
3. `Add`：`tB = 1 + x`
4. `Sub`：`tA = 1 - x`
5. `Div`：`tB = (1 + x) / (1 - x)`
6. `Log`：`tB = ln(tB)`
7. `Mul`：`tB = 0.5 * tB`
8. `Cast`：`tB`(fp32) → `tOut`(fp16)
9. `DataCopy`：`tOut` → GM(fp16)

全程 fp32 中间计算以避免 fp16 精度损失；常量 `1.0` / `0.5` 存于 UB，
以长度 1 的 tensor 参与二元运算（广播）。

### Tiling 策略（op_host/atanh_tiling.cpp）

- `blockLen = 8192`（每 tile 元素数）：UB 预算 ≈ 96KB
  （in/out 各 16KB + fp32 中间缓冲各 32KB + 常量 8B），
  满足 910A(128KB) / 910B(192KB) / 310(256KB) 全系芯片。
- `blockCount = ceil(totalLen / blockLen)`，末块不足一个 tile 时按实际长度处理。
- `blockDim = min(blockCount, 16)`，kernel 内 `for (i = GetBlockIdx(); i < blockCount; i += blockDim)`
  轮询分块，负载均衡，且 16 不超过任一在售芯片的 AIV 核数（310B=20、910A=24、910B=48）。

## 构建与安装

前置条件：Linux + CANN 8.x + NPU 驱动（本仓库为源码交付，Windows 机器上无法编译 CANN 算子）。

```bash
cd atanh_op
# 按需修改 build.sh 中的 set_env.sh 路径与产物安装位置
bash build.sh
```

构建产物安装到 `$ASCEND_HOME/opp/custom_op/atanh/`：
`atanh.so`（kernel）+ `libatanh_host.so` / `libatanh_graph.so`（host 侧注册与 tiling）。

> 说明：op_host/op_graph 链接的框架库名在不同 CANN 版本间可能略有差异，
> 若链接失败请对照本地 `$ASCEND_HOME/ascend-toolkit/lib64` 中的算子框架库调整
> `op_host/CMakeLists.txt` 与 `op_graph/CMakeLists.txt`。若本地 CANN 自带官方
> 自定义算子模板，直接套用模板的构建脚本最稳妥。

## 使用

`atc` 编译模型时指定自定义算子目录：

```bash
atc -S Ascend310b3 --model=xxx.onnx --framework=5 --output=xxx \
    --custom-opp-installed-dir=$ASCEND_HOME/opp/custom_op
```

### 验证

```bash
cd test
python3 build_model.py        # 生成 atanh_test.onnx + 输入/参考数据
bash run.sh                   # atc 编译为 atanh_test.om（SOC 变量可覆盖芯片型号）
python3 run_acl.py atanh_test.om   # 运行并与 CPU 参考比对（PASS/FAIL）
```

## 约束与边界

- 仅支持 `float16` 输入输出、ND 格式、4 维静态 shape（动态/非正维数会在 shape 推断阶段报错）。
- 数学定义域 `x ∈ (-1, 1)`：
  - `x → ±1` 时输出趋向 `±inf`；
  - `|x| ≥ 1`（除 ±1 外）时 `(1-x)` 或 `(1+x)` 非正，输出为 `inf`/`NaN`，属预期行为。
- 若所在 CANN 版本已提供 `AscendC::Atanh` 数学接口，可将 kernel 中的
  `Add/Sub/Div/Log/Mul` 组合替换为单次 `Atanh` 调用以简化实现。
