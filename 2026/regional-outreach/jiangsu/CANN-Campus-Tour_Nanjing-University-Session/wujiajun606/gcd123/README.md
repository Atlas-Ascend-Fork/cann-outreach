# Gcd123 算子（gcd123）— AscendC 自定义算子

基于 AscendC（CANN 自定义算子工程）实现的逐元素**最大公约数（GCD）**算子，支持 4 维 Shape 与 NumPy 风格 Broadcast。

## 1. 算子规格

| 项目 | 规格 |
|------|------|
| 算子名称（kernel/实现文件） | `gcd123` |
| 算子类型（OpType，大驼峰） | `Gcd123` |
| 功能 | `out = gcd(self, other)`，逐元素求最大公约数 |
| 输入 | `self`（required）、`other`（required） |
| 输出 | `out`（required） |
| Shape | 4 维，`[N4, N3, N2, N1]` |
| Broadcast | `self` 与 `other` 满足 NumPy 风格 Broadcast（逐维相等或一方为 1，高位维度按 1 补齐）；`out` 形状 = Broadcast 后的结果形状 |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

### GCD 语义说明（float16）

GCD 定义在整数上，本算子对 float16 输入的处理约定：

1. 输入 float16 **向零截断取整**（`3.7 → 3`，`-3.7 → -3`）；
2. 取**绝对值**后按 **Euclid 辗转相除**算法求最大公约数；
3. `gcd(0, 0)` 定义为 `0`；
4. 结果转回 float16 输出。

## 2. 目录结构

```
gcd123/
├── README.md                     // 本文件
├── build.sh                      // 编译入口脚本（官方 msopgen 生成版本，依赖 cmake/ 工程设施）
├── op_def/
│   └── gcd123.json               // msopgen 算子原型定义（工程生成输入）
├── op_host/                      // Host 侧实现
│   ├── gcd123_tiling.h           // Tiling 数据结构（TilingData）
│   └── gcd123.cpp                // 原型注册 + InferShape（Broadcast 推导）+ TilingFunc
├── op_kernel/
│   └── gcd123.cpp                // 核函数实现（Broadcast 索引映射 + Euclid GCD）
└── test/
    └── gcd123_st_case.json       // msopst ST 测试用例（同形状 + Broadcast）
```

> `build.sh` 已随工程提供（官方 msopgen 生成版本，与生成工程中的同名脚本一致）；
> `cmake/`、`CMakeLists.txt`、`CMakePresets.json`、`framework/`、`scripts/` 等编译设施文件由
> **msopgen 工具自动生成**（见第 3 节），无需手写。

## 3. 构建与部署流程（昇腾环境）

> 以下命令需在安装了 CANN 的 Linux 环境（如 Atlas 服务器 / 含 CANN 的开发机）执行。
> `<soc_version>` 通过 `npu-smi info` 查询（如 `ascend910b`）。

### 步骤 1：生成算子工程骨架

```bash
${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
    -i gcd123/op_def/gcd123.json \
    -c ai_core-<soc_version> \
    -lan cpp \
    -out $HOME/sample/Gcd123
```

### 步骤 2：替换核心实现文件

将本目录下的 3 个源文件覆盖到生成工程对应位置：

```bash
cp gcd123/op_host/gcd123.cpp          $HOME/sample/Gcd123/op_host/
cp gcd123/op_host/gcd123_tiling.h     $HOME/sample/Gcd123/op_host/
cp gcd123/op_kernel/gcd123.cpp        $HOME/sample/Gcd123/op_kernel/
```

### 步骤 3：修改 CMakePresets.json

将 `ASCEND_CANN_PACKAGE_PATH` 改为 CANN 实际安装路径（如 `/usr/local/Ascend/latest`）。

### 步骤 4：编译

```bash
cd $HOME/sample/Gcd123
./build.sh
```

编译成功后在 `build_out/` 下生成算子安装包 `custom_opp_<target os>_<target architecture>.run`。

### 步骤 5：安装算子包

```bash
cd $HOME/sample/Gcd123/build_out
./custom_opp_<target os>_<target architecture>.run
```

安装后部署至 OPP 算子库 `vendors/customize` 目录（指定路径安装后需
`source <path>/vendors/<vendor_name>/bin/set_env.bash` 使环境变量 `ASCEND_CUSTOM_OPP_PATH` 生效）。

### 步骤 6：ST 测试

```bash
export DDK_PATH=$HOME/Ascend/ascend-toolkit/latest
export NPU_HOST_LIB=$HOME/Ascend/ascend-toolkit/latest/runtime/lib64/stub

cd $HOME/Ascend/ascend-toolkit/latest/python/site-packages/bin
./msopst run -i <path>/gcd123/test/gcd123_st_case.json -soc <soc_version> -out $HOME/Gcd123_st
```

查看 `st_report.json` 确认用例通过。

## 4. 设计说明

### 4.1 整体数据流

```
GM(self) ──DataCopy──▶ UB selfBuffer ─┐
GM(other) ─DataCopy──▶ UB otherBuffer ─┼─▶ 逐元素：Broadcast 索引映射 → 截断取整 → Euclid GCD → float16
                                       ┘
UB outBuffer ──DataCopy──▶ GM(out)
```

- 三级流水：`CopyIn → Compute → CopyOut`，`TPipe` + `TQue<VECIN/VECOUT>` 管理 UB 队列；
- `self` / `other` / `out` **整体驻留 UB**（`BUFFER_NUM = 1`，不分块）；
- `BLOCK_DIM = 1`：单 AIC 处理全部数据（当前版本不做核间切分）。

### 4.2 Broadcast 索引映射

输出行主序线性下标按 4 维坐标 `(d4, d3, d2, d1)` 展开后，输入下标为：

```
selfIdx  = (d4 % S4)*strideS4 + (d3 % S3)*strideS3 + (d2 % S2)*strideS2 + (d1 % S1)*strideS1
otherIdx = (d4 % T4)*strideT4 + (d3 % T3)*strideT3 + (d2 % T2)*strideT2 + (d1 % T1)*strideT1
```

其中 `S*` / `T*` 为输入各维形状（不足 4 维按 1 补齐），`stride` 为行主序步长（`stride[3]=1`）。
当输入形状与输出形状一致时，映射退化为恒等，即普通逐元素运算。

### 4.3 Host / Kernel 职责划分

| 模块 | 文件 | 职责 |
|------|------|------|
| 原型注册 | `op_host/gcd123.cpp`（`ops::Gcd123`） | 声明输入输出、数据类型（fp16）、格式（ND）、关联 InferShape/Tiling、注册 SoC |
| Shape 推导 | `op_host/gcd123.cpp`（`ge::InferShape`） | 入图时计算 `out = broadcast(self, other)` |
| Tiling | `op_host/gcd123.cpp`（`optiling::TilingFunc`）+ `op_host/gcd123_tiling.h` | 校验 Broadcast 合法性与 UB 容量，填充形状/元素数到 `TilingData` |
| 核函数 | `op_kernel/gcd123.cpp`（`gcd123`） | 数据搬入、逐元素 GCD 计算、结果搬出 |

### 4.4 容量约束

- 单 buffer 上限 `32768` 个 float16 元素（96KB），三 buffer 合计不超过 UB 总容量 192KB，
  即 `2 * (selfTotal + otherTotal + outTotal) ≤ 192KB`，由 Host 侧 TilingFunc 前置校验，Kernel 侧 `ASSERT` 兜底；
- 测试用例形状（`[2,2,4,5]`、`[2,1,4,1] × [1,3,1,5]`）均远小于该上限。

## 5. 已知限制与后续优化方向

1. **单 AIC 计算**：`BLOCK_DIM = 1`，大张量未做多核并行。可扩展为按输出分块 + 核间切分
   （Broadcast 场景下每个核整体读取两个输入到自身 UB，计算本核负责的输出区间）；
2. **标量循环**：Compute 使用标量逐元素计算（含 Euclid 迭代），同形状（无 Broadcast 拉伸）
   场景可改为向量路径（`Vmod`/`Vsel` 实现向量化 Euclid）以提升吞吐；
3. **大张量分块**：当前要求整个张量驻留 UB，后续可引入 GM 分块流水（tile 化 DataCopy）支持更大 Shape；
4. **SoC 型号**：原型注册中 `AddConfig("ascend910b")` 为占位示例，请按实际硬件型号调整
   （与 msopgen `-c ai_core-<soc_version>` 保持一致）。
