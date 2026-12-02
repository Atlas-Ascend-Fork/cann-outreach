# Gcd123 自定义算子（AscendC）

基于 AscendC 框架开发的自定义算子 **Gcd123**：对两个 4 维 ND 张量按 broadcast 逐元素求最大公约数（GCD）。

## 1. 算子规格

| 项目 | 说明 |
|---|---|
| 算子名称 | `Gcd123`（核函数名 `gcd123`） |
| 功能 | 逐元素求最大公约数 |
| 输入 | `self`（REQUIRED）、`other`（REQUIRED） |
| 输出 | `out`（REQUIRED） |
| Shape | 4 维 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足标准 broadcast 关系，`out` 的 shape 为两者 broadcast 的结果 |
| 数据类型 | `float16`（`DT_FLOAT16`） |
| 数据格式 | `ND` |

### 计算语义

```
out[i] = gcd( |round(self[i])| , |round(other[i])| )
```

- GCD 是整数运算：float16 值先四舍五入取整（0.5 向远离零方向）、取绝对值，再做欧几里得辗转相除，结果以 float16 写回。
- 零值自然处理：`gcd(0, a) = gcd(a, 0) = |a|`，`gcd(0, 0) = 0`。
- 特殊值：NaN 按 0 处理；±Inf 截断到 float16 最大值 65504。
- 典型输入为整数值 float16（float16 对 `[0, 2048]` 内整数精确表示，测试数据取 `[1, 1024]`）。

## 2. 目录结构

工程根目录仅包含 6 项：`op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md`。

```
gcd123/
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 顶层 CMake 构建配置
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现与 tiling 文件
│   ├── gcd123.cpp            # OpDef 原型注册 + InferShape(broadcast) + InferDataType + TilingFunc
│   ├── gcd123_tiling.h       # TilingData 定义（host / kernel 共用）
│   └── CMakeLists.txt        # Host 侧构建（opbuild 标准流程）
├── op_kernel/                # Kernel 侧实现
│   ├── gcd123.cpp            # AscendC 核函数：broadcast 索引映射 + 欧几里得 GCD
│   └── CMakeLists.txt        # Kernel 侧构建（kbuild 交叉编译）
└── scripts/                  # 辅助脚本与测试/验证脚本
    ├── gen_data.py           # 生成 4D broadcast float16 测试数据（build/data/）
    ├── golden.py             # numpy 参考实现（与 kernel 语义一致的 GCD）
    ├── verify_result.py      # 实际输出与参考结果逐元素比对
    ├── test_gcd123.py        # torch + torch_npu 端到端测试（5 个 broadcast 用例）
    └── run_test.sh           # CPU 侧一键验证（数据生成 + 参考结果 + 可选比对）
```

## 3. 实现说明

### 3.1 Broadcast 处理（Host 侧）

- `InferShape`：逐维按标准 broadcast 规则推导输出 shape（相等取该值；其一为 1 取非 1 一方；否则返回 `GRAPH_FAILED`）。
- `TilingFunc`：把 `self` / `other` / `out` 三个 4D shape 与广播后总元素数写入 `Gcd123TilingData`，并通过 `SetBlockDim` 设置核数（`BLOCK_DIM`，见 `op_host/gcd123.cpp`，可按目标芯片 AICore 数调整）。

### 3.2 Kernel 侧（op_kernel/gcd123.cpp）

1. **多核切分**：输出展平区间 `[0, totalLength)` 按核均分；每核区间按 64 字节 DataCache 行（32 个 float16）对齐——GM 标量写经 DataCache 脏行回写，不对齐会导致核间互相覆盖脏行。
2. **广播索引映射**：对每个输出线性下标，先按 out shape 的步长拆成 4 维下标 `(i4, i3, i2, i1)`；输入某一维为 1 时该维下标折叠为 0，再按输入自身步长合成 self / other 的线性偏移。
3. **GCD 计算**：float16 → 四舍五入取整 → 取绝对值 → 欧几里得辗转相除，结果写回 GM。

> 性能说明：当前核函数采用逐元素标量 GM 读/写，对任意 broadcast 形状均正确、实现最简单；超大张量可在不改变 tiling 约定的前提下改为「DataCopy 分块搬运 + UB 流水线（TQue 双缓冲）」实现以提升吞吐。

## 4. 适用环境

| 项目 | 要求 |
|---|---|
| 操作系统 | Linux（Atlas A2 系列等 NPU 开发环境；Windows 本机不可编译） |
| CANN | 支持 CANN 8.x 自定义算子（opbuild / okn-env）版本的 toolkit |
| 芯片 | 默认 `ascend910b4`，可替换为 `ascend910_93`、`ascend310b3` 等（需与 `op_host/gcd123.cpp` 中 `AddConfig` 声明的型号一致） |
| Python | 3.x + numpy（CPU 侧脚本）；端到端测试另需 torch / torch_npu |

## 5. 编译命令

```bash
# 1) 激活 CANN 环境
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash

# 2) 构建（按实际 SoC 型号替换）
cd gcd123
bash build.sh ascend910b4

# 3) 安装算子包
./build_out/custom_opp_*.run
```

构建产物为 `build_out/custom_opp_<soc>_<os>_<arch>.run` 安装包，安装后算子 `Gcd123` 即可在 CANN 图模式 / aclnn / torch_npu 中调用。

## 6. 验证方法

### 6.1 CPU 侧数据管线（无需 NPU）

```bash
bash scripts/run_test.sh                 # 生成测试数据 + numpy 参考结果（build/data/）
```

默认用例：`self=[2,1,8,16]` vs `other=[2,3,1,1]` → 输出 `[2,3,8,16]`（见 `scripts/gen_data.py` 顶部配置，可改 shape）。
切换用例后，可在 NPU 上按相同 shape 执行算子，把输出的 float16 张量存为 `.bin`，再比对：

```bash
python3 scripts/verify_result.py <actual_out.bin>
```

GCD 输出为整数值，预期逐元素严格一致，全部一致时脚本退出码为 0。

### 6.2 NPU 端到端测试（需已安装算子包 + torch_npu）

```bash
python3 scripts/test_gcd123.py
```

用例覆盖：

| 用例 | self | other | 说明 |
|---|---|---|---|
| T1 | `[4,3,2,2]` | `[4,3,2,2]` | 同 shape |
| T2 | `[4,3,2,2]` | `[1,1,1,1]` | 标量广播 |
| T3 | `[4,1,2,1]` | `[1,3,1,2]` | 逐维交叉广播 |
| T4 | `[2,3,8,16]` | `[1,1,8,16]` | 尾部广播 |
| T5 | `[2,3,4,4]` | `[2,3,4,4]` | 含 0 与负值 |

结果与 `scripts/golden.py` 的 numpy 参考实现逐元素比对，全部通过时退出码为 0。

> 说明：本工程交付时未在本机执行编译与测试（本机为 Windows 且未安装 CANN）；请在上述 CANN 环境中按第 5、6 节完成编译与验证。

## 7. 关键假设与限制

1. **数据类型**：仅支持 float16 / ND；输入非整数值按「四舍五入取整」语义处理（0.5 远离零）。
2. **核数**：`BLOCK_DIM`（op_host/gcd123.cpp）默认 20，建议按目标芯片实际 AICore 数调整。
3. **shape 上限**：Tiling 与索引均按 4 维推导；非 4 维输入会在图编译期推导失败。
4. **性能**：标量 GM 实现优先保证正确性与可移植性，大张量吞吐有限（见 3.2 性能说明）。
