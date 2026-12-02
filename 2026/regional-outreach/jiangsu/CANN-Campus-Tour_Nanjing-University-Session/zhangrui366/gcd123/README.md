# gcd123 —— AscendC 最大公约数算子

基于 AscendC 框架开发的自定义算子，逐元素计算两个输入的最大公约数（GCD, Greatest Common Divisor），支持 Broadcast（广播）。

---

## 1. 算子功能

### 1.1 算子信息

| 项目 | 内容 |
| ---- | ---- |
| 算子名称 | `gcd123` |
| 算子类型 | `Gcd123` |
| 功能 | 逐元素求两个输入的最大公约数 |
| 输入 | `self`、`other`（共 2 个） |
| 输出 | `out`（1 个） |
| Shape | 4 维 `[N4, N3, N2, N1]` |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 框架 | AscendC（FrameworkLaunch / opbuild 工程范式） |

### 1.2 计算语义

```
out[i] = gcd( round(|self[i]|), round(|other[i]|) )
```

其中 `round` 为「四舍五入到最近整数，.5 远离零」（对应 AscendC 的 `Round`）。

GCD 定义于非负整数：

```
gcd(a, b) = |a|              当 b == 0
          = gcd(b, a mod b)  当 b != 0
gcd(0, 0) = 0
```

边界约定：

| 输入 | 输出 |
| ---- | ---- |
| `gcd(0, 0)` | `0` |
| `gcd(0, x)` | `\|x\|` |
| `gcd(x, 0)` | `\|x\|` |
| 负数 | 按绝对值处理，结果恒非负 |
| 非整数（如 `2.4`） | 先四舍五入为整数再求 GCD |
| `NaN` | 视作 `0` |
| `±Inf` | 夹到 `±65504` |

> 输入为非负整数且在 `[0, 65504]` 范围内时，结果**绝对精确**（该范围是 float16 可精确表示的整数区间）。

### 1.3 Broadcast 规则

`self` 与 `other` 的 Shape 需满足 Broadcast 关系：**逐维比较，两维相等，或其中一方为 1**。

```
outDim[d] = max(selfDim[d], otherDim[d])      d = 0..3
```

`out` 的 Shape 为广播后的结果，即 `self` 与 `other` 广播后的 Shape。

举例：

| self | other | out |
| ---- | ----- | --- |
| `[4, 3, 2, 2]` | `[4, 3, 2, 2]` | `[4, 3, 2, 2]` |
| `[4, 3, 2, 2]` | `[1, 1, 1, 1]` | `[4, 3, 2, 2]` |
| `[4, 1, 2, 1]` | `[1, 3, 1, 2]` | `[4, 3, 2, 2]` |
| `[1, 3, 4, 8]` | `[2, 1, 1, 1]` | `[2, 3, 4, 8]` |
| `[2, 3, 4, 8]` | `[2, 3, 4, 1]` | `[2, 3, 4, 8]` |
| `[2, 3, 4, 8]` | `[1, 1, 4, 8]` | `[2, 3, 4, 8]` |
| `[4, 3, 2, 2]` | `[3, 2, 2]` | 非法（维度数不为 4 / 不可广播） |

不满足 Broadcast 关系时，`InferShape` 直接返回失败，在**图编译期**即可暴露错误。

---

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| CANN 版本 | CANN 8.0 及以上（提供 `okn-env` CMake 扩展与 AscendC 编译器） |
| 昇腾处理器 | `ascend910b` / `ascend910_93` / `ascend310p` / `ascend310b` |
| 操作系统 | Linux（x86_64 / aarch64） |
| 构建工具 | CMake >= 3.16、make、gcc（支持 C++17） |
| 编译期依赖 | `python3`（opbuild 生成胶水代码需要） |
| 验证脚本依赖 | Python 3.6+，**无需 numpy**（脚本已用纯 Python 实现 float16 打包与 GCD） |

使用前置条件：已安装 CANN 开发套件，并设置环境变量

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash
```

> `build.sh` 在 `ASCEND_TOOLKIT_HOME` 未设置时会自动回退到 `/usr/local/Ascend/ascend-toolkit/latest`。

---

## 3. 目录结构

```
gcd123/
├── build.sh                      # 构建入口（配置 + 编译 + 打包）
├── CMakeLists.txt                # 构建配置（顶层）
├── README.md                     # 本文档
├── op_host/                      # Host 侧实现 + tiling 文件
│   ├── CMakeLists.txt            # opbuild() + 三个 Host 动态库
│   ├── gcd123.cpp                # 算子原型注册 / InferShape / InferDataType / TilingFunc
│   └── gcd123_tiling.h           # Tiling 数据结构（Host 与 Kernel 共享）
├── op_kernel/                    # Kernel 侧实现
│   ├── CMakeLists.txt            # add_kernels_compile()
│   └── gcd123.cpp                # AscendC 核函数（向量欧几里得算法）
└── scripts/                      # 辅助脚本及测试/验证脚本
    ├── golden.py                 # 黄金参考实现（纯 Python）+ 自检
    ├── gen_data.py               # 测试数据生成（含 10 个 broadcast / 边界用例）
    ├── verify_result.py          # 输出与黄金结果逐元素比对
    └── run_test.sh               # 端到端验证入口（生成数据 → 调用算子 → 校验）
```

各文件职责：

| 文件 | 职责 |
| ---- | ---- |
| `op_host/gcd123.cpp` | `ops::Gcd123` 原型注册（2 入 1 出、float16、ND）；`ge::InferShape` 推导广播后 Shape；`ge::InferDataType` 推导输出类型；`optiling::TilingFunc` 计算形状 / 有效 stride / 多核切分 / UB 切块并下发 |
| `op_host/gcd123_tiling.h` | `Gcd123TilingData` 结构定义（`BEGIN_TILING_DATA_DEF`），Host 与 Kernel 两侧唯一的序列化契约 |
| `op_kernel/gcd123.cpp` | `gcd123` 核函数：按核划分行区间 → 按 tile 搬入 UB → `Cast/Round/Abs` 归一化 → 向量欧几里得迭代求 GCD → `Cast` 回 float16 搬出 |
| `scripts/golden.py` | 与 Kernel 语义严格对齐的参考实现，可独立自检 |
| `scripts/gen_data.py` | 生成 `self.bin` / `other.bin` / `golden.bin` / `shape.json` |
| `scripts/verify_result.py` | 逐元素比对，默认容差 0（要求逐位相等） |
| `scripts/run_test.sh` | 串起「生成数据 → 运行算子 → 校验」，供安装后一键验证 |

---

## 4. 编译命令

```bash
# 1. 设置 CANN 环境
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash

# 2. 进入工程根目录
cd gcd123

# 3. 构建（默认 ascend910b4）
./build.sh
# 或指定 SoC
./build.sh ascend910b4
./build.sh ascend310p

# 仅清理构建产物（build/ 与 build_out/）
./build.sh clean

# 查看帮助
./build.sh --help
```

构建流程：

1. `cmake -S . -B build -DSOC_VERSION=<soc> -DASCEND_PATH=${ASCEND_TOOLKIT_HOME} -DCMAKE_INSTALL_PREFIX=build_out`
2. `cmake --build build --target binary` —— 交叉编译 AICore 核函数（`op_kernel`）
3. `cmake --build build --target package` —— 打包为算子安装包

产物：

```
build_out/custom_opp_<soc>_<os>.run      # 算子安装包
```

安装：

```bash
chmod +x build_out/custom_opp_*.run
./build_out/custom_opp_*.run
```

安装后（默认 vendor 名 `customize`）目录布局：

```
${ASCEND_TOOLKIT_HOME}/opp/vendors/customize/
├── op_proto/lib/linux/<arch>/libcust_opsproto_rt2.0.so     # 算子原型
├── op_impl/ai_core/tbe/op_tiling/lib/linux/<arch>/libcust_opmaster_rt2.0.so   # Tiling
└── op_api/lib/libcust_opapi.so                              # aclnn 单算子接口
```

可选 CMake 变量（通过 `build.sh` 之外的直接 cmake 调用传入）：

| 变量 | 默认值 | 说明 |
| ---- | ------ | ---- |
| `SOC_VERSION` | `ascend910b4` | 目标 SoC |
| `vendor_name` | `customize` | 算子包 vendor 目录名 |
| `ASCEND_COMPUTE_UNIT` | `ascend910b;ascend310p` | 参与编译的 SoC 列表 |
| `ASCEND_PATH` | `$ASCEND_TOOLKIT_HOME` | CANN 根目录 |

---

## 5. 验证方法

### 5.1 脚本自检（无需 NPU，可在任意机器上运行）

先验证参考实现自身正确：

```bash
python3 scripts/golden.py
# 期望输出：golden 自检：全部通过
```

再生成测试数据并确认「重新计算 = 已写入的 golden.bin」：

```bash
python3 scripts/gen_data.py --out ./data
# 期望输出：[gen] 完成，共 10 个用例，17688 个输出元素

python3 scripts/gen_data.py --list        # 列出全部用例
python3 scripts/gen_data.py --case bc_scalar --out ./data   # 只生成单个用例
```

### 5.2 端到端验证（需已安装算子 + NPU）

```bash
bash scripts/run_test.sh                    # 默认 SoC / 默认数据目录 ./data
bash scripts/run_test.sh --soc ascend910b4 --data ./data
```

脚本依次完成：

1. `gen_data.py` 生成 `self.bin` / `other.bin` / `golden.bin`
2. 调用算子，把结果写入每个用例目录的 `output.bin`
3. `verify_result.py --dir` 逐用例比对

### 5.3 单独校验已有输出

```bash
# 单文件比对
python3 scripts/verify_result.py ./data/bc_axis23/output.bin ./data/bc_axis23/golden.bin

# 目录批量比对（扫描 <dir>/<case>/output.bin 与 golden.bin）
python3 scripts/verify_result.py --dir ./data

# 自定义容差（默认 0，即要求逐位相等）
python3 scripts/verify_result.py --dir ./data --tol 0
```

退出码：`0` 全部通过；`1` 存在不一致或文件缺失。

### 5.4 内置测试用例

| 用例 | self shape | other shape | 覆盖点 |
| ---- | ---------- | ----------- | ------ |
| `same_shape` | `[4,3,2,2]` | `[4,3,2,2]` | 无广播基线 |
| `bc_scalar` | `[4,3,2,2]` | `[1,1,1,1]` | 标量广播（全维广播） |
| `bc_axis23` | `[4,1,2,1]` | `[1,3,1,2]` | 双向逐维广播 |
| `bc_axis0` | `[1,3,4,8]` | `[2,1,1,1]` | 最外维广播 |
| `bc_inner_only` | `[2,3,4,8]` | `[2,3,4,1]` | 最内维广播（Kernel 走 `Duplicate` 分支） |
| `bc_outer_only` | `[2,3,4,8]` | `[1,1,4,8]` | 外层广播、内层连续 |
| `zero_values` | `[2,2,4,4]` | `[1,2,1,4]` | `0`、负值、非整数（`.5`） |
| `large_values` | `[1,2,8,16]` | `[2,1,1,16]` | 接近 `65504` 的大值与迭代上界 |
| `fib_worst` | `[1,1,1,8]` | `[1,1,1,8]` | 斐波那契相邻数（欧几里得最坏迭代） |
| `big_tile` | `[2,1,32,64]` | `[1,4,1,1]` | 单 tile 满额（`N1=64` → `tileElems=2048`） |

所有用例都会在首位强制插入 `0` 与 `65504`，确保零值与上边界被覆盖。

---

## 6. 实现说明

### 6.1 数据分解

把输出 `out` 的 4 维形状视作二维矩阵：

```
[N4, N3, N2, N1]  →  [outer, N1],   outer = N4 * N3 * N2
```

切块只在一维推进（先行号，再行内偏移），广播索引维护因此变得简单。

### 6.2 有效 stride 技巧

Host 侧为每个输入计算「有效 stride」：**被广播的维（长度为 1）stride 置 0**。

```
self = [1, 3, 4, 1]  →  stride = [0, 4, 1, 0]
```

于是 Kernel 内统一用

```
inputOffset = i4*s4 + i3*s3 + i2*s2 + i1*s1
```

广播维自然折叠为 0，**Kernel 无需逐维判断广播**。

### 6.3 多核切分与 64B 对齐

GM 标量写与向量搬运都按 64B（= 32 个 float16 元素）DataCache 行回写。若两个核向同一 64B 行写入，会互相覆盖。

因此：

- 每核负责的行数 `rowsPerCore` 向上对齐到 32 的整数倍；
- 每个 tile 的起始元素数 `tileElems` 也是 32 的整数倍（`tileElems = tileRows * N1`，`tileRows = 2048 / N1`）。

这样就保证**每核写入的首地址 64B 对齐**，跨核不会踩行。

### 6.4 Kernel 计算流程

```
1. 逐 tile 搬入：self 与 other 各自 Cast(float16 → float32)
2. 归一化：Round（.5 远离零）→ Abs，得到非负整数
3. 向量欧几里得迭代（每元素独立、向量化并行）
4. Cast 回 float16，搬出到 GM
```

向量 GCD 单轮迭代：

```cpp
ReduceMax(m, b, cnt, false);        // 全部 b == 0 → 已收敛，提前退出
Duplicate(nn, 1.0f, cnt);
Max(nn, nn, b, cnt);                // safeB = max(1, b)，避免除零
Div(q, a, nn, cnt);
Cast(q, q, CAST_TRUNC, cnt);        // q = floor(a / safeB)
Mul(r, q, nn, cnt);
Sub(r, a, r, cnt);                  // r = a - q * safeB，再归一化到 [0, safeB)
// 仅对 b > 0 的活跃元素交换 (a, b) ← (b, r)
```

迭代次数上界约 `4.785 * log10(max) + 1.67`，`max = 65504` 时约 25 次；tiling 中给定 `maxIter = 60` 留足余量，实际会因收敛提前退出。

### 6.5 搬入的两条路径

| 场景 | 策略 |
| ---- | ---- |
| 最内维**未**广播 | `DataCopy` 整块连续搬运（`N1` 与输出一致时）或逐行搬运 |
| 最内维**被**广播（`selfN1 == 1` 或 `otherN1 == 1`） | 逐行 `GetValue` 取单值 + `Duplicate` 铺满整行 |

### 6.6 关键常量：Host 与 Kernel 必须一致

| 常量 | 值 | 含义 |
| ---- | -- | ---- |
| `kMaxCoreNum` | 48 | AI Core 物理核数上限（实际值从平台信息查询） |
| `kTileElemsMax` | 2048 | 单 tile 元素上限（每元素 UB 预算 24B → 48KB） |
| `kMaxIter` | 60 | 向量 GCD 最大迭代次数 |
| `kAlignElems` | 32 | 对齐粒度（32 × float16 = 64B） |
| `kWorkspaceSize` | 0 | 本算子不需要 GM workspace |

### 6.7 约束与已知限制

- 仅支持 **4 维**输入，维度数不为 4 时 `InferShape` / `TilingFunc` 返回失败。
- **静态 Shape**：tiling 阶段要求 4 维均已知且为正（`InferShape` 支持 `-1` 动态维推导，但 `TilingFunc` 要求具体值）。
- 最内维 `N1` 不超过 `kTileElemsMax`（2048）。
- 输入非整数时会先四舍五入，语义与 `torch.gcd` 的整数语义不完全等价 —— 这是 float16 数据类型下的必要约定。
