# Gcd123 自定义算子（AscendC）

基于 **AscendC 框架** 开发的自定义算子 **`gcd123`**：对两个 4 维 ND 张量按
broadcast（NumPy 风格）逐元素求最大公约数（GCD）。

## 一、算子功能

| 项 | 说明 |
|---|---|
| 算子名称 | `gcd123`（注册名 `gcd123`，核函数 `gcd123`） |
| 输入 | `self`（REQUIRED）、`other`（REQUIRED） |
| 输出 | `out`（REQUIRED） |
| Shape | 均为 4 维 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足标准 broadcast 关系，`out` 的 shape 即二者的 broadcast 结果 |
| 数据类型 | `float16`（DT_FLOAT16） |
| 数据格式 | `ND` |

### 计算语义

```
out[i] = gcd(round(|self[i]|), round(|other[i]|))
```

- GCD 是整数运算：float16 值先取绝对值、四舍五入（0.5 远离零方向）到整数，再
  用**欧几里得辗转相除法**求最大公约数，结果以 float16 写回。
- 零值自然处理：`gcd(0, a) == gcd(a, 0) == |a|`，`gcd(0, 0) == 0`。
- NaN 输入按 0 处理；±Inf 截断到 float16 最大值 65504。
- broadcast：某输入维度为 1 时，该维在读取时折叠到下标 0，逐维广播到公共 shape。

### broadcast 示例

| self shape | other shape | broadcast 后（out） |
|-----------|-------------|---------------------|
| [2, 2, 3, 4] | [2, 2, 3, 4] | [2, 2, 3, 4] |
| [2, 2, 3, 4] | [1, 1, 1, 1] | [2, 2, 3, 4] |
| [4, 1, 8, 16] | [1, 3, 1, 1] | [4, 3, 8, 16] |
| [2, 1, 8, 16] | [2, 3, 1, 1] | [2, 3, 8, 16] |
| [1, 1, 1, 8] | [2, 2, 3, 8] | [2, 2, 3, 8] |

## 二、目录结构

```
gcd123/
├── build.sh                  # 编译入口
├── CMakeLists.txt            # 工程顶层 CMake（okn-env / opbuild 流程）
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现 + tiling
│   ├── CMakeLists.txt        #   opbuild：生成 op_proto / aclnn，构建 3 个 .so
│   ├── gcd123.cpp            #   OpDef 注册 + InferShape(broadcast) + TilingFunc
│   └── gcd123_tiling.h       #   Gcd123TilingData（host/kernel 共用）
├── op_kernel/                # Kernel 侧实现
│   ├── CMakeLists.txt        #   交叉编译 AICore 目标
│   └── gcd123.cpp            #   AscendC 核函数：broadcast 索引映射 + 欧几里得 GCD
└── scripts/                  # 辅助 / 测试 / 验证脚本
    ├── golden.py             #   numpy 参考实现（向量欧几里得 GCD）
    ├── gen_data.py           #   生成 4D broadcast 测试数据 + golden
    ├── verify_result.py      #   输出 vs golden 精度比对（rtol/atol）
    ├── test_gcd123.py        #   aclnn 端到端 NPU 验证驱动
    └── run_test.sh           #   一键：编译 → 安装 → 生成数据 → 运行 → 验证
```

## 三、适用环境

- **操作系统**：Linux（CANN Toolkit 支持的平台，x86_64 / aarch64）。
- **CANN Toolkit**：已安装并初始化环境（`setenv.bash`）。
- **硬件**：Atlas 系列 NPU（如 Atlas A2），目标 SoC 示例 `ascend910b4`。
- **算子适配 SoC**：`ascend910` / `ascend910b` / `ascend310p` / `ascend310b`
  （见 `op_host/gcd123.cpp` 中 `AddConfig`）。
- **Python**：`scripts/` 依赖 `numpy`（纯 numpy 部分可在任意机器运行）；
  NPU 端到端验证依赖 CANN 自带的 `acl` Python 包。

> 说明：本工程交付时仅完成代码层，未在本机真实 NPU 上编译运行；`scripts/`
> 中纯 numpy 脚本（`golden.py`、`gen_data.py`、`verify_result.py`）可直接运行，
> `test_gcd123.py` / `run_test.sh` 需在装有 CANN + NPU 的环境执行。

## 四、编译

```bash
# 1. 初始化 CANN 环境
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash

# 2. 进入工程根目录并编译（按实际 SoC 型号替换 ascend910b4）
cd gcd123
./build.sh ascend910b4

# 3. 安装生成的算子包（OPPP）
./build_out/custom_opp_*.run
```

产物：`build_out/custom_opp_<soc>_<os>_<arch>.run`，内含
`op_proto` / `op_impl/ai_core/tbe/op_tiling` / `op_api`（aclnn）三部分。

## 五、验证方法

### 方式一：一键验证（推荐，需 CANN + NPU）

```bash
bash scripts/run_test.sh ascend910b4 0   # <soc> <device_id>
```

自动完成：编译 → 安装 → 生成 5 组 broadcast 测试数据与 golden → 在 NPU 上
运行算子 → 逐用例比对，最终打印 `Overall: PASS/FAIL`。

### 方式二：分步验证

```bash
# 1. 生成测试数据 + numpy golden（纯 numpy，任意机器可跑）
python3 scripts/gen_data.py                 # 输出到 ./data/

# 2. 在 NPU 上运行已安装的算子，写出 output_<case>.bin（需 CANN + NPU）
python3 scripts/test_gcd123.py --device 0

# 3. 全部用例比对（纯 numpy）
python3 scripts/verify_result.py --all data
```

### 方式三：仅比对已有输出

```bash
python3 scripts/verify_result.py <output.bin> <golden.bin>
```

### 验证容差

`verify_result.py` 使用 `atol = 1e-4`、`rtol = 1e-2`。测试数据取值为
**小整数**（float16 可精确表示），因此正常应 **0 误差**；若出现不匹配会
打印前若干差异下标便于定位。

### 覆盖用例

| case | self shape | other shape | out shape | 覆盖点 |
|------|-----------|-------------|-----------|--------|
| same | [2,2,3,4] | [2,2,3,4] | [2,2,3,4] | 同 shape |
| scalar | [2,2,3,4] | [1,1,1,1] | [2,2,3,4] | 标量广播 |
| dim | [4,1,8,16] | [1,3,1,1] | [4,3,8,16] | 逐维广播 |
| broadcast | [2,1,8,16] | [2,3,1,1] | [2,3,8,16] | 多维广播 |
| last | [1,1,1,8] | [2,2,3,8] | [2,2,3,8] | 首维广播 |

数据池含 `0 / 1 / 质数 / 倍数`，并对每组强制注入 0 值，覆盖
`gcd(0,0)`、`gcd(0,x)`、`gcd(x,0)` 等边界。

## 六、关键设计

### broadcast 处理
- Host `InferShape` 逐维校验两输入满足 broadcast（相等、或其一为 1），否则
  返回 `GRAPH_FAILED`。
- Tiling 把 `self / other / out` 三个 4D shape 及元素数全部下发；Kernel 将输出
  线性下标拆成 4 维下标 `(i4,i3,i2,i1)`，输入某维为 1 时该维下标对 1 取模即折叠
  为 0，直接得到 self/other 的线性偏移。

### 多核切分与 64B 对齐
- 输出按线性下标均匀切到各 AI Core（默认 `BLOCK_DIM = 20`，可调）。
- GM 标量写（`GlobalTensor::SetValue`）经 64 字节 DataCache 行回写，不同核写
  同一 CacheLine 会互相覆盖脏行，因此每个核的输出区间按 32 个 float16（64B）
  对齐，保证核间不共享 CacheLine。

### 性能说明
当前 Kernel 采用逐元素标量 GM 访问，正确性对所有 broadcast 形状成立、实现最简。
若 tensor 很大，可在不改变 tiling 约定的前提下改为 UB 流水线（`DataCopy` 搬块到
UB、UB 内计算、再搬回），吞吐可显著提升。
