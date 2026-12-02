# Gcd123 自定义算子（AscendC）

基于 AscendC 框架开发的自定义算子 **Gcd123**：对两个 4 维 ND 张量按 broadcast 逐元素求最大公约数（GCD）。

## 算子功能

| 项 | 说明 |
|---|---|
| 算子名称 | `Gcd123`（核函数名 `gcd123`） |
| 输入 | `self`（REQUIRED）、`other`（REQUIRED） |
| 输出 | `out`（REQUIRED） |
| Shape | 均为 4 维 `[N4, N3, N2, N1]`；`self` 与 `other` 需满足标准 broadcast 关系（同维相等或其一为 1） |
| 输出 Shape | `self` 与 `other` 的 broadcast 结果 |
| 数据类型 | `float16`（DT_FLOAT16） |
| 数据格式 | `ND` |

### 计算语义

```
out[i] = gcd(round|self[i]|, round|other[i]|)
```

- GCD 是整数运算：float16 值先取绝对值、四舍五入（0.5 远离零方向）为整数，再做欧几里得辗转相除，结果以 float16 写回。
- 零值处理：`gcd(0, a) == gcd(a, 0) == |a|`，`gcd(0, 0) == 0`。
- 健壮性：NaN 输入按 0 处理；±Inf 截断到 float16 最大值 65504。

## 目录结构

```
gcd123/
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 顶层 CMake 构建配置
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现
│   ├── gcd123.cpp            # OpDef 注册 + InferShape(broadcast) + InferDataType + TilingFunc
│   ├── gcd123_tiling.h       # TilingData 定义（host/kernel 共用）
│   └── CMakeLists.txt        # host 构建配置（opbuild：op_proto / op_tiling / aclnn）
├── op_kernel/                # Kernel 侧实现
│   ├── gcd123.cpp            # AscendC 核函数：多核切分 + broadcast 索引映射 + 欧几里得 GCD
│   └── CMakeLists.txt        # kernel 构建配置
└── scripts/                  # 辅助脚本及测试/验证脚本
    ├── golden.py             # numpy 参考实现（CPU）
    ├── gen_data.py           # 生成 NPU 测试数据与 golden 参考
    ├── verify_result.py      # 校验 NPU 输出与 golden 的一致性
    ├── test_gcd123.py        # CPU 侧单元测试（无需 NPU）
    └── run_test.sh           # 一键执行：CPU 单测 + 数据生成
```

## 适用环境

- 硬件：Ascend 系列 AI 处理器（Ascend 910 / 910B / 310P / 310B）的 Atlas 设备。
- 软件：CANN Toolkit（含 AscendC 编译工具链与 opbuild）、Linux。
- 环境变量设置：

```bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash
```

## 编译命令

```bash
cd gcd123
./build.sh ascend910b4        # 按实际 SoC 型号替换
```

构建成功后在 `build_out/` 生成可安装的算子包：

```bash
./build_out/custom_opp_*.run  # 安装算子包
```

## 验证方法

### 1. CPU 侧验证（无需 NPU，任意 Python 环境可运行）

```bash
bash scripts/run_test.sh
```

包含两部分：

- `scripts/test_gcd123.py`（单元测试）：
  - GCD 数学正确性与 Python `math.gcd` 交叉验证；
  - 边界值：0、1、±Inf、NaN；
  - 镜像 kernel 分核策略：线性区间不重叠、无遗漏、起点 64B 对齐、总量守恒；
  - 4 维下标拆分与 broadcast 索引映射与 numpy `broadcast_arrays` 逐元素交叉验证。
- `scripts/gen_data.py`：在 `scripts/data/` 下生成 6 个 broadcast 用例的
  `self.bin / other.bin / golden.bin / shape_info.txt`（数值为 float16 精确整数）。

### 2. NPU 端到端验证（需 CANN + Atlas 环境）

```bash
# 1) 编译并安装算子
bash build.sh <soc_version>
./build_out/custom_opp_*.run

# 2) 在 NPU 上运行算子（各 case 的 self/other 形状见 scripts/data/<case>/shape_info.txt），
#    将每个 case 的输出（float16，broadcast 形状，行主序）保存为 scripts/data/<case>/out.bin

# 3) 与 golden 比对
python3 scripts/verify_result.py --data-dir scripts/data
```

用例覆盖：同 shape、标量广播、逐维广播（双向）、含零值、较宽形状；全部一致则逐 case 输出 PASS。

## 关键设计

### broadcast 处理

- Host 侧 `InferShape` 逐维校验两个输入满足 broadcast 规则（相等或其一为 1），否则返回 `GRAPH_FAILED`。
- Tiling 下发 self/other/out 三个 4D Shape 与总元素数；Kernel 将输出线性下标按行主序拆成 4 维下标 `(i4, i3, i2, i1)`，输入某维为 1 时该维下标折叠为 0，直接得到输入线性偏移。

### 多核切分与 64B 对齐

- 输出线性区间在各 AI Core 间均匀切分；GM 标量写（`GlobalTensor::SetValue`）经 64 字节 DataCache 行回写，两个核写同一 CacheLine 会互相覆盖脏行，因此每核输出区间按 32 个 float16（64B）对齐。
- 逻辑分核数 `BLOCK_DIM`（op_host/gcd123.cpp）默认 16，可按目标平台物理核数（`GetCoreNumAiv`）调整。

### 性能说明

当前 Kernel 采用逐元素标量 GM 访问，对所有 broadcast 形状正确、实现最简单。若 tensor 很大，可在不改变 tiling 约定的前提下改为 UB 流水线（DataCopy 搬块到 UB、UB 内计算、再搬回），吞吐可显著提升。

> 说明：本工程在代码层完整交付；真实 NPU 上的编译与端到端验证需在 CANN + Atlas 环境中执行。
