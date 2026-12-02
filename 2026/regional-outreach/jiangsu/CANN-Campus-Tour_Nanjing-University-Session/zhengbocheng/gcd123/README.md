# Gcd123 — AscendC 最大公约数（GCD）算子

## 1. 算子功能

Gcd123 是使用 **AscendC** 框架开发的自定义算子，对两个输入 tensor 逐元素求
**最大公约数（Greatest Common Divisor）**。

| 项目 | 说明 |
| --- | --- |
| 算子名 | `Gcd123`（kernel 入口符号 `gcd123`） |
| 输入 | `self`（float16, ND）、`other`（float16, ND） |
| 输出 | `out`（float16, ND） |
| Shape | 固定 4 维 `[N4, N3, N2, N1]` |
| Broadcast | `self` 与 `other` 必须满足 4D Broadcast 关系；`out` 的 Shape 为二者广播后的 Shape |
| 数据类型 | float16 |
| 数据格式 | ND |

### 计算语义

对每个输出元素 `out[i]`：

```text
a = 整数化(self[i'])     # i' 为 i 按 Broadcast 规则映射到 self 的线性索引
b = 整数化(other[j'])    # j' 为 i 按 Broadcast 规则映射到 other 的线性索引
out[i] = gcd(|a|, |b|)  # 欧几里得算法；gcd(0, 0) = 0
```

约定与边界：

- GCD 定义在非负整数上，本算子将 float16 视为**整数值**（float16 对 0~2048 的整数表示精确）；
- 负数输入先**取绝对值**再求 GCD；
- `gcd(0, x) = |x|`，`gcd(0, 0) = 0`；
- `self` 与 `other` 不满足 Broadcast 关系时，Host 侧 Tiling 失败（返回 nullptr），算子不产生结果。

### Broadcast 规则（4 维）

逐维判断（`s` = self 该维尺寸，`o` = other 该维尺寸）：

| 条件 | 输出该维尺寸 |
| --- | --- |
| `s == o` | `s` |
| `s == 1` | `o`（self 在该维广播） |
| `o == 1` | `s`（other 在该维广播） |
| 其他 | 不可广播，tiling 失败 |

Kernel 侧对每个 out 线性索引 `i` 的逐维坐标 `c_d`：
`c_d = (i / outDimStride[d]) % outShape[d]`，映射到输入坐标
`c_d % inShape[d]`（广播维 `inShape[d]==1` 时恒为 0），再按内步长累加得到输入的线性索引。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Linux（Ubuntu 18.04 / 20.04 / 22.04 等） |
| 加速硬件 | Ascend 910 / 310 系列（AICore） |
| 框架 | CANN（ascend-toolkit），支持 AscendC 自定义算子开发 |
| 工具链 | CANN bisheng（AscendC 设备侧编译器）、CMake ≥ 3.14、gcc/g++（C++17） |
| 环境变量 | `ASCEND_HOME_PATH`（先 `source set_env.sh`） |

> 本次交付仅包含源码与构建/验证脚本，**不包含编译、运行与测试**；请在 Ascend Linux 环境中执行编译与验证。

## 3. 目录结构

```text
gcd123/
├── CMakeLists.txt            # 顶层构建配置
├── build.sh                  # 构建入口
├── README.md                 # 本文档
├── op_host/                  # Host 侧
│   ├── CMakeLists.txt        # host 构建配置
│   ├── common/
│   │   └── util.h            # 公共工具函数
│   └── gcd123/
│       ├── gcd123.cpp        # TilingFunc（广播 shape、索引步长、块切分）
│       ├── gcd123_def.cpp    # OpDef 注册
│       ├── gcd123_tiling.h   # tiling 数据结构（Host 侧，布局基准）
│       └── ops/
│           └── gcd123.tilingdef  # tiling 配置
├── op_kernel/                # Kernel 侧（AICore）
│   ├── CMakeLists.txt        # kernel 构建配置
│   └── gcd123/
│       ├── gcd123.cpp        # kernel 入口 gcd123(self, other, out, tiling)
│       ├── gcd123.h          # kernel 类（Broadcast 映射 + 欧几里得 GCD）
│       └── gcd123_tiling.h   # tiling 数据结构（Kernel 侧，须与 Host 逐字段一致）
└── scripts/                  # 辅助 / 验证脚本
    ├── run_verify.sh         # 验证入口
    └── verify_gcd123.py      # CPU 参考验证（算法 + Broadcast 映射）
```

## 4. 编译命令

```bash
# 1. 加载 CANN 环境（路径以实际安装为准）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 构建
cd gcd123
./build.sh
```

构建产物位于 `output/`：

```text
output/
├── lib/libcust_opapi.so      # Host tiling 动态库（TilingFunc + OpDef 注册）
├── ops/gcd123.tilingdef      # Tiling 配置
└── kernel/gcd123_kernel.o    # AICore kernel 目标文件
```

## 5. 验证方法

### 5.1 CPU 参考验证（无需 Ascend 环境）

```bash
./scripts/run_verify.sh
# 或直接
python3 scripts/verify_gcd123.py
```

脚本用独立的"按重复展开"参考路径交叉验证工程中"索引映射"实现的计算语义，覆盖：

- 同 Shape / 标量广播 / 部分维广播等组合（随机值）；
- 手算已知答案（含 0、负数、双零）；
- 随机 4D shape 对与随机值的性质校验（结果整除两输入、与 `math.gcd` 真值一致）。

全部用例输出 `PASS`；任一 `FAIL` 时脚本以非 0 码退出。

### 5.2 硬件验证（Ascend 环境）

1. 按第 4 节构建算子，获得 `output/` 产物；
2. 将产物注册进 CANN 自定义算子目录（例如：`libcust_opapi.so` 复制到
   `$ASCEND_HOME_PATH/opp/opapi/lib/`，`gcd123.tilingdef` 复制到
   `$ASCEND_HOME_PATH/opp/opapi/ops/`，`gcd123_kernel.o` 放入对应 kernel 目录），
   并用 CANN 的算子注册工具（如 `register.py`）重新注册；
3. 编写基于 acl 的样例程序：创建 self/other 的 float16 ND 4D tensor，
   调用 `Gcd123` 算子，回读 `out`；
4. 将算子输出与 `scripts/verify_gcd123.py` 的参考实现逐元素比对，应完全一致。

## 6. 注意事项

- **Tiling 结构一致性**：`op_host/gcd123/gcd123_tiling.h` 与
  `op_kernel/gcd123/gcd123_tiling.h` 必须保持字段完全一致；新增字段时请同步修改两处。
- **输入值域**：请传入整数值（0~2048 内精确）以获得正确的 GCD 结果；非整数输入按截断整数化。
- **性能说明**：当前 kernel 采用标量 GM 访问，以适配"标量迭代算法 + 广播非连续索引"，
  正确性优先；高性能版本可改用 DataCopy 向量加载、按最内维连续段优化，
  或采用"先展开 Broadcast、再逐元素计算"的两阶段方案。
