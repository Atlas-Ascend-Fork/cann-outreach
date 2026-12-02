# gcd123 自定义算子 (Ascend C)

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | gcd123 |
| 功能 | 逐元素求最大公约数 (GCD), `out = gcd123(self, other)` |
| 输入 | `self`、`other`: float16, 4 维 `[N4, N3, N2, N1]`, ND 格式 |
| 输出 | `out`: float16, self 与 other 广播 (Broadcast) 后的 shape, ND 格式 |
| Shape 约束 | self 与 other 需满足 Broadcast 关系: 每一维相等, 或其中一维为 1; 输出 shape 为两者广播后的 shape |
| 数据类型 | float16 (half) |
| 数据格式 | ND |

### 数值语义

最大公约数定义在整数上, 本算子将 float16 输入按整数值浮点数解释, 约定如下:

1. 取绝对值并截断为非负整数: `a = trunc(|self[i]|)`, `b = trunc(|other[i]|)`;
2. 欧几里得算法求最大公约数: `out[i] = gcd(a, b)`;
3. 零值约定: `gcd(a, 0) = a`, `gcd(0, b) = b`, `gcd(0, 0) = 0`;
4. 结果按 float16 写回。

输入数据应为 float16 范围内的有限整数值浮点数 (测试数据建议范围 [1, 64]); 非整数输入将丢弃小数部分。

### 实现说明

- **Host 侧** (op_host): 算子原型注册、输出 shape 推导 (Broadcast)、数据类型推导、Tiling 计算 (按输出总元素数在 AI Core 间切分);
- **Kernel 侧** (op_kernel): 每个 AI Core 负责输出线性索引上的一段连续区间, 对每个元素按输出 shape 拆解 4 维索引, 再按 Broadcast 规则 (输入某维为 1 时该维取 0) 映射到 self/other 的线性索引, 读取输入后用欧几里得算法 (标量运算) 求 GCD 并写回;
- 本实现对任意合法 Broadcast shape 保证正确性; 同 shape 输入场景可进一步使用 DataCopy 流水线 + 向量 API 优化性能。

## 2. 工程结构

```
gcd123
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
├── README.md                 # 本文档
├── op_host/                  # Host 侧实现
│   ├── gcd123.cpp            # 算子原型注册 / shape 推导 (Broadcast) / Tiling 计算
│   └── gcd123_tiling.h       # Tiling 数据结构 (Host 与 Kernel 共用)
├── op_kernel/                # Kernel 侧实现
│   └── gcd123.cpp            # Broadcast 索引映射 + 欧几里得 GCD
└── scripts/                  # 辅助脚本及测试/验证脚本
    ├── init_env.sh           # CANN 环境初始化
    ├── gcd123_case.json      # msopst 测试用例定义 (Broadcast 与同 shape 用例)
    └── run_test.py           # 验证脚本 (Tiling 自检 / msopst 端到端)
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 AI 处理器, 如 Ascend 910B (Atlas 800I A2); 可按 `npu-smi info` 查询的实际型号调整 op_host/gcd123.cpp 中注册的型号 `ascend910b` |
| 软件 | CANN 8.x / 9.x (ascend-toolkit), Linux x86_64 |
| 工具链 | npucc (Ascend C 编译器), cmake ≥ 3.10, g++ (C++17) |
| Python | 3.7+ (运行验证脚本) |

## 4. 编译命令

```bash
# 1. 初始化 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# (或: source scripts/init_env.sh)

# 2. 构建 (构建入口)
cd <工程目录>
./build.sh
```

构建成功后, `build/` 目录下的产物:

| 产物 | 说明 |
| --- | --- |
| build/gcd123_kernel.o | Kernel 侧对象文件 (npucc 编译) |
| build/libgcd123_op_host.so | Host 侧 Tiling 库 (原型注册 / Tiling) |

后续可按 CANN《自定义算子开发指南》将产物打包安装至 CANN 自定义算子库 (vendors/customize), 使算子在当前环境生效。

## 5. 验证方法

### 5.1 Tiling 逻辑自检 (无需 NPU 硬件)

```bash
python3 scripts/run_test.py --mode tiling
```

用纯 Python 复现并校验: 输出 Broadcast shape 计算 (含非法广播识别)、AI Core 切分公式的数据覆盖与区间不重叠、GCD 数值约定 (零值约定 + 随机用例对照 `math.gcd`), 逐用例输出 PASS/FAIL。

### 5.2 端到端测试 (需要 NPU 硬件)

前置条件: 构建产物已按第 4 节安装至 CANN 自定义算子库。

```bash
# 方式一: 通过验证脚本调用 CANN msopst 工具
python3 scripts/run_test.py --mode st --soc ascend910b

# 方式二: 直接调用 CANN msopst 工具
cd ${ASCEND_HOME_PATH}/python/site-packages/bin
./msopst run -i <工程目录>/scripts/gcd123_case.json -soc <soc_version> -out <输出目录>
```

- 测试用例定义见 `scripts/gcd123_case.json`, 包含 Broadcast shape 用例 (self `[2,1,4,8]` × other `[2,3,4,8]` → out `[2,3,4,8]`) 与同 shape 用例;
- 执行结果位于输出目录下 `st_report.json`, 通过条件为 failed count = 0;
- 数值参考: `out = gcd(trunc(|self|), trunc(|other|))`, 可用 numpy 参考实现 `np.gcd` 交叉验证。
