# gcd123 自定义算子（最大公约数）

## 1. 算子功能

`gcd123` 是一个基于 AscendC 框架实现的最大公约数（Greatest Common Divisor, GCD）自定义算子，
对两个满足 Broadcast 关系的输入张量 `self`、`other` 逐元素求最大公约数，输出结果张量 `out`：

    out = gcd(self, other)

- 输入：`self`、`other`，4 维张量，shape 为 `[N4, N3, N2, N1]`，dtype 为 `float16`，format 为 `ND`，
  两者 shape 需满足 Broadcast 关系（某一维上为 1 的张量可广播到另一方的该维）
- 输出：`out`，shape 为 `self` 与 `other` Broadcast 后的 shape（即各维取 max），dtype 为 `float16`，format 为 `ND`
- 语义约定：输入按非负整数语义参与运算（元素值需为可被 float16 精确表示的非负整数，≤ 2048）；
  负数取绝对值后参与运算；`gcd(a, 0) = a`，`gcd(0, 0) = 0`

计算实现：Kernel 侧将 float16 元素转为整数后使用欧几里得辗转相除法求最大公约数，结果回写为 float16。

## 2. 工程结构

```text
gcd123/
├── op_host/
│   ├── gcd123.cpp            # Host 侧算子定义与注册（输入/输出/类型/格式）
│   ├── gcd123_tiling.h       # Tiling 数据结构定义
│   └── gcd123_tiling.cpp     # Tiling 计算（Broadcast shape 推导、多核切分）
├── op_kernel/
│   └── gcd123.cpp            # Kernel 侧实现（Ascend C，逐元素 Broadcast + 辗转相除）
├── scripts/
│   ├── check_env.sh          # 环境预检查脚本
│   ├── install_custom.sh     # 自定义算子安装脚本
│   └── test_gcd123.py        # 功能验证脚本（与 numpy 参考结果比对）
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md                 # 本说明文档
```

## 3. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas 系列 AI 处理器（如 Ascend 910 / 910B、Ascend 310 / 310B） |
| CANN | 8.x 及以上（AscendC 自定义算子框架，含 ccec 编译器与 op 构建工具） |
| 操作系统 | Linux（Ubuntu 20.04 / 22.04、EulerOS 等 aarch64 或 x86_64） |
| Python | 3.7.4 及以上（仅验证脚本需要） |
| Python 依赖 | mindspore、numpy（仅验证脚本需要） |

> 使用前请先安装 CANN Toolkit 并执行 `source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh`
> （路径以实际安装位置为准）。

## 4. 编译命令

```bash
# 1. 进入工程根目录
cd /path/to/gcd123

# 2. 加载 CANN 环境变量
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# 3. 一键构建（默认目标芯片 ascend910b，可按需替换为 ascend310b 等）
bash build.sh ascend910b
```

也可直接使用 CMake：

```bash
cmake -B build -DSOC_VERSION=ascend910b
cmake --build build --target package
```

构建产物位于 `build/`：

| 产物 | 说明 |
| ---- | ---- |
| `build/op_host/libgcd123.so`       | Host 侧算子注册库（含算子定义与 tiling） |
| `build/op_kernel/gcd123.o`         | Kernel 侧目标文件（ccec 编译） |
| `build/package/op_host/`           | 可安装包：注册库 |
| `build/package/op_kernel/`         | 可安装包：kernel 目标文件 |

## 5. 安装

```bash
bash scripts/install_custom.sh ascend910b
```

脚本将构建产物安装到 CANN Toolkit 的自定义算子目录（`$ASCEND_HOME_PATH/opp/package/gcd123_<soc_version>/`），
并输出后续使用说明。

## 6. 验证方法

```bash
# 1. 环境预检查（CANN、ccec、cmake、python3、mindspore、numpy）
bash scripts/check_env.sh

# 2. 构建并安装算子
bash build.sh ascend910b
bash scripts/install_custom.sh ascend910b

# 3. 运行功能验证脚本（随机 [N4, N3, N2, N1] float16 张量，与 numpy 参考结果比对）
python3 scripts/test_gcd123.py --N4 2 --N3 3 --N2 4 --N1 5

# 可选参数：--seed 随机种子  --rtol/--atol 误差容忍度
```

验证脚本逻辑：随机生成满足 Broadcast 关系的 `self`、`other` 张量，调用 `gcd123` 算子，
将结果与 numpy 计算的参考最大公约数逐元素比对，全部一致则输出 `[PASS]`。

## 7. 注意事项

- 本工程不包含任何 Git 元数据、缓存或编译产物；构建输出统一生成于 `build/` 目录。
- 数据类型为 float16，请保证参与运算的元素值是不超过 2048 的非负整数，以确保 float16 可精确表示。
- 若目标芯片或 CANN 版本的 TilingData 基类字段命名有差异，仅需微调
  `op_host/gcd123_tiling.cpp` 中对基类 shape 信息的读取方式，其余逻辑不受影响。
