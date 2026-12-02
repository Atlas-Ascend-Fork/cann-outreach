# add_custom 自定义算子

基于 Ascend C 语言实现的逐元素加法自定义算子，用于华为 Ascend AI 处理器（昇腾 NPU）。

## 1. 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（注册名 `AddCustom`） |
| 输入 | `x`、`y`，形状必须一致 |
| 输出 | `z`，形状与 `x` 相同 |
| Shape | 2 维，如 `[N2, N1]`（元素总数 = `N2 * N1`） |
| 数据类型 | `float16`（半精度） |
| 数据格式 | `ND`（通用格式） |

实现要点：

- Host 侧（`op_host/`）：算子原型定义（`add_custom.json`）、tiling 数据（`add_custom.proto` / `add_custom_tiling.h` / `add_custom_tiling.cpp`）、形状与数据类型推导（`add_custom.cpp`）。
- Kernel 侧（`op_kernel/add_custom.asc`）：使用 Ascend C 的 `TPipe` / `TQue` / `LocalTensor` 多级流水，按 AI Core 切分数据分块搬运（MTE2 `DataCopy`）并调用 `Add` 完成逐元素加法，写回 HBM。

## 2. 工程目录结构

```
add_custom/
├── op_host/                 # Host 侧实现与 tiling 文件
│   ├── CMakeLists.txt       # host 侧构建配置
│   ├── add_custom.json      # 算子原型定义 (opdef)
│   ├── add_custom.yaml      # 算子实现配置（绑定 kernel 与 tiling）
│   ├── add_custom.proto     # tiling 数据结构 (protobuf)
│   ├── add_custom_tiling.h  # tiling 头文件（宏生成的访问接口）
│   ├── add_custom_tiling.cpp# tiling 计算实现（按 core 切分）
│   └── add_custom.cpp       # host 侧实现（InferShape / InferDataType / InferFormat）
├── op_kernel/               # Kernel 侧实现
│   ├── CMakeLists.txt       # kernel 构建配置
│   └── add_custom.asc       # Ascend C 内核
├── scripts/                 # 辅助脚本与验证脚本
│   ├── gen_data.py          # 生成随机输入 x/y 并保存
│   └── run_test.py          # 验证脚本：执行算子并与 numpy 参考结果比对
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 根构建配置
└── README.md                # 本文件
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | 昇腾 910 系列 AI 处理器（Ascend910B / Ascend910C 等 AICore 架构） |
| CANN 工具包 | CANN 8.x（含 Ascend C 算子开发套件，`ascendc` 编译器与 `tiling_base.proto`） |
| 操作系统 | Linux（Ubuntu 18.04 / 20.04 / 22.04 等 CANN 支持的发行版） |
| 开发工具 | CMake >= 3.13、C++17 编译器、protobuf 工具链（CANN 自带） |
| 验证依赖 | Python 3 + `numpy`（验证脚本使用）；通过 msop/ACL 调用算子需安装对应 Python 接口（`msop-ex` 或 `acl`） |

加载 CANN 环境（编译前执行一次）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 或
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

## 4. 编译命令

```bash
# 1. 进入工程根目录
cd add_custom

# 2. 加载 CANN 环境（若尚未加载）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 3. 一键构建（配置 + 编译，产物输出到 ./build/）
./build.sh

# 清理构建产物
./build.sh clean
```

`./build.sh` 等价于手动执行：

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

构建产物（host tiling 库、kernel 目标文件、算子注册信息等）统一输出到 `build/` 目录，供算子注册（`op_info` 生成）与验证阶段使用。

> 注：不同 CANN 小版本的工具链细节（如 `atc` / `opbuild` 用法）可能略有差异，
> 请以所装 CANN 版本的《自定义算子开发指南》为准；本工程文件结构遵循 CANN 8.x
> Ascend C 自定义算子标准模板。

## 5. 验证方法

验证脚本统一位于 `scripts/`，基于"算子输出 vs numpy 参考输出"比对的方式：

```bash
# 1. 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 生成随机输入（默认 shape [1024, 1024]，float16，存为 .npy）
python3 scripts/gen_data.py --shape 1024 1024 --outdir ./test_data

# 3. 运行验证：上传 x/y 到设备，执行 add_custom，与 z = x + y (numpy) 比对
python3 scripts/run_test.py --shape 1024 1024 --data ./test_data
```

判定标准：`z_op` 与 `z_ref` 逐元素误差在 float16 允许范围内（脚本默认
`rtol=1e-2, atol=1e-2`），全部通过即验证成功，脚本输出 `PASS`；否则输出
`FAIL` 与最大误差位置。

> 注：`run_test.py` 默认通过 msop 接口调用算子（要求算子已按第 4 节编译并注册到
> 当前 CANN 环境）；若使用 ACL 组图方式验证，可参考脚本内注释的扩展点。

## 6. 约束与说明

- 仅支持 2 维 `float16` ND 张量，`x`、`y` 形状必须一致，`z` 形状同 `x`。
- 元素总数上限受 `uint32_t` 与单核搬运缓存限制；超大张量按 core 数自动均分，
  单核内再按 `MAX_TILE_SIZE`（32768 元素）分块流水。
- 本仓库仅包含算子工程源码与脚本，不含 Git 元数据、缓存与编译产物。
