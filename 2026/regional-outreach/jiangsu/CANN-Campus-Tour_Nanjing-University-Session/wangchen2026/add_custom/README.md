# add_custom 自定义算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`） |
| 功能 | 逐元素加法 |
| 数学公式 | `z = x + y` |
| 输入 | `x`、`y`：`float16`，格式 `ND` |
| 输出 | `z`：`float16`，格式 `ND` |
| Shape | 2 维 `[N2, N1]`，`x` 与 `y` 同 Shape，`z` 与之相同 |
| 开发框架 | Ascend C（AICPU / Vector），CANN 8.0 aclnn 工程化流程 |

## 工程结构

```text
add_custom/
├── CMakeLists.txt            # 顶层 CMake：声明算子包、配置构建目标（SOC）
├── build.sh                  # 编译入口脚本（cmake 配置 + 编译 + 打包）
├── op_host/
│   ├── CMakeLists.txt        # Host 侧构建：生成 aclnn API 代码、编译 Tiling 库
│   └── add_custom.cpp        # 算子原型注册、Shape/DataType 推导、Tiling 计算
├── op_kernel/
│   ├── CMakeLists.txt        # 核函数（Kernel）侧构建
│   ├── add_custom.cpp        # AICPU 核函数实现（Ascend C）
│   └── add_custom_tiling.h   # Tiling 数据结构（Host/Kernel 共享）
├── scripts/
│   ├── deploy.sh             # 算子包部署脚本
│   ├── run_ut.sh             # 验证程序构建并运行脚本
│   └── uninstall.sh          # 算子包卸载脚本（删除 vendors/customize，带确认）
├── ut/
│   ├── CMakeLists.txt        # 验证程序构建
│   └── main.cpp              # aclnn 单算子 API 端到端验证（设备端运行）
└── README.md
```

## 实现设计

### 1. 多核切分（Host Tiling）

总元素数 `N = N2 × N1` 平均分给 `NUM_BLOCKS = 8` 个 AICore：
每个核基础长度 `baseLength = N / 8`，前 `N % 8` 个核各多取 1 个元素。
数据不丢、不重，对任意数据量成立（包括 `N < 8` 的极小数据，此时部分核无数据直接返回）。

### 2. 核内分块与流水（Kernel）

- 每核数据切分为 `TILE_LENGTH = 1024` 个元素的整块，至多一个尾块；
- 使用 `TPipe`/`TQue` 队列编程范式，`InitBuffer(num=2)` 开启双缓冲，
  MTE2 搬入 / Vector 计算（`Add`）/ MTE3 搬出跨数据块重叠执行。

### 3. 尾块处理（正确性关键）

尾块长度可能不满足 32B 对齐。Ascend C 中 `DataCopy` 要求搬运字节数 32B 对齐，
非对齐长度会被向下取整，导致尾部元素**静默丢失**；因此：

- 搬入/搬出统一使用 **`DataCopyPad`**：按有效字节数精确搬运，不要求 32B 对齐，
  也不发生越界读/写（补齐的 dummy 数据只存在于 UB 内，搬出时自动丢弃）；
- 尾块**计算**长度向上取 16 元素（32B）的整数倍，满足 Vector 计算对齐约束；
- 该实现对任意 `[N2, N1]` 形状（任意元素总数）均正确。

> 芯片支持：`DataCopyPad`（GM↔UB 向量通路）在 Atlas A2 / A3、Ascend 950、
> Kirin、Atlas 200I/500 A2 系列支持；老一代 310/910（A1）芯片不支持，
> 若目标为 A1 芯片需改用 `DataCopy` + 对齐补齐方案。

## 环境要求

- CANN 8.0 及以上（社区版/商业版），`find_package(ASC)` 可用
- CMake ≥ 3.19，GCC/G++ ≥ 7.5，Python，Make
- 昇腾 AI 处理器（默认构建目标 **`ascend910b`**，Atlas A2 系列）
- 每次新终端先加载环境变量：`source /usr/local/Ascend/cann/set_env.sh`

### 切换构建目标（两个位置需保持一致）

1. 顶层 `CMakeLists.txt` 中 `ASCEND_SOC_SERIES` 的默认值
   （或配置期覆盖：`cmake -S . -B build -DASCEND_SOC_SERIES=ascend910c`）；
2. `op_host/add_custom.cpp` 中的 `AddConfig("ascend910b")`。

## 编译

方式一（推荐）：运行编译入口脚本

```bash
cd add_custom
source /usr/local/Ascend/cann/set_env.sh
bash build.sh               # 默认构建目标 ascend910b
bash build.sh ascend910c    # 或指定其他芯片型号
```

方式二：手动执行 cmake 命令

```bash
cd add_custom
source /usr/local/Ascend/cann/set_env.sh
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

编译成功后，`build/` 目录下生成 `*_opp_*.run` 算子安装包
（含核函数二进制 `.o`、Tiling 动态库与 aclnn 单算子 API 头文件/动态库）。

### 与 msopgen 生成工程的目录差异

`msopgen` 工具生成的工程骨架还包含 `cmake/`（`config.cmake`、`makeself.cmake`、`util/` 等
CANN 内部构建脚本）、`framework/`、`CMakePresets.json` 等目录。本工程采用官方手写 CMake 流程
（`npu_op_*` 接口），打包由 `npu_op_package` 声明 + `package` 构建目标完成，因此不需要这些目录；
`framework/` 在单算子场景下也明确无需关注。

msopgen 骨架的 `scripts/` 存放的是 CANN 安装包内部拷贝出的打包脚本（文档未公开内容），
无法在手写工程中复刻；本工程的 `scripts/` 是配套编写、可实际运行的工程辅助脚本
（`deploy.sh` 部署 / `run_ut.sh` 验证 / `uninstall.sh` 卸载）。

如需要在装有 CANN 的机器上使用 msopgen 风格的骨架（原型定义 `add_custom.json` 如下），
生成后只需把本工程 `op_host/`、`op_kernel/` 下的源文件替换进去即可：

```json
[
    {
        "op": "AddCustom",
        "input_desc": [
            { "name": "x", "param_type": "required", "format": ["ND"], "type": ["fp16"] },
            { "name": "y", "param_type": "required", "format": ["ND"], "type": ["fp16"] }
        ],
        "output_desc": [
            { "name": "z", "param_type": "required", "format": ["ND"], "type": ["fp16"] }
        ]
    }
]
```

```bash
${ASCEND_HOME_PATH}/python/site-packages/bin/msopgen gen -i add_custom.json \
    -c ai_core-ascend910b -lan cpp -out ./AddCustom
```

## 部署

方式一（推荐）：运行部署脚本（自动查找 `build/*_opp_*.run` 并部署，末尾提示环境变量）

```bash
bash scripts/deploy.sh
```

方式二：手动运行 `.run` 安装包

```bash
./build/custom_opp_*.run
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

安装后算子包位于 `$ASCEND_OPP_PATH/vendors/customize/`：

```text
customize/
├── op_api        # aclnn_*.h 单算子 API 头文件与 libcust_opapi.so
├── op_impl       # 核函数二进制（.o）和 Tiling 动态库
├── scripts
└── version.info
```

## 运行验证

方式一（推荐）：运行验证脚本（自动构建并运行，输出各用例结果）

```bash
bash scripts/run_ut.sh
```

方式二：手动构建

```bash
cd ut
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_add_op
```

验证程序在设备端运行算子，覆盖 5 组 shape（整除 / 非 32B 对齐 / 多核有余数 /
极小数据 / 小于核数），全部通过时输出：

```text
Case 1: shape = [8, 2048] PASS
Case 2: shape = [3, 1000] PASS
Case 3: shape = [2, 1001] PASS
Case 4: shape = [1, 17] PASS
Case 5: shape = [1, 5] PASS
test pass
```

## 常见问题

| 现象 | 处理 |
| --- | --- |
| 编译提示找不到 `ASC` | 未加载 CANN 环境变量，执行 `source /usr/local/Ascend/cann/set_env.sh` |
| 运行提示动态库 not found | 检查 `LD_LIBRARY_PATH` 是否包含 `vendors/customize/op_api/lib`，且算子包已部署 |
| 运行输出 `test failed` | 核对 Host/Kernel 两侧 Tiling 结构体是否一致、`AddConfig` 与 `ASCEND_SOC_SERIES` 是否匹配、芯片是否支持 `DataCopyPad` |
| 卸载算子包 | `bash scripts/uninstall.sh`（删除 `vendors/customize`，带交互确认） |
