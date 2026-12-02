# add_custom 算子（Ascend C）

逐元素加法算子：对两个 2 维张量 `x`、`y` 执行 `z = x + y`。

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素） |
| 输入 | `x`, `y`，2 维 `[N2, N1]` |
| 输出 | `z`，2 维 `[N2, N1]` |
| 数据类型 | float16（半精度，2 字节/元素） |
| 数据格式 | ND |
| 框架 | Ascend C（CANN） |

---

## 目录结构

```
add_custom/
├── add_custom.json                 # 算子定义（输入/输出/数据类型/格式）
├── CMakeLists.txt                  # CMake 构建脚本
├── build.sh                        # 一键构建脚本（推荐）
├── README.md                       # 本文档
└── Kernels/
    └── add_custom/
        ├── add_custom.cpp          # 设备端内核（AI Core，双重缓冲流水线）
        ├── add_custom_tiling.cpp   # 主机端 tiling（计算 totalBytes/blockBytes/pipeDim）
        └── add_custom_tiling.h     # tiling 结构体（主机与设备共享）
```

---

## 实现要点

- **内核 `add_custom.cpp`**
  - 入口函数 `AddCustom(x, y, z, tiling)`，`GM_ADDR` 类型参数，`__aicore__` 修饰。
  - 将 2 维 `[N2, N1]` 数据视为 `N2 * N1` 个元素的 1 维流。
  - 数据按 `blockBytes`（默认 32 KB）分块，走 **双重缓冲（double buffering）** 流水线：
    计算第 `i` 块的同时，DMA 引擎预取第 `i+1` 块，使搬运（vector）与计算（vector math）重叠。
  - 使用 Ascend C 标准 API：`DataCopy`（搬运，单位字节）、`Add`（计算，单位元素数）、
    `Pipe` / `LocalTensor`（本地内存 L1 管理）。
  - 仅处理 float16；其它 dtype 为 no-op。

- **tiling `add_custom_tiling.cpp`**
  - `InitTiling()` 在主机端运行，从 `TilingBase` 读取输入形状，计算：
    - `totalBytes = N2 * N1 * 2`
    - `blockBytes = 32768`（数据不足时取 `totalBytes`，确保不超过 L1）
    - `pipeDim = 2`（双重缓冲）
    - `dtype = DT_FLOAT16`
  - 3 块 L1（x/y/z 各 32 KB = 96 KB）远小于单核 L1（310/910 系列为 192 KB）。

---

## 编译

> 前置条件：已安装 **Ascend CANN 工具包**（含 Ascend C 编译器与 aarch64 交叉编译器），
> 并设置 `ASCEND_HOME`（或 `ASCEND_HOME_PATH`）指向工具包根目录。
> 例如：`/usr/local/Ascend/ascend-toolkit/latest`

### 方式一：一键脚本（推荐）

```bash
cd add_custom
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest   # 按需修改
bash build.sh
# 产物：build/add_custom.o（内核）  build/add_custom_tiling.o（tiling）
```

### 方式二：CMake

```bash
cd add_custom
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest   # 按需修改
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### 方式三：直接编译命令

先加载 CANN 环境（使交叉编译器进入 PATH）：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.sh
```

再分别编译内核与 tiling（`-I` 指向工具包头文件目录）：

```bash
# 内核
aarch64-linux-ohos-g++ -std=c++17 -O2 -fPIC \
    -I/usr/local/Ascend/ascend-toolkit/latest/include \
    -I Kernels/add_custom \
    -c Kernels/add_custom/add_custom.cpp -o build/add_custom.o

# tiling
aarch64-linux-ohos-g++ -std=c++17 -O2 -fPIC \
    -I/usr/local/Ascend/ascend-toolkit/latest/include \
    -I Kernels/add_custom \
    -c Kernels/add_custom/add_custom_tiling.cpp -o build/add_custom_tiling.o
```

> 说明：不同 CANN 版本中交叉编译器的名称 / 路径可能略有差异
> （如 `aarch64-linux-ohos-g++`、`aarch64-linux-gnu-g++`，或位于
> `tools/ccec_compiler/...`）。`build.sh` 与 `CMakeLists.txt` 已做常见路径的自动探测，
> 若你的版本不同，按上面“直接编译命令”里的变量手动替换即可。

---

## 算子注册 / 调用（说明）

- 本算子通过 `add_custom.json` 描述输入/输出/数据类型/格式，并通过内核入口函数
  `AddCustom` 与 tiling `InitTiling` 接入 CANN 算子框架。
- 具体接入方式（op info 字段名、`.o` 打包为算子 `.so`、ACL/GE 注册）取决于你使用的
  CANN 版本与算子开发框架（如 operator adapter / CANN op build flow）。
  `add_custom.json` 中的字段名可按你的框架规范微调。
- 调用侧：将 `x`、`y`（float16、ND、形状一致）作为两个输入传入，得到 `z`。

---

## 验证建议

1. **单元验证**：构造 `x = y = 1.0` 的 float16 张量，调用算子，检查 `z` 全为 `2.0`。
2. **形状验证**：取 `[N2, N1]`（如 `[256, 256]`），确认输出形状一致、逐元素正确。
3. **边界**：元素总数非 `blockBytes` 整数倍时（如 `[128, 33]`），确认末块按实际字节数处理。
