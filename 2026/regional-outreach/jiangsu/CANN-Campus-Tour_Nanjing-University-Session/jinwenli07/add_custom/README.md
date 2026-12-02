# add_custom 自定义算子

基于 **Ascend C** 编程语言实现的逐元素加法自定义算子，面向华为昇腾（Ascend）AI 处理器。

## 1. 算子功能

- **算子名称**：`add_custom`
- **数学公式**：`z = x + y`（对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`）
- **输入**：
  - `x`：2 维张量，Shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND`
  - `y`：2 维张量，Shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND`
- **输出**：
  - `z`：2 维张量，Shape `[N2, N1]`，数据类型 `float16`，数据格式 `ND`
- **约束**：`x.shape == y.shape == z.shape`，三张量均为 `float16` / `ND`。

Kernel 侧将 2 维张量按内存连续（ND）展平为一维处理，以固定块大小（32 字节 = 16 个 float16 元素）
分块：`GM -> UB`（CopyIn）→ 向量单元逐元素加法（AddIn）→ `UB -> GM`（CopyOut）。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 华为昇腾 AI 处理器（如 Atlas 300I Duo / 300V / 800I 等，具体以实际为准） |
| 软件 | CANN 8.x Toolkit + Kernel（默认假设 `CANN 8.0.RC2` 及以上） |
| 编译器 | Host 侧 `g++`；Kernel 侧 Ascend C 编译器（CANN 内置 `bisheng`） |
| Python | 3.7+（仅验证脚本使用），依赖 `numpy` |
| 系统 | Linux（CANN 官方支持环境） |

> 环境变量：需先加载 CANN 环境，使 `ASCEND_HOME_PATH`、`ASCEND_TOOLKIT_HOME` 等变量可用，例如：
> ```bash
> source /usr/local/Ascend/ascend-toolkit/set_env.sh
> ```

## 3. 工程结构

```
add_custom/
├── build.sh                # 构建入口脚本
├── CMakeLists.txt          # 顶层构建配置
├── README.md               # 本文档
├── op_host/                # Host 侧实现
│   ├── CMakeLists.txt      # Host 侧构建配置
│   ├── add_custom.cc       # 算子注册（绑定 tiling 函数）
│   ├── add_custom_tiling.h # tiling 结构体定义（Host/Kernel 共享）
│   ├── add_custom_tiling.cpp # Host 侧 tiling 实现
│   └── op_def/
│       └── add_custom.json # 算子定义（op def）
├── op_kernel/              # Kernel 侧实现
│   ├── CMakeLists.txt      # Kernel 侧构建配置
│   └── add_custom_kernel.cpp # Ascend C 算子内核
└── scripts/                # 辅助 / 测试 / 验证脚本
    ├── test_add_custom.py  # 功能验证脚本（NPU 结果 vs 参考结果）
    ├── run_test.sh         # 一键运行验证
    └── clean.sh            # 清理构建产物
```

## 4. 编译命令

在工程根目录（`add_custom/`）下执行：

```bash
# 1) 加载 CANN 环境（按实际安装路径修改）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2) 执行构建（build.sh 内部调用 CMake 完成 Host + Kernel 编译并打包）
bash build.sh
```

可选参数：

```bash
bash build.sh -h            # 查看帮助
bash build.sh -c            # 构建前先清理旧产物
bash build.sh -j 8          # 指定并行任务数（默认 4）
```

构建成功后，产物输出到 `build/` 目录：

```
build/
├── kernel/add_custom_kernel.o      # Ascend C 编译产物
├── host/libadd_custom_host.so      # Host 侧共享库
└── pkg/add_custom/                 # 可直接导入的算子包
    ├── kernel/
    ├── op_host/
    └── op_def/
```

> 说明：`build/` 为构建产物目录，**不属于交付内容**；交付目录只包含根目录的
> `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项。

## 5. 验证方法

1. 将构建产物安装到 CANN 自定义算子目录（或临时加入算子搜索路径）：
   ```bash
   cp -r build/pkg/add_custom ${ASCEND_HOME_PATH}/opp/vendors/
   ```
2. 运行验证脚本（在工程根目录下）：
   ```bash
   bash scripts/run_test.sh
   # 或直接：
   python3 scripts/test_add_custom.py --shape 4,8
   ```
   脚本会构造随机 `float16` 二维输入，在 NPU 上执行 `add_custom`，并与 CPU 参考结果
   `x + y` 对比，输出最大误差与 PASS/FAIL 结论。

## 6. 注意事项

- 本算子固定 `float16` / `ND`，如需扩展其他数据类型或高维 Shape，请同步修改
  `op_def/add_custom.json`、`add_custom_tiling.cpp` 与 `add_custom_kernel.cpp`。
- tiling 块大小 `BLOCK_LEN = 16`（对应 32 字节），可按 UB 剩余空间调大以提升吞吐。
- 本仓库不包含任何 Git 元数据、缓存、编译产物、日志或压缩包，可整目录直接复制交付。
