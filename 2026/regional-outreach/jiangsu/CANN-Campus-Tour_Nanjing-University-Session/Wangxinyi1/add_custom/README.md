# add_custom 自定义算子

Ascend C 实现的逐元素加法算子：**z = x + y**。

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 x | 2D 张量 `[N2, N1]`，`float16`，`ND` 格式 |
| 输入 y | 2D 张量 `[N2, N1]`，`float16`，`ND` 格式 |
| 输出 z | 2D 张量 `[N2, N1]`，`float16`，`ND` 格式 |
| 广播 | 不支持，要求 x、y 形状完全一致（Tiling 阶段校验） |

## 2. 目录结构

```
add_custom/
├── README.md
├── build.sh                        # 构建脚本（编译 + msopbuild 打包安装）
├── op_def/
│   └── add_custom.json             # 算子定义（op_def）：输入/输出、数据类型、格式、tiling、kernel
├── op_host/                        # host 侧 Tiling
│   ├── CMakeLists.txt
│   ├── inc/
│   │   └── add_custom_tiling.h     # TilingParams 共享结构体（与 op_kernel/inc 保持同步）
│   └── src/
│       └── add_custom_tiling.cpp   # Tiling 实现：形状校验 + 计算 totalSize / blockNum
├── op_kernel/                      # device 侧 Ascend C kernel
│   ├── CMakeLists.txt
│   ├── inc/
│   │   └── add_custom_tiling.h     # TilingParams 共享结构体（与 op_host/inc 保持同步）
│   └── src/
│       └── add_custom_kernel.cpp   # Ascend C 内核实现
└── test/
    └── test_add_custom.py          # 功能验证脚本（需 NPU 环境）
```

## 3. 实现要点

### 3.1 Kernel（`op_kernel/src/add_custom_kernel.cpp`）

- ND 格式内存连续，将 2D 张量按 1D 元素序列处理；
- 按 AI Core 数量**静态均分**数据（`coreStep = totalSize / blockNum`，余数归末尾 core），
  无核间同步开销；
- 每个 core 内分块循环（块大小 16K Half 元素 / 32KB）：
  1. `DataCopy`：GM → UB，搬运 x、y 当前块到 A/B 队列；
  2. `Add`：向量单元执行逐元素加法；
  3. `DataCopy`：UB → GM，结果写回 z；
- 使用 `TPipe` / `TQue` 管理 UB 队列资源，A/B 队列入队、L 队列写回，
  三个队列合计约 96KB，兼容 910 系列 AI Core 的 UB 预算。

### 3.2 Tiling（`op_host/src/add_custom_tiling.cpp`）

- 通过 `register::TilingContext` 读取 x、y 形状；
- 校验两输入元素总数一致（否则返回错误码）；
- 计算并下发两个 tiling 字段（顺序与 `TilingParams` 结构体、op_def JSON 中
  `tiling.data` 声明一致）：
  - `totalSize`：元素总数 `N2 * N1`；
  - `blockNum`：参与计算的 AI Core 数（`context.GetBlockDim()`）。

### 3.3 算子定义（`op_def/add_custom.json`）

- 三个张量均为 `float16` / `ND` / 2D 变长维 `?N2, ?N1`；
- `tiling` 节点声明 host 侧 C++ Tiling 函数 `AddCustomTiling` 及其数据字段；
- `kernel` 节点指向 Ascend C 源文件 `add_custom_kernel.cpp`。

## 4. 构建与部署（CANN 8.x）

在**已安装 CANN 8.x toolkit 的 Linux 环境**中执行：

```bash
cd add_custom
bash build.sh
```

`build.sh` 依次完成：

1. `source set_env.sh` 加载 CANN 环境；
2. CMake 编译 host 侧 Tiling → `libadd_custom_host.so`；
3. CMake 编译 Ascend C kernel → `libadd_custom_kernel.so`；
4. `msopbuild -gen` 按 op_def JSON 生成自定义算子包；
5. `msopbuild -install` 安装到 CANN 环境。

> 说明：`msopbuild` 的具体参数随 CANN 小版本可能略有差异，如与本地版本不符，
> 请对照 CANN 文档「自定义算子开发」章节中的构建命令调整 `build.sh` 第 4、5 步。

## 5. 功能验证

算子安装后，在 NPU 环境运行：

```bash
python test/test_add_custom.py
```

脚本会构造 `float16` 随机输入，将算子输出与 numpy `x + y` 按相对误差比对，
覆盖常规形状（256×1024）与非对齐小形状（7×13）。
脚本中 `from msop import add_custom` 的导入方式请按本地 CANN 版本生成的包调整。

## 6. 约束与假设

- 元素总数需在 `int32` 范围内（`totalSize <= 2^31 - 1`），Tiling 阶段校验；
- 假设输入张量在 GM 上连续存储（ND 2D 格式默认满足）；
- 目标芯片：910 系列（Ascend C 工具链编译，其他 Ascend C 兼容芯片可直接复用）。
