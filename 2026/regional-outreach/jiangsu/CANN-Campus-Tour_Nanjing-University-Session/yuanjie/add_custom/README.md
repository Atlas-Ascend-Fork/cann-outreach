# add_custom 自定义算子

基于 **Ascend C** 编程语言开发的逐元素加法算子，面向昇腾 AI 处理器（NPU）实现 `z = x + y`。

## 1. 算子功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom` |
| 数学公式 | `z = x + y`（逐元素加法） |
| 输入 | `x`, `y`：两个张量，Shape 为 2 维 `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 输出 | `z`：一个张量，Shape 为 2 维 `[N2, N1]`，数据类型 `float16`，数据格式 `ND` |
| 计算类型 | 向量（Vector）逐元素运算 |
| 并行策略 | Host 侧 Tiling 按 AI Core 数量将总数据量等分切分，每个 AI Core 处理自己的数据分片；Kernel 侧以 32 个 fp16 元素（64 字节）为向量粒度循环搬运与计算 |

### 实现要点

- **Kernel 侧**（`op_kernel/add_custom_kernel.cpp`）：
  - 使用 `kernel_operator.h` 提供的 Ascend C 接口；
  - `GetTiling()` 读取 Host 侧 Tiling 数据（总长度、每核分片长度）；
  - `GetBlockIdx()` 确定当前 AI Core 负责的分片，末核自动裁剪防止越界；
  - 以 `CopyIn`（GM→L1）、向量 `Add`、`CopyOut`（L1→GM）三步循环完成逐块计算；
  - 使用 `AllocTensor` / `FreeTensor` 管理 L1（Unified Buffer）空间。
- **Host 侧**（`op_host/add_custom_tiling.cpp`）：
  - 校验输入（2 个输入、2 维 `[N2, N1]`、shape 一致）；
  - 计算 `totalLen = N2 * N1`，按 `GetAICoreNum()` 做向上取整等分，填充 `TilingData`。

## 2. 适用环境

| 项目 | 要求 |
| --- | --- |
| 软件 | CANN 8.x（Ascend C 开发工具链，包含 bisheng 交叉编译器） |
| 硬件 | 昇腾 AI 处理器（Atlas 300I / Atlas 800 系列等 AI Core 设备） |
| 驱动 | 已安装昇腾驱动与固件（`npu-smi info -l` 可枚举设备） |
| 系统工具 | CMake ≥ 3.16、g++（Host 侧编译）、Python 3（验证脚本） |
| Python 依赖 | `numpy`、CANN Python 运行时（`import acl` 可用） |

## 3. 目录结构

```
add_custom/
├── op_host/                     # Host 侧实现
│   ├── add_custom_tiling.h      # TilingData 结构定义（Host/Kernel 共享）
│   └── add_custom_tiling.cpp    # Tiling 函数实现（校验 + 数据切分）
├── op_kernel/                   # Kernel 侧实现
│   └── add_custom_kernel.cpp    # Ascend C 向量核（z = x + y）
├── scripts/                     # 辅助与验证脚本
│   ├── test_add_custom.py       # NPU 功能验证脚本（参考实现 + 容差比对）
│   └── check_env.sh             # 开发/运行环境检查脚本
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 构建配置
└── README.md                    # 本说明文档
```

## 4. 编译方法

### 4.1 准备环境

```bash
# 导出 CANN 环境变量（路径按实际安装位置调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 可选：检查环境是否就绪
bash scripts/check_env.sh
```

### 4.2 执行构建

```bash
cd add_custom
./build.sh            # Release 构建（默认）
./build.sh -d         # Debug 构建
./build.sh -c         # 清理后重新构建
```

构建产物：

```
build/
├── kernel/add_custom_kernel.o          # Ascend C 内核目标文件
├── host/libadd_custom_tiling.so        # Host 侧 tiling 动态库
└── package/                            # 整理后的算子目录布局
    ├── kernel/add_custom_kernel.o
    └── host/libadd_custom_tiling.so
```

> 说明：本工程的 CMake 构建覆盖 Kernel 交叉编译与 Host tiling 库编译两个阶段。
> 若需注册进完整 CANN 算子库（生成 `.opkg` / 写入 op 包），还需补充 op 描述文件
> （`op.def`、`proto`、`json` 等）并使用 CANN 算子构建工具链打包，具体随
> CANN 版本模板调整；本工程聚焦于 Ascend C 内核与 Tiling 的核心实现。

## 5. 验证方法

### 5.1 功能验证（NPU）

```bash
# 使用构建产物验证（默认 shape [16, 64]）
python3 scripts/test_add_custom.py --op-dir build/package

# 自定义 shape 与随机种子
python3 scripts/test_add_custom.py --n2 32 --n1 128 --seed 42 --device 0
```

验证流程：

1. 用 numpy 构造随机 `float16` 输入 `x`, `y`（Shape `[N2, N1]`，连续存储满足 ND）；
2. 计算参考结果 `z_ref = x + y`（numpy，float16）；
3. 通过 acl 运行时在 NPU 上调度 `add_custom` 算子得到 `z`；
4. 逐元素比对，按 `rtol=1e-2, atol=1e-2`（float16 量化容差）判定：
   - 输出 `[PASS]`：结果一致，验证通过；
   - 输出 `[FAIL]` 并给出最大绝对误差，定位问题。

### 5.2 环境自检

```bash
bash scripts/check_env.sh
```

检查项：`ASCEND_HOME_PATH`、NPU 设备与驱动（`npu-smi`）、`python3 + numpy`、
`acl` 可导入、`bisheng` / `g++` 编译器是否就绪，全部通过时提示可执行构建。

## 6. 注意事项

- `TilingData` 结构（`op_host/add_custom_tiling.h`）为 Host/Kernel 共享布局，
  修改字段时两侧须保持严格一致；
- 向量粒度 `kVecUnitLen = 32` 个 fp16 元素（64 字节），与向量计算单元宽度对齐；
  末块不足 32 个元素时由 Kernel 循环自动按实际长度处理；
- 多核切分采用向上取整等分，最后一个 AI Core 在 Kernel 侧按 `totalLen` 裁剪，
  保证任意 `N2 * N1`（含不能被核数整除的情况）均不越界。
