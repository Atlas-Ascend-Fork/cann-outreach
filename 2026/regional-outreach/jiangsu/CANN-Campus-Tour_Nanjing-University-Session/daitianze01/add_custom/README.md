# add_custom 自定义算子

## 1. 算子功能

`add_custom` 算子使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

- 算子类型：`AddCustom`
- 核函数名：`add_custom`
- Shape：2 维 `[N2, N1]`
- 数据类型：`float16`
- 数据格式：`ND`

**Tiling 约束**：总数据量 `totalLength = N2 * N1` 需能被 `BLOCK_DIM * BUFFER_NUM * TILE_NUM = 1 * 2 * 8 = 16` 整除，例如 `[16, 512]`、`[32, 1024]` 等形状均满足。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas A2 系列训练/推理产品（默认构建目标 `ascend910b`） |
| 软件 | CANN Toolkit（Linux 环境，含 ASC CMake modules） |
| 依赖 | CMake >= 3.19，Python 3（仅验证脚本需要 numpy） |

如需适配其他 AI 处理器系列，请同步修改顶层 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES` 与 `op_host/add_custom.cpp` 中的 `AddConfig("ascend910b")`。

## 3. 工程结构

```
add_custom
├── op_host/
│   ├── add_custom.cpp        # 算子原型注册、shape 推导、Tiling 实现
│   └── CMakeLists.txt        # Host 侧构建配置
├── op_kernel/
│   ├── add_custom.cpp        # Kernel 侧算子实现（核函数）
│   ├── add_custom_tiling.h   # Host 与 Kernel 共用的 Tiling 数据结构
│   └── CMakeLists.txt        # Kernel 侧构建配置
├── scripts/
│   ├── gen_data.py           # 生成测试数据与 golden 数据
│   └── verify_result.py      # 结果校验脚本
├── build.sh                  # 构建入口脚本
├── CMakeLists.txt            # 工程顶层构建配置
└── README.md
```

## 4. 编译命令

在装有 CANN Toolkit 的 Linux 环境下，于工程根目录执行：

```bash
# 方式一：自动探测 CANN 安装路径（默认 /usr/local/Ascend/ascend-toolkit/latest）
./build.sh

# 方式二：显式指定 CANN Toolkit 路径
./build.sh /usr/local/Ascend/ascend-toolkit/latest
```

编译成功后，在 `build/` 目录下生成自定义算子安装包 `custom_opp_*.run`。

## 5. 部署

将编译产物安装到 CANN 环境：

```bash
./build/custom_opp_*.run --install-path=${HOME}/
source ${HOME}/vendors/customize/bin/set_env.bash
```

## 6. 验证方法

1. **生成测试数据**（默认 shape `[16, 512]`，可指定其他二维 shape）：

   ```bash
   cd scripts
   python3 gen_data.py          # 或 python3 gen_data.py 32 1024
   ```

   生成 `x.bin`、`y.bin` 和期望输出 `golden.bin`。

2. **调用算子执行**：使用 aclnn 单算子调用方式（编译部署后由 `npu_op_code_gen` 生成的 `aclnnAddCustom` 接口）加载 `x.bin`、`y.bin` 运行算子，得到输出 `z.bin`。

3. **校验结果**（在含 `z.bin` 与 `golden.bin` 的目录下执行）：

   ```bash
   python3 verify_result.py
   ```

   输出 `[INFO] verify result: PASS` 表示实际输出与期望结果一致。

## 7. 实现说明

- **Kernel 侧**（`op_kernel/add_custom.cpp`）：采用 `CopyIn -> Compute -> CopyOut` 流水结构，双缓冲（`BUFFER_NUM = 2`）提升搬运与计算的并行度；每个 AI Core 将数据分为 `TILE_NUM = 8` 块，逐块搬入 Unified Buffer 后调用矢量加法指令 `Add` 完成逐元素相加，再搬回 GlobalMemory。
- **Host 侧**（`op_host/add_custom.cpp`）：完成算子原型注册（输入 `x`、`y`，输出 `z`，均为 `float16`/`ND`）、shape 推导（z 与 x 同 shape）与 Tiling 计算（设置核数与分块数，通过 `AddCustomTilingData` 传递给核函数）。
