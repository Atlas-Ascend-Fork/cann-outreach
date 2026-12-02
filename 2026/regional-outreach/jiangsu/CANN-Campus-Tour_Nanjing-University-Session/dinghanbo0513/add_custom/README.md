# add_custom

Ascend C 自定义算子工程，实现两个 float16 张量的逐元素加法：

```text
z = x + y
```

## 1. 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `AddCustom`（交付目录名 `add_custom`） |
| 输入 | `x`、`y`，2 维 `[N2, N1]`，`float16`，`ND` |
| 输出 | `z`，形状与输入相同，`float16`，`ND` |
| 计算 | `z[i] = x[i] + y[i]`，逐元素相加，不支持广播 |
| 形状约束 | `x` 与 `y` 必须同为 2 维且形状完全一致 |
| 空张量 | 支持 `N2 * N1 == 0`，此时输出空张量 |
| 动态 shape | 按运行时的 origin shape 计算元素总数；当前未实现动态 tiling 缓存 |

## 2. 适用环境

- Ascend 910B（`ascend910b`），CANN 8.5.0 及以上版本。
- Linux 构建主机，CMake 3.16 及以上，Bash，Python 3（CANN 的
  `npu_op_code_gen` 依赖）。
- 已安装 CANN Toolkit，并能通过 `ASCEND_HOME_PATH/bin/setenv.bash`
  配置环境。
- 工程使用 CANN 的 `npu_op_*` CMake 接口构建 aclnn 自定义算子包；
  不包含 TensorFlow/PyTorch 框架插件。

如果使用其他 SoC，需要同时修改：

1. `op_host/add_custom.cpp` 中 `AddConfig(...)` 的目标芯片；
2. `build.sh` 中的 SoC 白名单；
3. 如 UB 容量不同，按需调整 `op_kernel/add_custom.cpp` 中的
   `TILE_DATA_NUM`。

## 3. 目录结构

```text
add_custom/
├── CMakeLists.txt
├── build.sh
├── README.md
├── op_host/
│   ├── CMakeLists.txt
│   ├── add_custom.cpp
│   └── add_custom_tiling.h
├── op_kernel/
│   ├── CMakeLists.txt
│   └── add_custom.cpp
└── scripts/
    ├── check_env.sh
    └── verify_project.sh
```

- `op_host/`：算子原型注册、shape/dtype 推导、Tiling 计算，以及 Host/Kernel
  共用的 Tiling 数据结构。
- `op_kernel/`：AI Vector Core 上的加法 Kernel。
- `scripts/`：环境检查和交付结构静态校验脚本。
- `build.sh`：构建入口。
- `CMakeLists.txt`：CANN Ascend C 算子工程构建配置。

## 4. 编译

```bash
cd add_custom
chmod +x build.sh scripts/*.sh

# 可选：确认 CANN、CMake、Python 和 NPU 环境
bash scripts/check_env.sh

# 默认目标为 ascend910b
./build.sh --soc ascend910b -j 8
```

常用选项：

```text
-s, --soc <soc>   目标 SoC，默认 ascend910b
-j, --jobs <n>    并行编译任务数，默认 nproc
-c, --clean       先删除 build/ 再重新配置
-h, --help        查看帮助
```

构建成功后，`build/` 下会生成 `customize_*.run` 算子包以及自动生成的
aclnn 头文件/库。`build/` 是编译产物目录，不应随源码交付。

如需安装到当前 CANN 环境：

```bash
./build/customize_*.run
```

## 5. 验证方法

### 5.1 交付结构静态检查（不需要编译）

```bash
bash scripts/verify_project.sh
```

该脚本检查：

- 根目录是否严格只有题目要求的六项；
- `op_host/`、`op_kernel/`、`scripts/` 中的必要文件是否齐全；
- 是否混入 `.git/`、`.gitignore` 等 Git 元数据；
- 是否混入 `build/`、`*.o`、`*.so`、`*.run`、日志或压缩包等产物；
- 关键实现标记是否存在。

### 5.2 环境检查

```bash
bash scripts/check_env.sh
```

检查 `ASCEND_HOME_PATH`、`cmake`、`python3` 和 `npu-smi` 是否可用。该脚本
不会编译或运行算子。

### 5.3 上板功能验证（需要编译并安装算子包）

1. 按第 4 节完成编译并安装 `customize_*.run`。
2. 使用 CANN 的 aclnn 接口创建两个形状为 `[N2, N1]`、类型为 `float16`、
   格式为 `ND` 的输入张量，以及同形状输出张量。
3. 调用自动生成的接口：

   ```cpp
   aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize, &executor);
   aclnnAddCustom(workspace, workspaceSize, executor, stream);
   ```

4. 将设备上的 `z` 拷贝回 Host，与 CPU 参考结果 `x + y` 比较。建议使用
   绝对误差 `1e-3` 作为 float16 的验收阈值，并覆盖以下用例：
   - `[1, 1]`、`[2, 3]` 等小 shape；
   - 元素总数不是 32 字节整数倍的 shape，例如 `[3, 7]`；
   - 元素总数不能被 AI Vector Core 数整除的 shape；
   - 全负数、包含 0、较大值等边界输入；
   - `[0, N]` 或 `[N, 0]` 空张量。

本工程不包含测试二进制，也不在构建时自动执行测试；测试/验证脚本统一放在
`scripts/` 下。

## 6. 实现说明

### Host 侧

- `TilingFunc` 校验输入是否为 2 维、shape 是否一致、数据类型是否为
  `float16`。
- 将二维 shape 展平为 `totalLength = N2 * N1`。
- `blockDim = min(可用 AI Core 数, max(totalLength, 1))`，保证每个启动的核
  至少处理一个元素。
- TilingData 只保存 `totalLength`；每个核负责的区间由 Kernel 根据
  `blockIdx` 和 `blockNum` 计算，天然支持不能整除的情况。
- `InferShape` 将输入 shape 原样传给输出；`InferDataType` 传递 `float16`。

### Kernel 侧

- 每个核处理一段连续的全局元素区间：
  `base = totalLength / blockNum`，前 `totalLength % blockNum` 个核各多处理
  一个元素。
- 每个核按 4096 个元素一块处理，使用 `BUFFER_NUM = 2` 的双缓冲流水。
- 所有 GM 与 UB 之间的搬运都使用 `DataCopyPad`，因此输入起始地址和尾块长度
  不要求 32 字节对齐。
- 计算使用 `AscendC::Add`，输出通过 `DataCopyPad` 写回 GM。
- `totalLength == 0` 时 Kernel 直接返回。

## 7. 约束与说明

- 仅支持 2 维、`float16`、`ND`、同 shape 的 `x`/`y`；不支持广播、类型提升
  或多 dtype。
- 元素总数按 `uint32_t` 传递；超大张量（超过 `UINT32_MAX` 个元素）不在当前
  实现范围内。
- 默认只注册 `ascend910b`。更换芯片时请同步修改 Host 注册和构建脚本。
- 交付目录中不包含 `.git`、构建产物、日志或压缩包；`build/` 由
  `build.sh` 在本地生成。
