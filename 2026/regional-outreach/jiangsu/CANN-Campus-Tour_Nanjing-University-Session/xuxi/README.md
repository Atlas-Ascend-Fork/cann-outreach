# add_custom 算子

## 算子说明

| 项目 | 内容 |
|------|------|
| 算子名称 | `add_custom`（注册名 `AddCustom`） |
| 功能 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| Shape | 2 维 `[N2, N1]`（x 与 y 必须同 shape，输出 z 与输入同 shape） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |

## 目录结构

```
AddCustom
├── CMakeLists.txt            // 工程 CMakeLists.txt（构建目标：ascend910b）
├── README.md
├── op_host                   // Host 侧实现
│   ├── CMakeLists.txt
│   └── add_custom.cpp        // 算子原型注册、shape 推导、Tiling 实现
└── op_kernel                 // 核函数（Kernel）侧实现
    ├── CMakeLists.txt
    ├── add_custom.cpp        // 核函数实现（z = x + y）
    └── add_custom_tiling.h   // Tiling 数据结构定义（Host/Kernel 共享）
```

## Tiling 策略

- **Host 侧**：总元素数 `totalLength = N2 * N1`。参与核数 `blockNum = min(MAX_BLOCK_NUM=32, ceil(totalLength / TILE_LENGTH))`，通过 `SetSimdNumBlocks` 设置；每个核分得的块长 `totalLength / blockNum`，余数由最后一个核处理。
- **Kernel 侧**：每个核按 `TILE_LENGTH = 128` 个元素分块处理本核数据；不足 128 个元素的尾部单独处理一遍。`MTE2`（搬运入）→ `V`（`AscendC::Add` 计算）→ `MTE3`（搬运出）三级流水通过 `SetFlag`/`WaitFlag` 同步。
- 该策略对任意满足 `N2 * N1 >= 1` 的 2 维规模均成立（数据按 ND 行主序展平为一维处理）。

## 编译

前提：Linux 环境，已安装 CANN 8.0 及以上（`npu_op_*` CMake 接口，CANN 8.0.RC2+），如 Atlas 800I A2 / Atlas 300I Duo（Ascend 910B）设备环境。

```bash
cd AddCustom
cmake -S . -B build
cmake --build build --target binary package --parallel 8
```

编译成功后，`build/` 目录下生成 `.run` 格式的算子安装包（`custom_opp_*.run`）。

## 安装

```bash
./build/custom_opp_*.run
```

按提示安装到 CANN 目录（custom operator package 路径），安装后算子即可在图中使用。

## 调用示例（aclnn 接口）

`npu_op_code_gen` 在构建时自动生成 aclnn 调用接口，以下为伪代码示意（确切签名以生成的头文件为准）：

```cpp
size_t workspaceSize = 0;
void *workspace = nullptr;

aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize);
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize);
}
aclnnAddCustom(workspace, workspaceSize, x, y, z, stream);
```

## 目标芯片

默认构建目标为 `ascend910b`（Atlas A2 系列）。如需适配其他芯片，需同步修改三处：

1. 顶层 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`
2. `op_host/add_custom.cpp` 中的 `AddConfig("ascend910b")`
3. `op_host/add_custom.cpp` 中的 `MAX_BLOCK_NUM`（不同芯片的向量核数不同，如 Ascend 310 系列为 20）

## 验证建议

- 编译通过后，可用随机 float16 数据通过 aclnn 接口调用算子，与 Host 侧逐元素加结果比对（关注最大绝对误差，float16 下建议阈值 ≤ 1e-2 相对误差）。
- 建议覆盖以下规模：`[256, 64]`（整块）、`[128, 129]`（含尾部非对齐块）、`[1, 127]`（小于一个块）。
- 本机（Windows）无 CANN 工具链，可在华为云沙箱（Atlas A2 环境）中远程构建与验证。
