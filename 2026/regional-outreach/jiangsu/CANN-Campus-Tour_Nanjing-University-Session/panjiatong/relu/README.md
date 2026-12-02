# Relu 算子（Ascend C）

基于 Ascend C 框架开发的逐元素 ReLU 激活算子：`y = max(0, x)`。

## 算子属性

| 项目 | 说明 |
|------|------|
| 算子名称 | Relu |
| 输入 | `x`：float16，ND 格式 |
| 输出 | `y`：float16，ND 格式 |
| Shape | 4 维 `[N4, N3, N2, N1]`（逐元素算子，其他维数同样适用） |
| 计算 | `y = max(0, x)` |

## 目录结构

```
relu
├── CMakeLists.txt            // 顶层工程（声明算子包、构建目标）
├── build.sh                  // 一键编译脚本
├── op_host
│   ├── CMakeLists.txt        // Host 侧构建（aclnn 代码生成、Tiling 库）
│   └── relu.cpp              // 算子原型注册、Shape/DataType 推导、Tiling 实现
├── op_kernel
│   ├── CMakeLists.txt        // Kernel 侧构建
│   ├── relu.cpp              // 核函数实现（多核切分 + 双缓冲流水线）
│   └── relu_tiling.h         // Tiling 数据结构（Host/Kernel 共用）
└── test
    ├── CMakeLists.txt        // 验证测试工程构建
    └── main.cpp              // aclnn 单算子 API 调用验证（4 维 shape，正负混合数据）
```

## 环境要求

- 带昇腾 AI 处理器的 Linux 主机（如 Atlas 300I Duo、Atlas 800I A2 训练/推理服务器等）
- **CANN >= 8.0.RC1**（本工程采用 CANN 8.x Aclnn 算子工程化开发范式：`npu_op_*` CMake 接口 + `gert::TilingContext`）
- CMake >= 3.19，GCC/G++ >= 7.5，Python

> 说明：本工程无法在 Windows 下编译（Ascend C 工具链仅支持 Linux），需将本目录拷贝到昇腾 Linux 主机上构建。

## 编译命令

```bash
# 0.（如脚本在 Windows 生成）消除 Windows 换行符
dos2unix build.sh

# 1. 加载 CANN 环境变量（安装路径不同请修改）
source /usr/local/Ascend/cann/set_env.sh

# 2. 编译算子包（生成 build/*.run 安装包）
cd relu
./build.sh
# 或手动执行：
#   cmake -S . -B build
#   cmake --build build --target binary package --parallel 8

# 3. 部署算子包（aclnn 调用前必须执行）
./build/*.run
# 部署后位于 $ASCEND_OPP_PATH/vendors/customize/，并设置动态库搜索路径：
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

**构建目标配置**：顶层 `CMakeLists.txt` 的 `ASCEND_SOC_SERIES` 与 `op_host/relu.cpp` 的
`AddConfig(...)` 两处必须一致，按板卡型号修改（默认 `Ascend910B`）。
常用取值：`Ascend310` / `Ascend310P` / `Ascend910B` / `Ascend910B3` / `Ascend910C` 等。
cmake 时可用 `-DASCEND_SOC_SERIES=Ascend310P` 覆盖，但需同步修改 `AddConfig`。

## 运行验证测试（可选）

```bash
cd relu/test
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_relu_op    # 预期输出：test pass
```

测试使用 4 维 shape `[2, 3, 16, 73]`（共 7056 个元素，非 16 的倍数），
可覆盖多核切分、32B 对齐搬运与尾段非对齐（DataCopyPad）路径。

## 实现要点

| 要点 | 说明 |
|------|------|
| 多核切分 | Tiling 配置 `NUM_BLOCKS=8` 个 AICore；Kernel 用 `AscendC::GetBlockIdx()` 切分数据段，不能整除时余数并入最后一个核 |
| 双缓冲流水线 | `TPipe` + `TQue(VECIN/VECOUT)`，`BUFFER_NUM=2`，CopyIn → Compute → CopyOut |
| 对齐处理 | `DataCopy` 要求 `count * sizeof(half)` 为 32B 对齐（元素数 16 的倍数）；尾段不足 16 元素时用 `DataCopyPad`（搬入右侧填充至 32B，搬出自动丢弃填充） |
| Relu 计算 | `AscendC::Relu(y, x, count)`；若所用 CANN 版本无该接口，注释中给出了 `AscendC::Maxs(y, x, half(0), count)` 替代写法 |

## 可调参数

| 参数 | 位置 | 说明 |
|------|------|------|
| `NUM_BLOCKS` | `op_host/relu.cpp` | 启动的 AICore 数。310 系列为 8；910B 可提高到 20/24（不超过板卡实际核数） |
| `TILE_SIZE` | `op_kernel/relu.cpp` | 单次搬运/计算块大小（元素数），必须为 16 的倍数 |
| `BUFFER_NUM` | `op_kernel/relu.cpp` | 双缓冲队列深度 |

## 常见问题

- **`find_package(ASC REQUIRED)` 失败**：未加载 CANN 环境变量或 CANN 版本过低（需 >= 8.0.RC1）。
- **编译报 `SetSimdNumBlocks` 未定义**：改用 `context->SetBlockDim(NUM_BLOCKS)`。
- **编译报 `Relu` 未定义**：改用注释中的 `AscendC::Maxs` 写法。
- **运行报动态库找不到**：检查 `LD_LIBRARY_PATH` 是否包含 `op_api/lib`，以及算子包是否已部署。
