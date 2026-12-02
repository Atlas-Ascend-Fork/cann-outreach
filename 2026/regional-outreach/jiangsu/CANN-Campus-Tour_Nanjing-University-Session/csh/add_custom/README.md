# AddCustom 算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，即 **z = x + y**。

| 项目 | 规格 |
| --- | --- |
| 算子名称 | AddCustom（核函数入口 `add_custom`） |
| 数学公式 | `z = x + y`（逐元素） |
| Shape | 2 维 `[N2, N1]`（kernel 实现与维数解耦，支持任意秩 ND 张量） |
| 数据类型 | `float16` |
| 数据格式 | `ND` |
| 开发框架 | Ascend C（CANN 8.x 自定义算子工程，aclnn 单算子 API 调用） |

## 目录结构

```
add_custom
├── CMakeLists.txt              # 顶层：算子包声明，添加 op_host / op_kernel 子目录
├── build.sh                    # 一键编译脚本（Linux + CANN 环境）
├── op_host
│   ├── CMakeLists.txt          # Host 侧构建：aclnn 代码生成 + Tiling 库 + aclnn 调用库
│   └── add_custom.cpp          # 算子原型注册（OpDef）、InferShape/InferDataType、Tiling 实现
├── op_kernel
│   ├── CMakeLists.txt          # Kernel 侧构建：核函数编译
│   ├── add_custom.cpp          # 核函数实现：多核切分 + 三级流水 + 尾块对齐处理
│   └── add_custom_tiling.h     # Tiling 数据结构（Host / Kernel 共享）
└── test
    ├── CMakeLists.txt          # 验证工程构建
    └── main.cpp                # aclnn 调用 + 逐元素精度验证
```

## 实现要点

1. **多核切分（Host Tiling）**：将展平后的 `totalLength` 个元素按芯片 AIV 核数均分为
   连续块（每核 `lengthPerCore` 个元素，向上取整到 16 的倍数，保证 32B 搬运对齐），
   通过 `context->SetBlockDim(blockNum)` 配置启动核数。
2. **核内流水（Kernel）**：每核内部按 `tileLength`（≤ 4096 元素）一个 tile 执行
   “搬入 → 计算 → 搬出”三级流水，利用 `TQue` 双缓冲队列使 MTE2（GM→UB）、V（向量计算）、
   MTE3（UB→GM）硬件单元异步重叠；计算使用 `Add`（`VectorAdd`）向量指令批量完成。
   UB 占用：3 个队列 × 双缓冲 × 8KB = 48KB，远小于 AIV 核 192KB UB 容量。
3. **尾块处理**：每核最后一块可能不足 32B 对齐，使用 `DataCopyPad` 搬运；
   计算时向上补到 8 的倍数（half 向量单位，`DataCopyPad` 已在 UB 内补齐 32B，不会越界），
   搬出时仅写回有效元素，保证任意 shape（包括非对齐尺寸）下结果正确。
4. **空张量保护**：`totalLength == 0` 时 Host/Kernel 均安全返回。

## 编译与部署

> 需要在**已安装 CANN 工具包的 Linux 机器**（如 Atlas 800I A2 / 910B 环境）上执行。
> 本仓库代码在 Windows 开发机上编写，无法在本地编译设备侧代码。

```bash
# 1. 加载 CANN 环境变量（每次新开终端执行）
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 路径以实际安装为准

# 2. 编译算子包
cd add_custom
bash build.sh
# 等价于：
#   cmake -S . -B build
#   cmake --build build --target binary package --parallel 8
# 产物：build/custom_opp_*.run

# 3. 部署算子包（默认安装到 $ASCEND_OPP_PATH/vendors/customize/）
./build/custom_opp_*.run

# 4. 设置单算子 API 动态库路径
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

## 运行验证

```bash
cd add_custom/test
mkdir -p build && cd build
cmake ..
make -j

# 默认 shape [8, 2048]
../output/execute_add_op
# 或自定义 2D shape：
../output/execute_add_op 4 17      # [4, 17]（非对齐尺寸）
../output/execute_add_op 8192 1024 # [8192, 1024]
```

验证程序通过 aclnn 接口（`aclnnAddCustomGetWorkspaceSize` / `aclnnAddCustom`）执行算子，
将 `z` 拷回 Host 后与 `x + y` 逐元素精确比对，输出 `test pass` 即表示通过。

## 切换目标芯片

默认构建目标为 `ascend910b`（Atlas A2 系列）。如需其他型号（如 `ascend910_93`、`ascend310p`），
需同时修改两处并保持一致：

1. `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`（或编译时 `-DASCEND_SOC_SERIES=xxx` 覆盖）；
2. `op_host/add_custom.cpp` 中 `this->AICore().AddConfig("xxx")`。

Tiling 中的 AIV 核数通过 `PlatformAscendC::GetCoreNumAiv()` 运行时获取，无需按型号修改。

## 参考

- CANN《Aclnn 算子工程化开发快速入门》（Ascend C 自定义算子 AddCustom 示例）
- CANN 8.2《基于自定义算子工程的算子开发》
- 算子包部署、`npu_op_*` CMake 接口：CANN 编程指南 - 算子工程编译 / 部署
