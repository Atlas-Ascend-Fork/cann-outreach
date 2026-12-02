# gcd123 — AscendC 求最大公约数算子

基于 CANN 自定义算子工程（AscendC 框架）实现的逐元素 GCD（Greatest Common Divisor，最大公约数）算子，支持 4 维 Shape 的 Broadcast。

## 算子规格

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `gcd123` |
| 功能描述 | 求最大公约数（逐元素） |
| 输入 | `self`：float16 / ND；`other`：float16 / ND |
| 输出 | `out`：float16 / ND |
| Shape | 4 维 `[N4, N3, N2, N1]` |
| Broadcast | `self` 与 `other` 逐维相等或其一为 1；`out` shape = 两者广播结果（逐维取较大值） |
| 数据类型 | float16 |
| 数据格式 | ND |
| 开发框架 | AscendC（CANN 自定义算子工程） |

## 计算语义

1. 输入 float16 值转为 `int32`（向零截断，如 `3.7 → 3`，`-3.7 → -3`）；
2. 按绝对值做欧几里得算法：`gcd(a, b) = gcd(|a|, |b|)`；
3. 边界约定：`gcd(0, 0) = 0`，`gcd(a, 0) = |a|`；
4. 结果转回 float16 输出（GCD 不超过输入绝对值，float16 范围内必可精确表示）；
5. 输入含 NaN / Inf 时行为未定义；
6. 任一维度为 0 时输出为空张量，算子正常返回。

## 目录结构

```
gcd123
├── CMakeLists.txt            // 工程入口（npu_op_package 声明）
├── build.sh                  // 编译入口脚本（环境检查 → cmake → 打包）
├── design.md                 // 算子设计文档
├── README.md                 // 使用文档（规格/构建/部署/验证）
├── op_host
│   ├── CMakeLists.txt        // aclnn 代码生成 + tiling 库构建
│   └── gcd123.cpp            // 算子原型注册、InferShape/InferDataType、Tiling 实现
├── op_kernel
│   ├── CMakeLists.txt        // 核函数构建
│   ├── gcd123.cpp            // AscendC 核函数（逐元素 GCD + broadcast 索引映射）
│   └── gcd123_tiling.h       // TilingData 结构体（host/kernel 共享）
├── scripts
│   ├── install.sh            // 部署 .run 包并配置 LD_LIBRARY_PATH
│   ├── upgrade.sh            // 卸载旧版本 + 安装新版本
│   └── clean.sh              // 清理编译产物
└── test
    ├── CMakeLists.txt        // 验证工程构建
    └── main.cpp              // aclnn 单算子调用验证（3 组用例）
```

## 关键实现说明

- **Tiling**：host 侧校验 rank=4 与 broadcast 合法性，计算输出 shape / 总元素数，把输出元素按 `coreSize = ceil(outSize / NUM_BLOCKS)` 均分给各 AI Core，并写入 `Gcd123TilingData`。
- **Kernel**：每个 AI Core 处理输出的一段连续线性索引区间；对每个索引分解为 4 维坐标，按 broadcast 步长（broadcast 维步长置 0）映射到 `self` / `other` 的输入索引，逐元素读取 GM、计算 GCD、写回 GM。
- **性能说明**：当前为逐元素标量 GM 访问实现（正确性优先，逻辑简单可审查）。大 tensor 高性能版本可改为“虚拟 shape tiling + UB 流水线”方案（host 侧把输出切分为输入偏移恒定的 block，kernel 侧 DataCopy 搬 UB 向量化计算）。

## 编译与部署

前置：Linux 环境 + 已安装 CANN（`source /usr/local/Ascend/cann/set_env.sh`）。

工程自带脚本（推荐）：`./build.sh` 编译打包，`bash scripts/install.sh` 部署，`bash scripts/clean.sh` 清理。

```bash
# 1. 按需修改构建目标（CMakeLists.txt 的 ASCEND_SOC_SERIES 与 op_host/gcd123.cpp 的 AddConfig 需一致）
#    常用取值：ascend910b、ascend910_93、ascend310b …

# 2. 编译
cmake -S . -B build
cmake --build build --target binary package --parallel 8

# 3. 部署（生成 .run 包安装到 $ASCEND_OPP_PATH）
./build/custom_opp_*.run

# 4. 设置单算子 API 库路径
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/customize/op_api/lib/:${LD_LIBRARY_PATH}
```

注意：`op_host/gcd123.cpp` 中 `NUM_BLOCKS = 16` 必须 ≤ 目标芯片 AI Core 总数（910B 为 20）；换芯片时按实际核数调整。

## 验证

```bash
cd test
mkdir -p build && cd build
cmake ../ -DCMAKE_SKIP_RPATH=TRUE
make
cd ..
./output/execute_gcd_op
```

用例（Host 侧用参考实现逐元素比对，期望全部输出 `test pass`）：

| 用例 | self shape | other shape | out shape | 特点 |
| --- | --- | --- | --- | --- |
| same_shape | {1,2,3,4} | {1,2,3,4} | {1,2,3,4} | 同形状逐元素 |
| broadcast | {1,2,1,4} | {3,2,5,4} | {3,2,5,4} | 2 个维度广播 |
| broadcast_negative | {2,1,2,4} | {1,4,1,4} | {2,4,2,4} | 含负数输入 |

> 说明：`test/main.cpp` 中引用的 aclnn 符号（`aclnnGcd123GetWorkspaceSize` / `aclnnGcd123`、头文件 `aclnn_gcd123.h`）由 `npu_op_code_gen` 依据算子注册名生成。如实际生成的符号命名与本文档不一致，以 `build` 下生成代码为准微调引用即可。
