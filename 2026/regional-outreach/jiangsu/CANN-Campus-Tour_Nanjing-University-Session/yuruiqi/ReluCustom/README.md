# Relu 自定义算子（Ascend C）

基于 **Ascend C 框架**开发的 ReLU（线性整流）自定义算子，采用 CANN 自定义算子工程标准目录结构。

## 1. 算子规格

| 项目 | 说明 |
| :--- | :--- |
| 算子名称 | `Relu` |
| 算子语义 | `y = max(0, x)`，逐元素线性整流 |
| 输入 / 输出 | 1 个输入 `x`，1 个输出 `y` |
| 形状 (Shape) | 4 维，如 `[N4, N3, N2, N1]`（逐元素算子，Tiling 以总元素数为一维切分依据，对 4D 及任意秩均成立） |
| 数据类型 | `float16`（`DT_FLOAT16` / `half`） |
| 数据格式 | `ND`（`FORMAT_ND`） |
| 开发框架 | Ascend C（Host 侧原型注册 / Tiling + AI Core 核函数） |

## 2. 工程结构

```
Relu
├── build.sh                  # 编译入口脚本（转发到 scripts/opbuild.sh）
├── CMakeLists.txt            # 算子工程顶层 CMakeLists.txt
├── README.md
├── op_host                   # host 侧实现文件
│   ├── CMakeLists.txt        #   Host 侧 CMakeLists（aclnn 代码生成 + 各库编译）
│   ├── relu.cpp              #   算子原型注册、Shape 推导、数据类型推导、Tiling 实现
│   └── relu_tiling.h         #   算子 Tiling 定义文件（Host / Kernel 共享）
├── op_kernel                 # kernel 侧实现文件
│   ├── CMakeLists.txt        #   Kernel 侧 CMakeLists（核函数编译与打包）
│   └── relu.cpp              #   算子核函数实现（CopyIn -> Compute -> CopyOut 流水线）
└── scripts                   # 自定义算子工程打包相关脚本所在目录
    └── opbuild.sh            #   配置 / 编译 / 打包脚本
```

## 3. 环境要求

| 依赖 | 说明 |
| :--- | :--- |
| 操作系统 | Linux（昇腾 NPU 编译/运行环境） |
| CANN | 已安装 ascend-toolkit，提供 `npu_op_*` CMake modules（cmake >= 3.19） |
| AI 处理器 | 支持 float16 + Vector 计算的系列（如 Atlas A2/A3 系列），以所装 CANN 支持范围为准 |
| 环境设置 | 编译/运行前执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |

## 4. 编译

```bash
cd Relu
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 一键编译（将 ascendxxx 替换为你的系列，如 Ascend910B）
./build.sh Ascend910B

# 等价手动步骤
cmake -S . -B build_out -DASCEND_COMPUTE_UNIT=Ascend910B
cmake --build build_out --target binary package --parallel 8
```

编译成功后在 `build_out/` 生成算子安装包 `custom_opp_*.run`。

**注意**：`CMakeLists.txt` 的 `ASCEND_COMPUTE_UNIT` 与 `op_host/relu.cpp` 中
`AddConfig("ascendxxx")` 两处必须一致，均需替换为实际 AI 处理器系列。

## 5. 部署

```bash
./build_out/custom_opp_*.run
# 安装到 $ASCEND_OPP_PATH/vendors/customize/ 下：
#   op_api/include/aclnn_relu.h      # 单算子调用头文件
#   op_api/lib/libcust_opapi.so      # aclnn 单算子调用库
#   op_impl/...                      # 核函数二进制与 Tiling 库
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

## 6. 调用验证（aclnn 单算子，示例）

```cpp
#include <acl/acl.h>
#include <aclnn_relu.h>   // 自定义算子安装后的 aclnn 头文件（op_api/include 根目录）

// 两段式调用: GetWorkspaceSize -> 算子
aclOpExecutor *executor = nullptr;
uint64_t workspaceSize = 0;
aclnnReluGetWorkspaceSize(xDesc, yDesc, &executor, &workspaceSize);
void *workspace = nullptr;
if (workspaceSize > 0) { aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST); }
aclnnRelu(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
// 建议逐元素校验 y == max(0, x)（float16 下 Relu 无舍入，可精确比较）
```

可构造 4D `[2, 2, 4, 4096]`、`float16`、`ND` 输入（取值 `[-1, 1)`，覆盖正负值）进行验证。

## 7. 关键实现说明

- **Host 侧 Tiling**（`op_host/relu.cpp`）：`totalLength = GetInputShape(0)->GetOriginShape().GetShapeSize()`
  取总元素数（4D 各维乘积）；启动核数 `blockDim = min(物理 AIV 核数, 8, totalLength)` 并向取整除收敛；
  分块数 `tileNum`（≤8）取能整除 `blockLength / BUFFER_NUM` 的最大值；纯 Vector 算子，
  通过 `SetSimdNumBlocks` 设置启动核数，无额外 workspace。
- **Kernel 侧**（`op_kernel/relu.cpp`）：`CopyIn`（GM→UB，`DataCopy`）→ `Compute`
  （`AscendC::Relu(yLocal, xLocal, tileLength)`，`dst[i] = (src[i] < 0) ? 0 : src[i]`）→ `CopyOut`
  （UB→GM）三段式流水线，`BUFFER_NUM = 2` 双缓冲；多核按 `GetBlockNum()` / `GetBlockIdx()` 切分；
  TilingData 通过 `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` 反序列化。
- **原型注册**（`op_host/relu.cpp`）：输入 `x` / 输出 `y` 均为 `DT_FLOAT16` + `FORMAT_ND`；
  `InferShape` 输出 shape = 输入 shape；`InferDataType` 输出 dtype = 输入 dtype。

## 8. 注意事项

- **占位符替换**：`ascendxxx` 出现在 `CMakeLists.txt` 与 `op_host/relu.cpp` 两处，均需替换为实际
  AI 处理器系列，且保持一致。
- **整除约束**：Tiling 已对 `blockDim` / `tileNum` 做整除收敛，绝大多数 shape 可直接运行；
  极端小 shape 建议增大或在 Tiling 中增加“末块补齐”逻辑。
- **版本差异**：本示例使用 CANN 8.x/9.x 的 `npu_op_*` CMake 接口、`REGISTER_TILING_DEFAULT` /
  `GET_TILING_DATA` 宏、`GetTilingData<T>()` 模板接口与 `TPosition` 队列位置枚举；较早 CANN 版本
  （如 8.0.RC1）可能需改用 `QuePosition` 等旧写法，以所装版本官方示例为准。
- **精度**：`float16` 下 ReLU 仅做符号判断与置零，无舍入，可精确比较。
