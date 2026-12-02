# Relu 算子（Ascend C）

基于 Ascend C 框架（CANN 9.0 算子工程模板）实现的 ReLU 激活算子。

## 功能

| 项目 | 说明 |
| --- | --- |
| 算子名称 | Relu |
| 输入 | `x`（1 个，必选） |
| 输出 | `y`（1 个，必选） |
| Shape | 4 维 `[N4, N3, N2, N1]` |
| 数据类型 | float16（DT_FLOAT16） |
| 数据格式 | ND |

计算逻辑：`y[i] = max(x[i], 0)`（逐元素计算，4 维张量展平为一维处理）。

## 目录结构（CANN 9.0 标准算子工程）

```
relu/
├── build.sh                  # 编译入口脚本（配置 + 编译 + 打包）
├── CMakeLists.txt            # 顶层构建脚本（npu_op_package 体系）
├── CMakePresets.json         # 构建配置项（AI 处理器型号、vendor）
├── README.md
├── docs/
│   └── relu.md               # 算子文档
├── op_host/                  # host 侧实现
│   ├── CMakeLists.txt        # npu_op_code_gen：自动生成 aclnn 单算子 API 与入图原型代码
│   └── relu.cpp              # 算子原型定义（OP_ADD）、Shape/类型推导、Tiling 实现
├── op_kernel/                # kernel 侧实现（仅该目录文件被打包进算子包）
│   ├── CMakeLists.txt        # npu_op_kernel_* 核函数编译
│   ├── relu.cpp              # 核函数入口与算子实现（Ascend C）
│   └── relu_tiling.h         # Tiling 数据结构（标准 C++ 语法，host/kernel 共享）
└── scripts/                  # 算子包部署/清理脚本
    ├── clean.sh              # 清理编译产物
    └── deploy.sh             # 部署算子包到 ${ASCEND_HOME_PATH}/opp/vendors/
```

## 构建与部署

构建需在 **Linux 环境**（已安装 CANN 并执行 `source set_env.sh`，CMake >= 3.19）：

```bash
# 1. 替换 AI 处理器型号：修改 CMakeLists.txt（或 CMakePresets.json）与 op_host/relu.cpp
#    中的 ascendxxx 占位符（通过 npu-smi info 查询本机实际型号，如 Ascend910B3）

# 2. 一键编译（配置 + 编译 + 打包）
bash build.sh

# 或手动执行等价步骤：
cmake -S . -B build_out
cmake --build build_out --target binary package --parallel 8

# 3. 部署算子包到 CANN（可选，也可手动拷贝 build_out 到 ${ASCEND_HOME_PATH}/opp/vendors/<vendor>/）
bash scripts/deploy.sh [vendor_name]
```

构建产物：
- 算子 run 包（`INSTALL_PATH` 指定位置），部署到 `${ASCEND_HOME_PATH}/opp/vendors/` 下；
- `op_api/include/aclnn_relu.h` 与 `op_api/lib/libcust_opapi.so`：构建时由 `npu_op_code_gen` 自动生成的单算子（aclnn）调用接口，**无需手写**；
- 算子入图原型库（`cust_op_proto`），可用于图构图/编译/执行。

## 单算子调用示例（aclnn 两段式接口）

```c
#include "acl/acl.h"
#include "aclnn_relu.h"  // 构建自动生成的头文件

// 1. 第一阶段：入参校验 + 获取 workspace 大小 + 生成执行器
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnStatus ret = aclnnReluGetWorkspaceSize(x, y, &workspaceSize, &executor);

// 2. 申请 workspace（本算子 workspaceSize == 0，可跳过）
void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 3. 第二阶段：执行算子
ret = aclnnRelu(workspace, workspaceSize, executor, stream);

// 4. 同步等待
aclrtSynchronizeStream(stream);
```

## 设计说明

- **Tiling 策略**：host 侧按输入 shape 计算总元素数 `totalLength`，设置参与计算的核数
  `BLOCK_DIM = 8`、每核分块数 `TILE_NUM = 8`；kernel 侧按 AI Core 均分数据（余数归最后一个核），
  每核再按 `tileNum` 分块循环计算。详见 `docs/relu.md`。
- **TilingData**：采用标准 C++ 语法定义（`ReluTilingData`，POD 结构），kernel 侧通过
  `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA` 解析，同时支持动态/静态编译。
