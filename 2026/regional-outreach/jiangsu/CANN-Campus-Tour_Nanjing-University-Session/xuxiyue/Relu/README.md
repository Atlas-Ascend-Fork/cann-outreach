# Relu 算子（Ascend C）

基于 **Ascend C（CANN 8.0 工程化算子开发）** 的自定义 Relu 算子实现。

## 算子规格

| 项目 | 说明 |
| :--- | :--- |
| 算子类型（OpType） | `Relu` |
| 核函数名称 | `relu` |
| 输入 | `x`：`float16`，`ND` 格式，4 维 `[N4, N3, N2, N1]` |
| 输出 | `y`：`float16`，`ND` 格式，与 `x` 同形状 |
| 计算 | `y = max(0, x)`（逐元素） |
| 执行单元 | Vector（`KERNEL_TYPE_AIV_ONLY`） |
| 目标芯片 | `ascend910b`（A2 训练系列，可按硬件修改） |

## 目录结构

```
Relu
├── relu.json                        // 算子原型定义（msopgen 输入）
├── README.md
├── op_host                          // Host 侧实现
│   └── relu.cpp                     // 算子原型注册 + 形状推导 + Tiling 实现
├── op_kernel                        // Kernel 侧实现
│   ├── relu.cpp                     // 核函数入口
│   ├── relu.h                       // 核函数类（CopyIn -> Compute -> CopyOut）
│   └── relu_tiling_data.h           // Tiling 数据结构（Host/Kernel 共用）
└── testcase
    ├── st
    │   └── Relu_case.json           // msopst 测试用例（4D float16）
    └── gen_ref_data.py              // 测试参考数据生成（numpy）
```

## 开发流程

> 编译/部署必须在 **Linux + 昇腾 NPU + CANN 8.0.x** 环境进行（Windows 开发机只用于编写代码）。

### 步骤 1：环境准备

```bash
# 查看芯片型号（Name 字段，如 Ascend910B3）
npu-smi info

# 加载 CANN 环境变量（以 8.0.RC2 为例，按实际版本替换）
source /usr/local/Ascend/ascend-toolkit/set_env.bash
```

### 步骤 2：生成算子工程骨架

用 CANN 自带工具 `msopgen` 基于算子原型生成标准工程骨架（含 `cmake/`、`scripts/`、`build.sh`、各级 `CMakeLists.txt`）：

```bash
${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
    -i $(pwd)/relu.json \
    -c ai_core-ascend910b \
    -lan cpp \
    -out ./Relu_skeleton
```

- `${INSTALL_DIR}`：CANN 软件包安装路径
- `-c ai_core-<soc_version>`：在 AI Core 执行，`soc_version` 为 `Ascend` + 芯片名（如 `Ascend910B3`，取自 `npu-smi info`）

### 步骤 3：替换算子实现源码

将本目录中的实现文件覆盖到生成的骨架工程中：

```bash
# 覆盖 Host/Kernel 实现
cp op_host/relu.cpp        Relu_skeleton/op_host/relu.cpp
cp op_kernel/relu.cpp      Relu_skeleton/op_kernel/relu.cpp
cp op_kernel/relu.h        Relu_skeleton/op_kernel/relu.h
cp op_kernel/relu_tiling_data.h Relu_skeleton/op_kernel/relu_tiling_data.h
```

说明：
- 生成的 `op_host/relu_tiling.h` 模板文件本实现未使用（Tiling 结构放在
  `op_kernel/relu_tiling_data.h`），可删除或保留。
- 若生成的 `op_host/CMakeLists.txt` / `op_kernel/CMakeLists.txt` 未自动纳入上述
  源文件，请在其中补充文件名。

### 步骤 4：修改编译配置

1. `CMakePresets.json`：
   - `ASCEND_CANN_PACKAGE_PATH`：替换为实际 CANN 安装路径（如 `/usr/local/Ascend/latest`）
   - `ASCEND_COMPUTE_UNIT`：替换为芯片型号（如 `ascend910b3`，与步骤 2 的 soc 一致）
2. `cmake/config.cmake`：
   - `ASCEND_CANN_PACKAGE_PATH`、`ASCEND_COMPUTE_UNIT` 同步修改

### 步骤 5：编译

```bash
cd Relu_skeleton
./build.sh
```

编译成功后，在 `build_out/` 目录生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

### 步骤 6：部署

```bash
# 部署到当前环境 OPP 算子库（vendors/customize）
cd build_out
./custom_opp_ubuntu_x86_64.run

# 或部署到自定义目录（需先 source 对应 set_env.bash）
./custom_opp_ubuntu_x86_64.run --install-path=/path/to/install
```

## 验证

### 方式一：msopst 算子测试（推荐）

1. 生成参考数据：

   ```bash
   cd testcase
   python3 gen_ref_data.py --out_dir ./data
   ```

2. 按 CANN 包内样例调整 `st/Relu_case.json`（字段以 CANN 包
   `tools/msopgen/template/operator_demo_projects/ascendc_operator_sample/testcase/st/`
   下的 `Wkv_case.json` 为准），然后执行：

   ```bash
   ${INSTALL_DIR}/bin/msopst run -i st/Relu_case.json -soc Ascend910B3 -out ./st_out
   ```

3. 将输出与 `data/expected_y.npy`（`y = max(0, x)`）比对。

### 方式二：端到端冒烟（torch_npu）

算子部署后，用 PyTorch NPU 走一遍 GE 编译/执行链路：

```python
import torch
x = torch.randn(2, 4, 8, 16, dtype=torch.float16).npu()
y = torch.relu(x)                       # GE 按 OpType "Relu" 解析算子
assert torch.allclose(y.cpu(), torch.relu(x.cpu()))
print("Relu smoke test passed:", tuple(y.shape))
```

## Tiling 策略

```
总数据 totalNum = N4*N3*N2*N1
        │
        ├── 多核切分：usedCoreNum 个 AIV Core
        │     约束：totalNum 可整除、每核长度 32B(16 元素) 对齐
        │     每核 blockFactor = totalNum / usedCoreNum
        │
        └── 核内切分：ubFactor 个元素/块（双缓冲 4 块 tile + 预留 8KB UB）
              最后一块 = 剩余元素数（保持 16 元素整数倍，满足 32B 对齐）
```

- `usedCoreNum`：`ceil(totalNum / 1024)` 与物理核数取小，再向下取满足对齐的因子，
  避免小输入时过多的核调度开销。
- Kernel 内 `CopyIn -> Compute -> CopyOut` 三段式循环，双缓冲（`BUFFER_NUM = 2`）
  支持搬运与计算重叠；`AscendC::Relu` 为 Vector 基础指令。

## 关键 API

| API | 作用 |
| :--- | :--- |
| `OpDef` / `OP_ADD` | 算子原型注册（输入/输出/数据类型/格式/芯片） |
| `InferShape` | 形状推导（y 与 x 同形状） |
| `IMPL_OP_OPTILING(...).Tiling(...)` | 注册 Host 侧 Tiling 函数 |
| `GetCoreNumAiv` / `GetCoreMemSize` | 获取核数 / UB 大小 |
| `SetBlockDim` | 设置启动核数 |
| `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA` | Kernel 侧注册/解析 TilingData |
| `TPipe` / `TQue` / `InitBuffer` | 队列与双缓冲管理 |
| `DataCopy` | GM <-> UB 数据搬运 |
| `AscendC::Relu(dst, src, n)` | Vector Relu 指令 `y = max(0, x)` |

## 注意事项

1. **算子命名**：`Relu` 与 CANN 内置算子同名。部署到 `vendors/customize` 后，
   同 OpType 会优先命中自定义实现。生产环境如需与内置算子共存，建议改名
   （如 `ReluCust`，同步修改 `relu.json`、OpType 与核函数名 `relu_cust`）。
2. **芯片配置**：`op_host/relu.cpp` 中 `AddConfig("ascend910b")` 与
   `CMakePresets.json` 的 `ASCEND_COMPUTE_UNIT` 需与实际硬件一致。
3. **数据规格**：当前实现仅支持 `float16 + ND + 4 维`；扩展 `float32` 需在
   OpDef 增加 dtype、Tiling 中按 `typeSize` 区分对齐、Kernel 用 `__half`/`float`
   模板实例化（可参考 Tiling 模板编程 `ASCENDC_TPL_*` 机制）。
4. **对齐**：所有搬运长度均为 16 个元素（32B）的整数倍，满足 Vector 数据块对齐约束。
