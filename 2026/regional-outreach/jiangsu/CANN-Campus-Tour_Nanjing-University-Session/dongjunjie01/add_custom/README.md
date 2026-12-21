# AddCustom 算子工程

## 算子功能

AddCustom 算子对两个输入张量 x、y 执行逐元素加法，返回结果张量 z，数学公式为：

```
z = x + y
```

### 输入输出规格

| 参数 | 说明 | Shape | 数据类型 | 数据格式 |
|------|------|-------|----------|----------|
| x | 输入张量 1 | 2 维（如 [N2, N1]） | float16 | ND |
| y | 输入张量 2 | 2 维（如 [N2, N1]） | float16 | ND |
| z | 输出张量 | 2 维（与 x、y 相同） | float16 | ND |

### 算子特点

- **逐元素运算**：对张量中每个位置独立执行加法
- **Shape 推导**：输出 z 的 shape 与输入 x 相同
- **数据类型推导**：输出 z 的数据类型与输入 x 相同
- **多核并行**：Host 侧 Tiling 自动根据输入 shape 与处理器核数计算数据切分方案
- **双缓冲优化**：Kernel 侧使用双缓冲（BUFFER_NUM = 2）实现数据搬运与计算流水

## 适用环境

### 硬件要求

- 昇腾 AI 处理器（如 Atlas 系列训练/推理卡、Ascend 310/910 系列）
- 具体型号需与编译时指定的 `ASCEND_SOC_SERIES` 一致

### 软件要求

- **CANN 开发环境**：已安装 Ascend-cann-toolkit
  - 安装路径示例：`/usr/local/Ascend/ascend-toolkit/`
  - 环境变量设置：`source /usr/local/Ascend/ascend-toolkit/set_env.sh`
- **构建工具**：
  - CMake >= 3.16
  - GNU make 或 ninja
- **Python 环境**（用于验证脚本）：
  - Python 3.7+
  - numpy 库

### 支持的 AI 处理器型号

本工程默认使用占位符 `ascendxxx`，实际使用时需替换为目标型号：

- `ascend910b`：Atlas 800T A2 训练卡
- `ascend310p`：Atlas 500 智能小站
- 其他型号请参考 CANN 文档中的"产品形态说明"

**修改方法**：

1. 修改 `op_host/add_custom.cpp` 中的 `AddConfig("ascendxxx")`
2. 修改 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES` 默认值
3. 编译时通过 `./build.sh <soc_version>` 指定型号

## 工程目录结构

```
add_custom/
├── build.sh                      # 编译入口脚本
├── CMakeLists.txt                # 工程顶层 CMake 构建配置
├── README.md                     # 本说明文档
├── op_host/                     # Host 侧实现文件
│   ├── add_custom.cpp            # 算子原型注册、Shape 推导、Tiling 实现
│   ├── add_custom_tiling.h       # Tiling 数据结构定义
│   └── CMakeLists.txt            # Host 侧构建配置
├── op_kernel/                   # Kernel 侧实现文件
│   ├── add_custom.cpp            # Ascend C 核函数实现
│   └── CMakeLists.txt            # Kernel 侧构建配置
└── scripts/                     # 辅助脚本与验证脚本
    ├── verify_add_custom.py     # Python 功能验证脚本
    └── run_verification.sh     # 验证脚本封装（Shell）
```

### 文件说明

| 文件路径 | 职责 |
|----------|------|
| `build.sh` | 编译入口脚本，封装 CMake 配置与构建命令 |
| `CMakeLists.txt` | 工程顶层构建配置，声明算子包并添加子目录 |
| `op_host/add_custom.cpp` | Host 侧核心实现：Tiling 函数、Shape/DataType 推导、算子原型注册 |
| `op_host/add_custom_tiling.h` | Tiling 数据结构定义，供 Host 与 Kernel 共同引用 |
| `op_kernel/add_custom.cpp` | Kernel 侧核函数实现：数据搬运、逐元素加法计算 |
| `scripts/verify_add_custom.py` | Python 验证脚本：调用算子并对比 NumPy 参考结果 |
| `scripts/run_verification.sh` | Shell 封装脚本：简化验证流程 |

## 编译命令

### 1. 环境准备

```bash
# 设置 CANN 环境变量（根据实际安装路径调整）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 进入工程根目录
cd add_custom
```

### 2. 快速编译（使用默认配置）

```bash
./build.sh
```

### 3. 指定处理器型号编译

```bash
# 编译 Atlas 800T A2（ascend910b）
./build.sh ascend910b

# 编译 Atlas 500（ascend310p）
./build.sh ascend310p

# 编译 Debug 版本
./build.sh ascend910b Debug
```

### 4. 手动编译（可选）

```bash
# 创建构建目录
mkdir -p build && cd build

# 配置 CMake
cmake -S .. -B . \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_SOC_SERIES=ascend910b

# 编译并打包
cmake --build . --target binary package --parallel 8
```

### 5. 编译产物

编译成功后，在 `build/` 目录下生成算子安装包：

```
build/
├── custom_opp_*.run    # 算子安装包（可执行文件）
└── ...                 # 中间产物
```

### 6. 安装算子包

```bash
# 执行安装（需要 root 权限或写到用户目录）
./build/custom_opp_*.run

# 安装后设置环境变量
export LD_LIBRARY_PATH=/usr/local/Ascend/announcements/op_api/lib/:$LD_LIBRARY_PATH
```

安装完成后，算子库和头文件会被部署到：

```
/usr/local/Ascend/opp/vendors/customize/
├── op_api/            # 单算子 API 头文件和动态库
├── op_impl/            # 核函数二进制和 Tiling 动态库
├── scripts/            # 算子包维护脚本
└── version.info        # 版本信息
```

## 验证方法

### 方法一：使用封装脚本（推荐）

```bash
# 默认测试 shape [4, 8]
./scripts/run_verification.sh

# 指定 shape 和随机种子
./scripts/run_verification.sh 2 3        # shape [2, 3]
./scripts/run_verification.sh 16 32 42   # shape [16, 32], seed 42
```

### 方法二：直接使用 Python 脚本

```bash
# 确保已设置环境变量和 LD_LIBRARY_PATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/opp/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH

# 执行验证
python3 scripts/verify_add_custom.py --shape 4 8 --seed 1234
```

### 验证脚本工作原理

1. **生成测试数据**：使用 NumPy 生成随机 float16 张量 x、y
2. **参考计算**：使用 NumPy 计算 `z_ref = x + y` 作为参考结果
3. **NPU 执行**：调用 AddCustom 算子计算 `z_npu`
4. **结果对比**：使用 `np.allclose` 对比 `z_npu` 与 `z_ref`，判断正确性

### 验证输出示例

```
============================================================
AddCustom Operator Verification
============================================================
Input shape:  (4, 8)
Data type:    float16
Random seed:  1234
Mode:         NPU execution
============================================================

Generated test data:
  x (first 5): [ 0.1234 -0.5678  1.2345 ...]
  y (first 5): [ 0.2345 -0.6789  1.3456 ...]

NumPy reference result (first 5): [ 0.3579 -1.2467  2.5801 ...]

NPU result (first 5): [ 0.3579 -1.2467  2.5801 ...]

✓ Verification PASSED: NPU result matches NumPy reference.
```

### 故障排查

如果验证失败，请检查：

1. **算子包是否已安装**：
   ```bash
   ls /usr/local/Ascend/opp/vendors/customize/
   ```

2. **环境变量是否设置**：
   ```bash
   echo $ASCEND_TOOLKIT_HOME
   echo $LD_LIBRARY_PATH
   ```

3. **处理器型号是否匹配**：
   - 确认编译时指定的 `SOC_VERSION` 与实际硬件一致
   - 查看算子包版本信息：`cat /usr/local/Ascend/opp/vendors/customize/version.info`

4. **查看算子日志**（如启用日志）：
   ```bash
   export ASCEND_SLOG_PRINT_TO_STDOUT=1
   export ASCEND_GLOBAL_LOG_LEVEL=1  # 1=INFO, 0=ERROR
   ```

## 开发说明

### 修改 Tiling 策略

编辑 `op_host/add_custom.cpp` 中的 `TilingFunc` 函数：

- `TILE_LENGTH`：单块最大元素个数（影响 UB 使用效率）
- `coreNum`：核数计算逻辑（可根据负载动态调整）
- `perCoreNum`：每核数据量（影响核间负载均衡）

### 修改核函数实现

编辑 `op_kernel/add_custom.cpp` 中的 `KernelAddCustom` 类：

- `BUFFER_NUM`：双缓冲数量（增加可提高流水深度，但增加 UB 占用）
- `CopyIn/Compute/CopyOut`：数据搬运与计算逻辑
- `Process`：主循环逻辑（可优化为多流并行）

### 扩展数据类型支持

如需支持 float32 等其他类型：

1. 修改 `op_host/add_custom.cpp` 中原型注册的 `DataType` 列表
2. 在 `op_kernel/add_custom.cpp` 中添加对应类型的模板实例化
3. 重新编译并安装算子包

## 常见问题

### Q1: 编译时报错找不到 `find_package(ASC)`

**原因**：未设置 CANN 环境变量或 CANN 安装路径不正确。

**解决**：
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
```

### Q2: 运行验证脚本时报错找不到算子

**原因**：算子包未安装或 `LD_LIBRARY_PATH` 未设置。

**解决**：
```bash
./build/custom_opp_*.run  # 安装算子包
export LD_LIBRARY_PATH=/usr/local/Ascend/opp/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

### Q3: 验证结果不一致

**可能原因**：
- 处理器型号不匹配（编译时指定的型号与实际硬件不符）
- 数据类型转换精度问题（float16 计算精度有限）
- 算子实现逻辑错误

**排查**：
1. 检查 `version.info` 确认算子包版本
2. 使用较小 shape（如 [2, 2]）逐步调试
3. 打印中间结果对比 Host 与 NPU 输出

## 参考资料

- [CANN 官方文档](https://www.hiascend.com/document)
- [Ascend C 编程指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/60alpha003/devguide/operatordev/opdevg/atlas_ascendc_10_0001.html)
- [自定义算子开发教程](https://gitee.com/cann/ascend-samples)

## 许可证

本工程仅用于示例与教学目的，实际使用请遵循 CANN 软件许可协议。

---

**工程版本**：1.0.0  
**创建日期**：2026-12-16  
**适配 CANN 版本**：7.0.RC1 及以上（请根据实际环境调整）