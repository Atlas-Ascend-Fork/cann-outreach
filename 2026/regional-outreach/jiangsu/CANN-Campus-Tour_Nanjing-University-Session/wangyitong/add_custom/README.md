# add_custom 算子 (Ascend C)

逐元素加法算子: `z = x + y`。

| 项目 | 说明 |
|------|------|
| 算子名称 | `add_custom`(计算核) / `AddCustom`(算子图类型名, CANN 惯例 PascalCase) |
| 数学公式 | `z = x + y`(逐元素) |
| shape | 2 维, 如 `[N2, N1]` |
| 数据类型 | `float16`(Ascend C 中为 `half`) |
| 数据格式 | `ND` |
| 框架 | Ascend C(CANN 8.x 自定义算子) |

## 工程结构

```
add_custom/
├── README.md                  # 本文档
├── add_custom.json            # msopgen 算子原型定义 JSON(生成工程骨架用)
├── build.sh                   # 编译入口脚本(参考, 标准版由 msopgen 生成)
├── op_host/
│   ├── add_custom_tiling.h    # ★ Tiling 参数定义(Host/Kernel 共享)
│   └── add_custom.cpp         # ★ 算子原型注册 + shape 推导 + Tiling 实现
└── op_kernel/
    └── add_custom.cpp         # ★ 算子核函数实现(Ascend C)
```

> ★ 为需要实现/修改的 3 个文件。其余 CMake、`framework/`、`scripts/`、`cmake/` 等
> 构建脚手架由 `msopgen` 按 CANN 版本自动生成, **不建议手写**(不同版本差异大, 手写易导致构建失败)。

## 关键实现

### 1. 核函数 `op_kernel/add_custom.cpp`
- **并行模型**: 核间并行(`GetBlockIdx()` 均分) + 核内 tile 并行 + 双缓冲流水(`BUFFER_NUM=2`)。
- **三阶段流水**: `CopyIn`(GM→UB) → `Compute`(`Add` 向量加法) → `CopyOut`(UB→GM)。
- **ND 2 维**数据内存连续, 等价于 `N2*N1` 个元素的 flat 向量, 故直接按总长度切分。
- **类型**: `half`(float16); **入口参数顺序固定**为 `输入(x,y), 输出(z), workspace, tiling`。

### 2. Tiling `op_host/add_custom_tiling.h` + `op_host/add_custom.cpp`
- `totalLength = N2*N1`(输入 x 总元素数), `tileNum = 8`。
- `SetBlockDim(8)`: 使用 8 个 AI Core 做核间并行。
- Host 端 `SaveToBuffer` 序列化, Kernel 端 `GET_TILING_DATA` 反序列化读取。

### 3. 算子注册 `op_host/add_custom.cpp`
- 输入 x / y、输出 z: `float16` + `ND`。
- `SetInferShape`: 输出 shape = 输入 x 的 shape(加法输出与输入同形)。
- `AICore().AddConfig("<soc>")`: **替换为你的实际 AI 处理器型号**。

## 开发 / 编译流程

### 前置
```bash
# 设置 CANN 环境变量(按实际安装路径)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 查询实际 AI 处理器型号(用于 -c 参数与 AddConfig)
npu-smi info
```

### 步骤 1: 生成算子工程骨架
```bash
# -c 中的 <soc_version> 替换为实际型号, 如 ascend910b
${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
    -i add_custom.json \
    -c ai_core-<soc_version> \
    -lan cpp \
    -out AddCustom
```
生成 `AddCustom/` 工程(含 `build.sh`、`CMakePresets.json`、`cmake/`、`framework/`、`scripts/` 等)。

### 步骤 2: 替换 3 个实现文件
将本目录下这 3 个文件覆盖到 `AddCustom/` 的对应路径(目录结构一致):
- `op_host/add_custom_tiling.h`
- `op_host/add_custom.cpp`
- `op_kernel/add_custom.cpp`

### 步骤 3: 配置 CANN 路径
编辑 `AddCustom/CMakePresets.json`, 将 `ASCEND_CANN_PACKAGE_PATH` 改为本机 CANN 安装路径, 例如:
```json
"ASCEND_CANN_PACKAGE_PATH": { "type": "PATH", "value": "/usr/local/Ascend/latest" }
```

### 步骤 4: 编译(编译命令)
```bash
cd AddCustom
./build.sh
```
编译成功后在 `AddCustom/build_out/` 生成自定义算子安装包 `custom_opp_<os>_<arch>.run`。

### 步骤 5: 部署
```bash
./build_out/custom_opp_<os>_<arch>.run
# 或指定安装路径
./build_out/custom_opp_<os>_<arch>.run --install-path=<path>
# 指定路径安装后, 使用前需:
# source <path>/vendors/<vendor_name>/bin/set_env.bash
```

## 注意事项

1. **型号**: `op_host/add_custom.cpp` 中 `AICore().AddConfig("ascend910b")` 与 `msopgen -c` 的
   `<soc_version>` 必须替换为你的实际 AI 处理器型号(910B / 910 / 310P3 / Kirin 等)。
2. **切分整除**: 当前实现沿用官方范式, 要求 `totalLength` 能被
   `核数 × tileNum × BUFFER_NUM`(默认 `8 × 8 × 2 = 128`)整除, 否则尾部数据会被截断。
   非整除场景可在 Tiling 中按实际 shape 调整 `tileNum`, 或在 kernel 中增加尾块处理。
3. **命名**: 计算核函数名为 `add_custom`, 算子图类型名默认为 `AddCustom`。如需图类型名
   严格为 `add_custom`, 将 `op_host/add_custom.cpp` 中的类名、`OP_ADD(…)` 实参与
   `add_custom.json` 的 `op` 字段统一改为 `add_custom` 即可。
4. **队列位置枚举**: CANN 8.x 使用 `AscendC::TPosition::VECIN / VECOUT`;
   个别 CANN 9.x 版本写作 `QuePosition::VECIN / VECOUT`, 若编译报未定义请按版本替换。
