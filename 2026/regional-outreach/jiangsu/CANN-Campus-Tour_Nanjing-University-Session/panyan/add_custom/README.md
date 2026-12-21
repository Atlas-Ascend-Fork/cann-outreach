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
├── build.sh                   # 编译入口脚本(参考, 标准版由 msopgen 生成)
├── CMakeLists.txt             # CMake 构建配置(简化示意)
├── op_host/
│   ├── add_custom_tiling.h    # ★ Tiling 参数定义(Host/Kernel 共享)
│   └── add_custom.cpp         # ★ 算子原型注册 + shape 推导 + Tiling 实现
├── op_kernel/
│   └── add_custom.cpp         # ★ 算子核函数实现(Ascend C)
└── scripts/
    ├── add_custom.json         # msopgen 算子原型定义 JSON(生成工程骨架用)
    ├── gen_testcase.py         # 生成测试输入 / 期望输出
    ├── verify_result.py         # 校验实际输出与期望是否一致
    └── run_validation.sh        # 端到端验证脚本
```

> ★ 为需要实现/修改的 3 个文件。其余 CMake、`framework/`、`cmake/` 等构建脚手架由 `msopgen` 按 CANN 版本自动生成, **不建议手写**(不同版本差异大, 手写易导致构建失败)。

## 关键实现

### 1. 核函数 `op_kernel/add_custom.cpp`
- **并行模型**: 核间并行(`GetBlockIdx()` 均分) + 核内 tile 并行 + 双缓冲流水(`BUFFER_NUM=2`)。
- **三阶段流水**: `CopyIn`(GM→UB) → `Compute`(`Add` 向量加法) → `CopyOut`(UB→GM)。
- **ND 2 维**数据内存连续, 等价于 `N2*N1` 个元素的 flat 向量, 故直接按总长度切分。
- **类型**: `half`(float16); **入口参数顺序固定**为 `输入(x,y), 输出(z), workspace, tiling`。
- **任意 shape 支持**: 核间不均分时前 `formerNum` 个核为大块核, 核内主块之后可能有尾块 `lastTileLength`(datablock 对齐, 冗余元素参与 elewise 计算)。

### 2. Tiling `op_host/add_custom_tiling.h` + `op_host/add_custom.cpp`
- `totalLength = N2*N1`(输入 x 总元素数), `tileNum = 8`, `BLOCK_DIM = 8`。
- **逐核参数数组**: Host 侧 TilingFunc 逐核计算 `offsets[] / blockLengths[] / tileNums[] / lastTileLengths[]` 并序列化, Kernel 侧按 `GetBlockIdx()` 直接索引读取, 无需重复计算。
- `SetBlockDim(8)`: 使用 8 个 AI Core 做核间并行。
- Host 端 `SaveToBuffer` 序列化, Kernel 端 `GET_TILING_DATA` 反序列化读取。

### 3. 算子注册 `op_host/add_custom.cpp`
- 输入 x / y、输出 z: `float16` + `ND`。
- `SetInferShape`: 输出 shape = 输入 x 的 shape(加法输出与输入同形)。
- `AICore().AddConfig("<soc>")`: **替换为你的实际 AI 处理器型号**。

## 适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | 昇腾 AI 处理器(Ascend 910B / 910 / 310P3 / Kirin 等) |
| CANN 版本 | 8.x(本代码基于 CANN 8.x API 编写) |
| 操作系统 | Linux(x86_64 / aarch64) |
| 编译工具 | CMake 3.16+, GCC / Bisheng 编译器(CANN 自带) |
| Python | Python3 + numpy(测试脚本依赖) |

## 编译命令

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
    -i scripts/add_custom.json \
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

## 验证方法

### 方法 1: 端到端验证脚本(推荐)
```bash
# 生成测试数据 + 调用算子 + 校验结果
bash scripts/run_validation.sh --n2 4 --n1 4
```

### 方法 2: 手动分步验证
```bash
# 1) 生成测试数据(shape [4, 4], 16 个元素)
python3 scripts/gen_testcase.py --n2 4 --n1 4 --out-dir testcase

# 2) 通过 ACLNN / 框架调用算子, 将实际输出写入 testcase/z_actual.bin
#    (具体调用方式取决于部署形态, 见 scripts/run_validation.sh 中的示例)

# 3) 校验结果
python3 scripts/verify_result.py --actual testcase/z_actual.bin --case-dir testcase
```

### 方法 3: 非对齐场景测试
```bash
# shape [3, 5] = 15 个元素, 非 datablock(16) 对齐, 测试尾块处理
python3 scripts/gen_testcase.py --n2 3 --n1 5 --out-dir testcase
# ... 调用算子 ...
python3 scripts/verify_result.py --actual testcase/z_actual.bin --case-dir testcase
```

## 注意事项

1. **型号**: `op_host/add_custom.cpp` 中 `AICore().AddConfig("ascend910b")` 与 `msopgen -c` 的
   `<soc_version>` 必须替换为你的实际 AI 处理器型号(910B / 910 / 310P3 / Kirin 等)。
2. **切分策略**: 当前实现支持任意 `totalLength`:
   - 核间: `totalLength` 先按 datablock(16 个 half = 32B) 向上对齐, 再尽量均分到 8 个核;
     不能整除时前 `formerNum` 个核各多算一个 datablock。
   - 核内: 每核数据切 8 个主块(每块 128 个元素), 剩余为尾块(datablock 对齐)。
   - 尾块冗余元素参与 elewise 计算, 结果只写回有效区间(见 kernel `CopyOut` 注释)。
3. **命名**: 计算核函数名为 `add_custom`, 算子图类型名默认为 `AddCustom`。如需图类型名
   严格为 `add_custom`, 将 `op_host/add_custom.cpp` 中的类名、`OP_ADD(…)` 实参与
   `scripts/add_custom.json` 的 `op` 字段统一改为 `add_custom` 即可。
4. **队列位置枚举**: CANN 8.x 使用 `AscendC::TPosition::VECIN / VECOUT`;
   个别 CANN 9.x 版本写作 `QuePosition::VECIN / VECOUT`, 若编译报未定义请按版本替换。
5. **测试依赖**: `scripts/` 下的 Python 脚本依赖 `numpy`, 请确保已安装:
   ```bash
   pip3 install numpy
   ```