# add_custom — Ascend C 自定义算子（逐元素加法）

**z = x + y**：对两个 2 维 float16 ND 张量做逐元素加法。

| 项目 | 说明 |
|------|------|
| 算子类型名 | `AddCustom`（kernel 入口函数名按框架命名规则自动对应为 `add_custom`） |
| 输入 | `x`, `y`：2 维 `[N2, N1]`，`float16`，`ND` |
| 输出 | `z`：2 维 `[N2, N1]`，`float16`，`ND` |
| 编程框架 | Ascend C（AI Core 向量） |

## 目录结构（本工程提供的代码）

```
add_custom/
├── add_custom.json           # 算子原型定义（msopgen 输入）
├── op_kernel/
│   ├── add_custom.cpp        # [需修改] Kernel 侧实现
│   └── add_custom_tiling.h   # [需修改] TilingData 定义（host/kernel 共用）
├── op_host/
│   └── add_custom.cpp        # [需修改] Host 侧 TilingFunc（替换生成文件中的同名函数）
└── test/
    ├── CMakeLists.txt        # 验证程序构建配置
    └── main.cpp              # 验证程序（aclnn 单算子 API 调用）
```

## 开发流程

### 0. 前置条件
- Linux x86_64 + 昇腾 NPU（如 Ascend 910B / 310B）
- CANN 工具包已安装（≥ 8.0，提供 `msopgen`），CMake ≥ 3.19，GCC ≥ 7.5，Python ≥ 3.9

### 1. 生成算子工程
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # CANN 8.1+ 为 /usr/local/Ascend/cann/set_env.sh
# <soc_version> 替换为实际芯片型号（npu-smi info 查询，如 ascend910b）
msopgen gen -i add_custom.json -c ai_core-<soc_version> -lan cpp -out AddCustom
```

### 2. 覆盖提供的代码
```bash
cp op_kernel/add_custom.cpp op_kernel/add_custom_tiling.h AddCustom/op_kernel/
```
将 `AddCustom/op_host/add_custom.cpp` 中的 `TilingFunc` 替换为本仓库 `op_host/add_custom.cpp`
中的实现（msopgen 自动生成的文件已含算子原型注册与 InferShape 代码，保留不动）。

### 3. 编译
```bash
cd AddCustom
./build.sh
```
编译成功后 `build_out/` 目录生成 `custom_opp_*.run` 算子包。

### 4. 部署（可选）
```bash
./build_out/custom_opp_*.run
```
部署后算子位于 `$ASCEND_OPP_PATH/vendors/customize/`。

### 5. 验证（可选）
```bash
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
cd test && mkdir -p build && cd build
cmake .. -DCANN_INSTALL_PREFIX=/usr/local/Ascend/cann
make -j
./output/execute_add_op
```
预期输出：`PASS: add_custom [32 x 32] float16 ND, all 1024 elements match`

## 实现说明
- ND 格式数据连续存放，kernel 按总元素数 `totalLength = N2 * N1` 直接计算，不做 layout 转换。
- 多核切分：host tiling 指定 `BLOCK_NUM`（AI Core 数，默认 8）与 `TILE_NUM`（每核分块数，默认 8）；
  kernel 侧用 `GetBlockNum()/GetBlockIdx()` 计算本核数据范围，按块处理，兼容非整除尾部。
- 规模约束：单块缓冲为 `ceil(singleCoreSize / TILE_NUM)` 个 fp16 元素，3 个队列缓冲须放入
  AI Core UB；数据量更大时请调小 `TILE_NUM`（如 4 / 2）。
- API 版本说明：新版 CANN 使用 `context->GetTilingData<>()`（结构体风格）+ `SetSimdNumBlocks`；
  旧版使用 `BEGIN_TILING_DATA_DEF` 宏风格 + `SaveToBuffer` + `SetBlockDim`，以本地 CANN 版本文档为准。
