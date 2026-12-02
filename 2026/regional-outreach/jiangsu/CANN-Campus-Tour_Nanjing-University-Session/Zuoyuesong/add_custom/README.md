# AddCustom 自定义算子（Ascend C）

## 1. 算子定义

| 项目 | 说明 |
| --- | --- |
| 算子名称 | `add_custom`（算子类型 `AddCustom`，与内置 Add 算子区分） |
| 功能描述 | 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z` |
| 数学公式 | `z = x + y` |
| Shape | 2 维 `[N2, N1]`（动态 shape，任意尺寸） |
| 数据类型 | `float16`（`half`） |
| 数据格式 | `ND` |
| 实现框架 | Ascend C（AI Core 矢量核编程范式） |

## 2. 目录结构

```
add_custom/
├── add_custom.json          // 算子原型定义（msopgen 输入）
├── AddCustom_case.json      // ST 测试用例（msopst 输入）
├── op_host/
│   ├── add_custom.cpp       // host 侧：TilingFunc、shape 推导、算子原型注册
│   └── add_custom_tiling.h  // host 侧：Tiling 参数（TilingData）定义
└── op_kernel/
    └── add_custom.cpp       // 算子核函数（Ascend C 实现，核心交付物）
```

## 3. 关键实现说明

### 3.1 核函数（op_kernel/add_custom.cpp）

采用 Ascend C 矢量编程范式，三级流水 + 双缓冲：

- **CopyIn（搬入）**：`DataCopyPad` 将 GM 上的 x、y 分块搬运到 UB 的 VECIN 队列；
- **Compute（计算）**：从 VECIN 队列取出数据，调用矢量双目接口 `Add` 完成 `z = x + y`（half 精度，与 float16 加法语义一致），结果入 VECOUT 队列；
- **CopyOut（搬出）**：从 VECOUT 队列取出结果，`DataCopyPad` 搬运回 GM。

并行与切分策略（对任意 `[N2, N1]` 均正确）：

| 策略 | 说明 |
| --- | --- |
| 多核并行 | 总元素数 `totalLength` 均分到 `blockDim`（最多 8）个核；前 `totalLength % blockDim` 个核各多承担 1 个元素，无数据丢失 |
| 核内分块 | 每核数据按 `tileLength = 128` 个元素切块，最后一块处理尾部（可短于 128） |
| 双缓冲 | `BUFFER_NUM = 2`，搬入 / 计算 / 搬出 三阶段流水并行 |
| 非对齐搬运 | GM 侧地址可能非 32B 对齐（动态 shape），统一使用 `DataCopyPad`（GM 地址无对齐约束），尾块按实际长度 `len` 搬运 |

### 3.2 host 侧（op_host/）

- `add_custom_tiling.h`：定义并注册 `TilingData`（`totalLength`、`tileLength` 两个字段），kernel 侧通过 `GET_TILING_DATA` 获取；
- `add_custom.cpp`：
  - `TilingFunc`：读取输入 shape，设置 `SetBlockDim`（数据量小时自动减少核数）、`SetTilingKey(1)`，序列化保存 TilingData；
  - `InferShape`：逐元素算子，输出 shape = 输入 shape；
  - 算子原型注册：输入 `x`、`y` 与输出 `z` 均为 `DT_FLOAT16` / `FORMAT_ND`，并绑定 Tiling 函数与支持的 AI 处理器型号。

## 4. 构建与部署（CANN 8.x）

前置：已安装 CANN 软件包（`${INSTALL_DIR}` 为安装路径，如 `/usr/local/Ascend/latest`），目标板卡可用 `npu-smi info` 查询型号。

1. **生成算子工程骨架**

   ```bash
   ${INSTALL_DIR}/python/site-packages/bin/msopgen gen \
     -i <本工程目录>/add_custom.json \
     -c ai_core-<soc_version> \
     -lan cpp \
     -out <输出目录>/AddCustom
   ```

2. **替换实现文件**：将本工程 `op_host/`、`op_kernel/` 下的
   `add_custom.cpp`、`add_custom_tiling.h` 拷贝到生成的 `AddCustom` 工程中同名位置，
   覆盖模板生成的文件（`build.sh`、`CMakeLists.txt`、`cmake/`、`framework/`、`scripts/` 等保持生成结果不变）。

3. **修改编译配置**：将 `CMakePresets.json` 中 `ASCEND_CANN_PACKAGE_PATH` 替换为 CANN 实际安装路径。

4. **编译**：

   ```bash
   cd AddCustom
   ./build.sh
   ```

   成功后在 `build_out/` 下生成安装包 `custom_opp_<target os>_<target architecture>.run`。

5. **部署**：

   ```bash
   ./custom_opp_*.run                      # 默认安装到 OPP 算子库 vendors/customize
   # 或指定路径安装：
   ./custom_opp_*.run --install-path=<path>
   source <path>/vendors/<vendor_name>/bin/set_env.bash
   ```

## 5. ST 测试

```bash
export DDK_PATH=${INSTALL_DIR}/runtime/lib64/ddk
export NPU_HOST_LIB=${INSTALL_DIR}/runtime/lib64/stub
cd ${INSTALL_DIR}/python/site-packages/bin
./msopst run -i <本工程目录>/AddCustom_case.json -soc <soc_version> -out <输出目录>
```

测试用例：

| 用例 | shape | 验证点 |
| --- | --- | --- |
| Test_AddCustom_001 | [8, 2048] | 对齐 shape（官方样例规格） |
| Test_AddCustom_002 | [3, 7] | 小数据、非对齐（21 元素 < 8 核均分余量场景） |
| Test_AddCustom_003 | [5, 999] | 大数据、非对齐（4995 元素，核间余量 + 尾块） |

## 6. 注意事项

- `op_host/add_custom.cpp` 中 `AddConfig("ascend910b3")` 请替换为目标 AI 处理器实际型号
  （如 `ascend910b1` / `ascend910b2` / `ascend910b4` 等，与 msopgen `-c` 参数同系列）；
- kernel 中 `TILING_KEY_IS(1)` 分支与 `TilingFunc` 中 `SetTilingKey(1)` 一一对应；
- 数据类型固定为 float16：如后续需扩展 float32 等类型，需同步修改
  `add_custom.json`、算子注册的 `DataType` 以及 kernel 中的 `half` 类型与
  `pipe.InitBuffer` 的字节数计算；
- 本实现未使用工作空间（workspace = 0）。
