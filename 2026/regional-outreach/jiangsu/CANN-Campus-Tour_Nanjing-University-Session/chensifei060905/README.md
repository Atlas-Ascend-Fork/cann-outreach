# add_custom 算子（Ascend C）

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`。

| 项目 | 说明 |
|------|------|
| 算子名称 | `add_custom`（op 类型名 `AddCustom`） |
| 数学公式 | `z = x + y`（逐元素） |
| 输入 | `x`、`y`：float16，ND 格式，2 维 `[N2, N1]` |
| 输出 | `z`：float16，ND 格式，shape 与输入一致 |
| 编程语言 | Ascend C（CANN 矢量算子编程框架） |

## 目录结构

```
add_custom/
├── README.md                     # 本说明
├── add_custom.json               # 算子原型定义（fp16 / ND，x、y 输入，z 输出）
├── CMakeLists.txt                # 工程根 CMake（官方模板）
├── CMakePresets.json             # CMake 编译预设（官方模板）
├── build.sh                      # 编译入口脚本（官方模板）
├── cmake/                        # 编译脚本与公共 CMake 文件（官方模板）
│   ├── config.cmake / func.cmake / intf.cmake / makeself.cmake
│   └── util/                     # 构建脚本（Python/sh）与 makeself 打包工具
├── framework/                    # 算子适配插件（TF 插件，无需修改）
├── scripts/                      # 算子包安装/升级脚本（官方模板）
├── op_host/
│   ├── CMakeLists.txt            # Host 侧 CMake（官方模板）
│   ├── add_custom_tiling.h       # Tiling 数据结构定义
│   └── add_custom.cpp            # Host 侧：原型注册 + Shape 推导 + Tiling 实现
├── op_kernel/
│   ├── CMakeLists.txt            # 内核侧 CMake（官方模板）
│   └── add_custom.cpp            # 算子核函数（Device 侧，Ascend C）
└── test/
    └── AddCustom_case.json       # msopst ST 测试用例（shape [8, 2048]）
```

> 本代码与 CANN 官方 AddCustom 样例（gitee.com/ascend/samples，7.0.0 分支
> `operator/AddCustomSample/FrameworkLaunch/AddCustom`）保持一致，并按需求固定为
> float16 / ND / 2D。

## 环境要求

- 昇腾 AI 处理器（Atlas 系列，如 910B）+ Linux 环境
- CANN 软件包（7.0 及以上，含 AscendC 编译工具链与 `msopst` ST 测试工具）
- 用 `npu-smi info` 查询本机 AI 处理器型号（下文记为 `<soc_version>`，如 `ascend910b`）

## 开发流程（编译 / 部署 / 测试）

### 1. 工程准备

本工程已是完整的官方算子工程模板（构建体系文件取自 CANN 官方 AddCustom 样例，
3 个待实现文件 `op_kernel/add_custom.cpp`、`op_host/add_custom.cpp`、
`op_host/add_custom_tiling.h` 已填充），将整个 `add_custom/` 目录拷贝到
安装了昇腾 NPU + CANN 的 Linux 环境即可，**无需再运行 msopgen**。

> 如需用官方工具链自行生成工程：`${INSTALL_DIR}/python/site-packages/bin/msopgen gen -i add_custom.json -c ai_core-<soc_version> -lan cpp -out AddCustom`，
> 再将本工程的 3 个待实现文件覆盖到生成的工程中。

### 2. 编译

修改 `CMakePresets.json` 中 `ASCEND_CANN_PACKAGE_PATH` 为 CANN 实际安装路径
（如 `/usr/local/Ascend/ascend-toolkit/latest`），然后执行编译入口脚本：

```bash
cd add_custom
./build.sh
```

`ASCEND_COMPUTE_UNIT` 默认已包含 `ascend310p;ascend310b;ascend910;ascend910b` 四种芯片，
可按需增删。

成功后在 `build_out/` 下生成自定义算子安装包 `custom_opp_<os>_<arch>.run`
（如 `custom_opp_ubuntu_x86_64.run`）。

### 3. 部署算子包

`build.sh` 编译过程中已自动运行生成的 `.run` 完成安装，也可手动安装：

```bash
cd build_out
./custom_opp_<os>_<arch>.run
```

默认安装到 OPP 算子库 `vendors/customize` 目录。如需指定安装路径：

```bash
./custom_opp_<os>_<arch>.run --install-path=<path>
# 使用前需执行：source <path>/vendors/<vendor_name>/bin/set_env.bash
```

### 4. ST 测试（msopst）

测试用例见 `test/AddCustom_case.json`（shape `[8, 2048]`，float16，ND）。
配置环境变量后执行：

```bash
export DDK_PATH=$HOME/Ascend/ascend-toolkit/latest
export NPU_HOST_LIB=$HOME/Ascend/ascend-toolkit/latest/runtime/lib64/stub

cd $HOME/Ascend/ascend-toolkit/latest/python/site-packages/bin
./msopst run -i <path>/add_custom/test/AddCustom_case.json -soc <soc_version> -out <path>/add_custom/test
```

成功时屏显 `success count: 1, failed count: 0`，详细结果见输出目录下的 `st_report.json`。

## Tiling 策略说明

| 参数 | 取值 | 含义 |
|------|------|------|
| `BLOCK_DIM` | 8 | 参与并行的 AI Core 数量 |
| `TILE_NUM` | 8 | 每个 Core 内的数据分块数 |
| `BUFFER_NUM` | 2 | 双缓冲个数 |

- Host 侧 `TilingFunc` 从输入 `x` 的 shape 取总元素数 `totalLength = N2 * N1`，
  写入 `TilingData{totalLength, tileNum}` 序列化传给内核。
- Kernel 侧每个 Core 处理 `blockLength = totalLength / BLOCK_DIM` 个元素，
  再均分为 `tileNum` 个 tile，`tileLength = blockLength / TILE_NUM / BUFFER_NUM`；
  通过 `TPipe` / `TQue`（VECIN/VECOUT 双缓冲）实现
  **CopyIn（GM→UB）→ Compute（矢量 Add）→ CopyOut（UB→GM）** 三级流水，
  数据搬运与计算重叠执行。
- 使用 Ascend C 矢量算子 `Add(zLocal, xLocal, yLocal, tileLength)` 完成逐元素加法。

**Shape 约束**：内核按整数均分计算，要求 `totalLength` 能被
`BLOCK_DIM × TILE_NUM × BUFFER_NUM = 128` 整除（如 `[8, 2048]` = 16384 ✓）。
若需支持任意 2D shape，可在 `TilingFunc` 中按 `totalLength` 动态调整 `TILE_NUM`
并对余数做尾部处理。

## 关键 API 一览

| API | 作用 |
|-----|------|
| `TPipe` | 统一管理 UB 内存（为 Queue 分配缓冲） |
| `TQue<QuePosition::VECIN/VECOUT, N>` | UB 队列，支持双缓冲流水 |
| `GlobalTensor<T>` | 管理 GM 上的张量数据段（按 Core 均分） |
| `DataCopy(dst, src, count)` | GM ↔ UB 数据搬运 |
| `Add(dst, src0, src1, count)` | 矢量逐元素加法 |
| `AllocTensor / EnQue / DeQue / FreeTensor` | Queue 内 LocalTensor 的分配与进出队 |
| `GetBlockIdx / GetBlockNum` | 获取当前 Core 序号 / Core 总数 |
| `GET_TILING_DATA` | 内核侧读取 Host 传入的 Tiling 参数 |

## 快速验证（核函数直调）

`op_kernel/add_custom.cpp` 末尾提供了 `add_custom_do` 直调入口
（`__CCE_KT_TEST__` 未定义时编译）。在算子工程编译产物基础上，可以不走框架拉起，
直接调用内核验证正确性；完整验证建议走上面的 ST 测试流程。
