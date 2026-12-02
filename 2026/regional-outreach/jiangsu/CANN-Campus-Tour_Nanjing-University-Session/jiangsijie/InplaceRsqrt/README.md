# InplaceRsqrt 算子 (Ascend C)

基于 CANN 工程化算子开发流程 (op_host / op_kernel / scripts) 实现的 **in-place 逆开方**算子：对输入张量按元素计算 `1 / sqrt(x)`，并将结果**写回输入张量所在的同一块内存**（覆盖输入）。

## 1. 算子概览

| 项目 | 说明 |
| --- | --- |
| 算子类型 | `InplaceRsqrt` |
| Kernel 入口 | `inplace_rsqrt`（Ascend C，Vector-only） |
| 计算公式 | `self = 1 / sqrt(self)`，逐元素，in-place |
| 输入 | `self`：4 维张量，`float16`，`ND` 格式，如 `[N4, N3, N2, N1]` |
| 输出 | `self`（与输入同名，即同一内存；框架生成 Kernel 入口参数 `self_ref`） |
| 计算单元 | 向量单元（AI Core Vector），`AscendC::Rsqrt`（底层映射 `vrsqrt` 向量指令） |
| Workspace | 无 |
| 数值约束 | `x > 0`；`x = 0` 结果未定义（rsqrt(0) → inf/NaN） |
| 精度说明 | `Rsqrt(half)` 硬件指令精度不满足"双千分之一"对比要求（CANN 文档），如需更高精度可用 `Div + Sqrt` 替代 |

## 2. 目录结构

```
.
├── build.sh                  # 构建入口 (Linux)
├── CMakeLists.txt            # 根构建配置 (CANN AddOp 流程)
├── README.md                 # 本文档
├── op_host/                  # Host 侧
│   ├── CMakeLists.txt        #   Host Tiling 库构建配置
│   ├── inplacersqrt.cpp      #   算子原型注册 (OpDef)、Shape/dtype 推导、Tiling 函数
│   └── inplacersqrt_tiling.h #   TilingData 结构体 + Host/Kernel 共享常量
├── op_kernel/                # Kernel 侧
│   ├── CMakeLists.txt        #   Kernel 库构建配置
│   └── inplacersqrt.cpp      #   in-place 向量化 Rsqrt 实现 (多核切分 + 双缓冲流水)
└── scripts/                  # 辅助脚本与测试/验证脚本
    ├── check_env.sh          #   环境自检 (CANN / 设备 / 构建依赖)
    ├── test_inplacersqrt.cpp #   ACLNN C 接口功能验证程序
    ├── build_test.sh         #   编译验证程序
    └── run_test.sh           #   一键验证 (自检 -> 构建 -> 编译测试 -> 运行)
```

> 工程根目录仅包含上述 6 项（`op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md`），不包含任何 Git 元数据、缓存或编译产物（`build/` 为构建后生成，不属于交付内容）。

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | **Linux**（CANN 算子构建工具链不支持在 Windows 上直接编译；本目录在 Windows 上仅用于编辑/交付） |
| CANN 版本 | CANN 8.0 RC 及以上（代码按 CANN 8/9 工程化算子开发 API 编写：`gert::TilingContext`、`OpDef` 注册、`GET_TILING_DATA`、`AscendC::Rsqrt`） |
| 硬件 | 支持 Ascend C 的训练/推理卡，默认目标 `ascend910b`（Atlas A2 / Atlas 300I Duo 等）；可按环境改为其他系列 |
| 环境变量 | `ASCEND_HOME_PATH` 指向 Ascend toolkit 目录（如 `/usr/local/Ascend/ascend-toolkit/latest`） |
| 构建工具 | cmake ≥ 3.16、g++ (C++17) |

## 4. 编译

### 4.1 一键构建（推荐）

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest   # 按实际路径
./build.sh                                   # 默认 SOC=ascend910b
SOC=ascend910_9391 ./build.sh                # 指定其他 AI 处理器系列
```

### 4.2 手工 CMake

```bash
cmake -S . -B build \
      -DASCEND_SOC_SERIES=ascend910b \
      -DASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

构建流程（由根 `CMakeLists.txt` 驱动）：

1. `npu_op_code_gen`：依据 `op_host/inplacersqrt.cpp` 的 `OpDef` 注册信息自动生成 opapi/ACLNN 接口（`aclnnInplaceRsqrt*`）与 fallback 代码；
2. `npu_op_library(cust_opapi ACLNN ...)`：构建 ACLNN 库；
3. `npu_op_library(cust_optiling TILING ...)`：构建 Host Tiling 库；
4. `npu_op_library(cust_kernel KERNEL ...)`：按目标 SOC 编译 Kernel（生成 `.o`）；
5. `npu_op_package_add`：打包为自定义算子包（位于 `build/` 下）。

### 4.3 部署算子包

将 `build/` 下生成的算子包目录拷贝到 CANN 自定义算子目录（不同版本路径略有差异）：

```bash
cp -r build/<算子包目录> ${ASCEND_HOME_PATH}/opp/vendors/
```

> 验证脚本 `scripts/` 直接从 `build/` 目录定位产物，无需部署。

## 5. 验证方法

```bash
bash scripts/run_test.sh                 # 全流程: 环境自检 -> 构建 -> 编译测试 -> 运行
bash scripts/run_test.sh --no-rebuild    # 算子已构建过, 跳过构建步骤
```

各步骤含义：

| 步骤 | 脚本 | 作用 |
| --- | --- | --- |
| 1 | `scripts/check_env.sh` | 检查 `ASCEND_HOME_PATH`、CMake 模块、cmake/g++、`npu-smi` 设备状态 |
| 2 | `./build.sh` | 构建算子包 |
| 3 | `scripts/build_test.sh` | 在 `build/` 中定位生成的 ACLNN 头文件，编译 `test_inplacersqrt.cpp` |
| 4 | `build/inplacersqrt_test` | 运行 ACLNN 功能验证 |

验证程序 `test_inplacersqrt.cpp` 的行为：

1. 构造 4D float16 输入 `[2, 4, 16, 64]`（8192 元素，128 的整数倍），取值 `x ∈ [0.01, 1.01)`；
2. 调用 `aclnnInplaceRsqrtGetWorkspace` / `aclnnInplaceRsqrt`，**输入与输出传入同一 GM 地址**，即验证 in-place 语义；
3. 将结果拷回主机，与 CPU 参考实现 `1/sqrt(x)` 逐元素对比（`rel=2e-2, abs=1e-2`，容差按 half 精度与 `Rsqrt` 指令误差特性设定）；
4. 全部元素通过时输出 `TEST PASSED` 并返回 0，否则打印差异并返回 1。

> 接口以构建自动生成的 `aclnn_inplacersqrt.h` 为准；若 CANN 版本生成的头文件名或签名略有差异，按生成结果微调 `scripts/test_inplacersqrt.cpp` 顶部的 include 与两处调用（参数顺序为：输入、输出、shape、dtype、workspace、workspaceSize、opExecutor / stream）。

## 6. Shape 与数据约束

| 约束 | 要求 | 原因 |
| --- | --- | --- |
| 维度 | 4 维 `[N4, N3, N2, N1]` | 算子按 4D shape 注册 |
| dtype | `float16`（`DT_FLOAT16`） | 算子按 float16 注册 |
| format | `ND` | 逐元素算子，ND 下全元素连续 |
| 总元素数 | `totalLength % 128 == 0` | 128 = `NUM_BLOCKS(8) × BUFFER_NUM(2) × ALIGN_LEN(8)`：保证每核数据量可整除切分、tile 长度为 16B 对齐单位整数倍 |

Tiling 参数（`op_host/inplacersqrt_tiling.h`）：

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `NUM_BLOCKS` | 8 | AI Core 数（`SetSimdNumBlocks`；Kernel 侧 `GetBlockNum()` 一致） |
| `BUFFER_NUM` | 2 | 本地存储双缓冲份数 |
| `ALIGN_LEN` | 8 | half 的 DataCopy 对齐元素数（16B） |
| `BASE_TILE_LEN` | 1024 | 单 tile 目标元素数（2KB，UB 容量内） |

Tiling 推导（Host）：`blockLength = totalLength / NUM_BLOCKS`；取最小满足
`tileLength = blockLength / (tileNum × BUFFER_NUM)` 为 `ALIGN_LEN` 整数倍且 `≤ BASE_TILE_LEN`
的 `tileNum`（`tileLength` 尽量大以减少流水次数）。

## 7. Kernel 实现要点

- **多核切分**：全量元素按序均分到 8 个 AI Core，每核处理连续 `blockLength` 段（`GetBlockIdx()` 定位）；
- **双缓冲流水**：每核内 `tileNum × BUFFER_NUM` 次循环，`MTE2 搬入 → Vector 计算 → MTE3 写回`，用 `SetFlag/WaitFlag`（`V_MTE2` / `MTE2_V` / `V_MTE3` / `MTE3_V`）事件同步，搬运与计算重叠；
- **批量向量化**：核心计算为 `AscendC::Rsqrt(outLocal, inLocal, tileLength)` —— 单目向量接口，一次对整个 tile（最多 1024 个 half）向量化计算，底层映射 `vrsqrt` 指令，**无标量循环**；
- **in-place 正确性**：输出 `self_ref` 与输入 `self` 指向同一 GM 内存；每个 tile 先完整读出到本地存储、计算完成后再写回原位，读写不冲突；若框架将输出分配到不同内存，则退化为普通 copy 语义，结果同样正确。

## 8. 常见问题

| 问题 | 处理 |
| --- | --- |
| `ASCEND_HOME_PATH is empty` | 先 `export ASCEND_HOME_PATH=<Ascend toolkit 路径>` 再构建 |
| shape 被拒绝（tiling 失败） | 确认 4 维、float16、ND，且总元素数为 128 的整数倍（如 `[2,4,16,64]`） |
| 与参考值对比误差偏大 | 属 `Rsqrt(half)` 指令精度特性（文档明确不满足双千分之一）；验证容差已放宽，如需高精度改用 `Div+Sqrt` |
| 目标卡型不是 ascend910b | 构建时 `SOC=<系列名> ./build.sh`，`AddConfig` 会随 CMake 变量自动同步 |
| 在 Windows 上编译报错 | CANN 算子构建仅支持 Linux；请使用 Linux 环境（含 WSL/远程机）构建 |
| 找不到 `aclnn_inplacersqrt.h` | 先执行 `./build.sh` 确认算子包构建成功，再运行 `scripts/build_test.sh` |
