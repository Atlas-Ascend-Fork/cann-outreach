# InplaceRsqrt 算子（AscendC）

## 1. 算子功能

`InplaceRsqrt` 对输入张量**逐元素原地计算** `y = 1 / sqrt(x)`，结果直接**覆盖**输入张量内存，不产生额外输出张量。

| 项目 | 说明 |
| --- | --- |
| 计算语义 | `self = 1 / sqrt(self)`，逐元素 |
| 输入/输出 | 单张量 `self`，in-place（输出与输入同一块 GM 内存） |
| Shape | 4 维 `[N4, N3, N2, N1]`（逐元素算子，任意合法 4 维尺寸均可） |
| 数据类型 | `float16`（FP16 / `half`） |
| 数据格式 | `ND` |
| Kernel 入参 | `LocalTensor<half> self` |
| 计算指令 | 向量指令 `Vrsqrt`（Da Vinci `vrsqrt` 的 AscendC 封装），批量向量化，无标量循环 |

### 实现要点

- **向量化**：Kernel 以 UB 块（`RSQRT_BLOCK_LEN = 1024` 个 half）为单位执行
  `DataCopy(GM→UB) → Vrsqrt → DataCopy(UB→GM)`，块循环是标准向量化模式，不存在逐元素标量循环。
- **in-place 安全**：每个块完整读入 UB 后才回写同一 GM 区间；各 AI Core 处理互不相交的元素区间（tiling 均分 + 余数前 N 个核各多 1 个元素），无数据竞争，无需临时输出张量。
- **Host/Device 共享 tiling**：`op_host/tiling.h` 是 tiling 布局的唯一事实来源，Host 与 Kernel 共同 include，`TilingInplaceRsqrt`（24 字节，无内部 padding）经 `GetTilingData`/`memcpy` 原样传递。

## 2. 目录结构

```
InplaceRsqrt/
├── build.sh                     # 构建入口（source CANN 环境 + cmake 配置/编译）
├── CMakeLists.txt               # 构建配置（CANN 环境探测、SoC 版本、子工程）
├── README.md                    # 本文件
├── op_host/                     # Host 侧实现与 tiling
│   ├── CMakeLists.txt
│   ├── tiling.h                 # 共享 tiling 结构（RSQRT_BLOCK_LEN + TilingInplaceRsqrt）
│   ├── op_host.cpp              # tiling 函数 InplaceRsqrt(context, workspace, bytes)
│   └── op_def/
│       └── inplace_rsqrt_def.yaml   # 算子定义（FP16 / ND / in-place）
├── op_kernel/                   # Kernel 侧实现
│   ├── CMakeLists.txt
│   └── inplace_rsqrt.cpp        # extern "C" __aicore__ void InplaceRsqrt(GM_ADDR self)
└── scripts/                     # 辅助脚本 + 测试/验证脚本
    ├── gen_test_data.py         # 生成 FP16 4-D 输入 + 1/sqrt(x) 参考结果
    ├── run_op.py                # ACL 运行时设备执行辅助（H2D/D2C + aclnn 启动模板）
    └── verify_result.py         # 设备输出 vs 参考结果比对（FP16 容差判定）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | 安装 CANN 的 Linux（Ascend 服务器），构建机与 NPU 同机 |
| CANN 工具包 | 8.x 系列（AscendC API：`LocalTensor` / `TPipe` / `TBuf` / `DataCopy` / `Vrsqrt`） |
| 硬件 | 默认按 **Ascend 910B**（20 个 AI Core）配置；310P 等其它 SoC 见下方"按 SoC 调整" |
| 主机编译器 | C++17（gcc/clang） |
| 构建工具 | CMake ≥ 3.13 |
| 验证依赖 | Python 3 + NumPy；设备运行需 CANN 环境（`source $ASCEND_HOME/set_env.sh`） |

### 按 SoC 调整

- 构建时指定 SoC：`SOC_VERSION=ascend310p ./build.sh`（透传给 AscendC 编译器 `--soc_version`）。
- AI Core 数量：`op_host/op_host.cpp` 中 `kDefaultAICoreNum`（910B = 20，310P = 8，请按目标芯片核对；如你的 CANN tiling 框架提供了核数查询接口，可在 tiling 函数中改用该接口）。
- 向量块长：`op_host/tiling.h` 中 `RSQRT_BLOCK_LEN`（保持为 FP16 向量宽 128 的整数倍即可，Host/Kernel 自动一致）。

### CANN 版本差异提示

- 若所用 CANN 版本的向量 API 未暴露 `Vrsqrt`，可在 Kernel 中等效替换为两条向量指令：
  `Sqrt(tmp, inBuf, len); Reciprocal(outBuf, tmp, len);`（需第三个 UB 缓冲 `tmp`）。
- 当前核索引 API 若在你的版本中名为 `GetCurBlockIdx()`，将 Kernel 中 `GetBlockIdx()` 改名即可。
- `op_def/inplace_rsqrt_def.yaml` 的 in-place 标注字段（`in_place` / `in_place_input`）请按目标 CANN 的 op_def schema 核对；字段集以你的 CANN 版本为准。

## 4. 编译命令

前置：`source $ASCEND_HOME/set_env.sh`（build.sh 会自动尝试）。

**一键构建（推荐）：**

```bash
cd InplaceRsqrt
./build.sh                        # 默认 SoC: ascend910b
# 或指定 SoC：
SOC_VERSION=ascend310p ./build.sh
```

**手动等价命令：**

```bash
cmake -S . -B build -DSOC_VERSION=ascend910b -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

**产物：**

| 产物 | 说明 |
| --- | --- |
| `build/op_kernel/InplaceRsqrt.o` | AscendC Kernel 目标文件（设备侧） |
| `build/op_host/libinplace_rsqrt_host.so` | Host tiling 库 |

`build/` 为构建产物目录，不属于交付源码（交付目录根仅 6 项）。

## 5. 验证方法

验证三步（均在工程根目录执行）：

**Step 1 — 生成测试数据**

```bash
python3 scripts/gen_test_data.py                 # 默认 shape [2,3,4,16], FP16, 正值
python3 scripts/gen_test_data.py --shape 4,8,16,32 --seed 7
```

生成 `inplace_rsqrt_input.bin`（输入）、`inplace_rsqrt_ref.bin`（FP32 计算后转 FP16 的参考结果）、`inplace_rsqrt_meta.npy`（shape 元信息）。

**Step 2 — 设备运行**

```bash
source $ASCEND_HOME/set_env.sh
python3 scripts/run_op.py --input inplace_rsqrt_input.bin \
    --meta inplace_rsqrt_meta.npy \
    --output inplace_rsqrt_output.bin \
    --op-lib <你的 aclnn 自定义算子包.so> \
    --device 0
```

说明：CANN 通过打包后的 aclnn 自定义算子接口启动 AscendC 算子；`run_op.py` 已实现
`aclnnInplaceRsqrtGetWorkspace → aclOpExecutorCreate → aclnnInplaceRsqrt` 的标准启动流程，
内存管理（H2D/D2C）与版本无关。若你的算子包导出符号名不同，改 `launch_via_aclnn()` 顶部的
`SYMBOL_GET_WS` / `SYMBOL_LAUNCH` 即可。未提供 `--op-lib` 时脚本只做 H2D 并明确报错退出（不假报成功）。

**Step 3 — 结果比对**

```bash
python3 scripts/verify_result.py --output inplace_rsqrt_output.bin
```

判定标准：`max_rel_error ≤ 1e-2`（FP16 下 vrsqrt 的正常误差量级）输出 `PASS`；否则 `FAIL` 并以非零码退出。可用 `--rel-tol` 调整阈值。

**数值约定**：测试输入为正值（`rsqrt` 对 `x ≤ 0` 无定义）；若需覆盖边界，可另行约定 0/负数的 NaN/Inf 行为。

## 6. 交付约束自查

- 根目录仅 6 项：`op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md`。
- 测试/验证脚本统一在 `scripts/`，无独立 `test/`、`tests/` 目录。
- 交付目录不含 `.git*` 等 Git 元数据、缓存、编译产物、日志、压缩包；未执行 `git init`。
