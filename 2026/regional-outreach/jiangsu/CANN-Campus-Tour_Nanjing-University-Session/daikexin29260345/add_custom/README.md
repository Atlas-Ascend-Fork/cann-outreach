# add_custom Ascend C 自定义算子 (float16, 2D ND)

`add_custom` 是一个使用 **Ascend C** 语言实现的逐元素加法算子，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

## 算子规格

| 项目 | 说明 |
|------|------|
| 输入 `x` | float16，2 维 `[N2, N1]`，ND 格式 |
| 输入 `y` | float16，2 维 `[N2, N1]`，ND 格式（与 `x` 同形状） |
| 输出 `z` | float16，2 维 `[N2, N1]`，ND 格式 |
| 计算公式 | `z[i] = x[i] + y[i]`（逐元素） |

`x`、`y`、`z` 在 GM 中按行主序展平为一维连续数据，kernel 对总元素数 `N2×N1` 做分块并行处理，与具体 2D 形状解耦，任意 `[N2, N1]` 均适用。

## 适用环境

| 项目 | 要求 |
|------|------|
| 芯片 | Ascend 910B（`dav-2201`，默认）；Atlas A5 系列请将 `CMakeLists.txt` 中 `--npu-arch` 改为 `dav-3510` |
| CANN | CANN 8.x toolkit（工程通过 CMake 的 `ASC` 语言编译 `.asc` 文件，依赖 `find_package(ASC)`） |
| 操作系统 | Linux（x86_64 / aarch64） |
| 编译器 | GCC（C++17，Host 侧）+ Ascend C 编译器（随 CANN toolkit 提供，Kernel 侧） |
| Python | Python 3 + numpy（仅 `scripts/` 下验证脚本需要） |

## 文件结构

```
add_custom/
├── op_host/
│   ├── add_custom.asc          Host 侧实现 + main 入口（ACL 内存管理、tiling 计算、kernel 发起）
│   ├── add_custom_tiling.h     Tiling 常量 + AddCustomTilingData 结构体（kernel 与 host 共用）
│   └── data_utils.h            文件读写工具
├── op_kernel/
│   └── add_custom_kernel.asc   Kernel 侧实现（GM↔UB 搬运 + 逐元素加法）
├── scripts/
│   ├── gen_data.py             测试数据生成（input_x.bin / input_y.bin / golden.bin）
│   ├── golden.py               numpy 参考实现 z = x + y
│   └── verify_result.py        精度验证（对比 output.bin 与 golden.bin）
├── build.sh                    构建入口（设置 CANN 环境 → cmake → make）
├── CMakeLists.txt              构建配置（CMake ASC 语言，默认 dav-2201）
└── README.md                   本文档
```

## 编译命令

```bash
# 1. 设置 CANN 环境（按实际安装路径）
source ${ASCEND_HOME_PATH}/set_env.sh

# 2. 进入工程根目录后一键构建
bash build.sh             # 或 bash build.sh --clean（清空 build/ 重建）
```

构建产物为 `build/add_custom`（Kernel 直调可执行文件）。

## 验证方法

在 `build/` 目录下依次执行：

```bash
cd build

# 1. 生成测试数据（shape [5, 1000]，含 0/极值/抵消等边界值）
python3 ../scripts/gen_data.py

# 2. 运行 kernel，读取 input/input_x.bin、input/input_y.bin，
#    输出 output/output.bin
./add_custom

# 3. 精度验证（rtol=1e-3, atol=1e-3）
python3 ../scripts/verify_result.py output/output.bin output/golden.bin
```

验证通过时输出：

```
Verification PASSED! Shape: (5000,)
  Max abs diff: 0.000000e+00
  Max rel diff: 0.000000e+00
```

## 实现说明

### Tiling 设计

- `TILE_LENGTH = 4096`：单次搬运/处理的元素数（单队列 8KB）。
- Host 侧按设备核数（`ACL_DEV_ATTR_VECTOR_CORE_NUM`）把总元素数切分为 `blockNum` 个连续段：
  - 前 `blockNum - 1` 个核各处理 `numPerCore` 个元素（整 tile）；
  - 最后一个核处理 `tailNumLastCore` 个元素，尾部不足一个 tile 的部分按实际长度处理，防止越界。
- 测试形状 `[5, 1000]`（5000 元素）故意不取 4096 的整数倍，覆盖尾部路径。

### UB 内存预算（TILE_LENGTH=4096）

| 队列 | 缓冲数 | 单缓冲 | 小计 |
|------|--------|--------|------|
| `inQueueX` | 2 | 8KB | 16KB |
| `inQueueY` | 2 | 8KB | 16KB |
| `outQueueZ` | 2 | 8KB | 16KB |
| **总计** | | | **48KB**（UB 256KB 内安全） |

### 精度说明

`z = x + y` 为单次向量运算：float16 两输入相加，硬件对精确和做单次舍入到 float16；golden 用 float32 求精确和后再舍入到 float16，两者在值域内应逐位一致。验证容差 `rtol=1e-3 / atol=1e-3` 仅为硬件舍入差异保留的小余量。float16 溢出（和 > 65504）会产生 `inf`，属预期行为，测试数据未触发该场景。

## 常见问题

- **`ASCEND_HOME_PATH 未设置`**：未配置 CANN 环境，先执行 `source ${ASCEND_HOME_PATH}/set_env.sh`（或写入 `~/.bashrc`）。
- **`find_package(ASC) FAILED`**：CANN 版本过低（需 8.x）或 `set_env.sh` 未生效。
- **`Read file failed`**：未先在 `build/` 目录执行 `gen_data.py`，或缺少 `input/`、`output/` 输入文件。
