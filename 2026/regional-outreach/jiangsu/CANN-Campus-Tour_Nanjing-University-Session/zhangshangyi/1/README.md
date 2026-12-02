# add_custom 算子工程（Ascend C）

基于 **Ascend C** 实现的逐元素加法自定义算子 `add_custom`，采用 **Kernel 直调（`<<<>>>` 内核调用符）** 方式开发。本工程仅提供完整源码与工程文件，未包含编译产物，也未执行编译、运行或测试。

---

## 1. 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，得到输出张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 / 核函数名 | `add_custom` |
| 数学公式 | `z[i, j] = x[i, j] + y[i, j]` |
| 输入 | `x`、`y` |
| 输出 | `z` |
| Shape | 二维 `[N2, N1]`，`x`、`y`、`z` 形状一致；默认验证 Shape 为 `[8, 2048]`，支持任意合法二维 Shape |
| 数据类型 | `float16`（Ascend C 中为 `half`） |
| 数据格式 | `ND` |
| 广播 | 不支持，要求 `x`、`y`、`z` 形状完全相同 |

### 实现要点

- **ND 展平**：ND 格式在 Global Memory 中按行优先连续排布，因此二维张量可无损展平为长度 `N2 * N1` 的一维数据做逐元素运算。
- **Host 侧 Tiling**（`op_host/add_custom_tiling.h`）：根据 Shape 与可用 AI Core 数计算 `blockDim`、`blockLength`、`tileLength`、`tileNum`、`paddedLength`。为符合 `DataCopy` 的 32 字节对齐要求，单个 tile 的元素数取 16 的倍数，每核长度向上对齐；GM 缓冲按 `paddedLength = blockDim * blockLength` 分配并在 Host 侧尾部补零，**仅前 `totalLength` 个元素为有效结果**。
- **Kernel 侧流水**（`op_kernel/add_custom.cpp`）：`KernelAdd` 类使用 `TPipe` + `TQue` 双缓冲（`BUFFER_NUM = 2`），按 `CopyIn -> Compute -> CopyOut` 三阶段流水；`Compute` 调用 `AscendC::Add(zLocal, xLocal, yLocal, tileLength)` 完成 float16 加法。
- **核函数下发**：`add_custom_do` 使用 `add_custom<<<blockDim, nullptr, stream>>>(x, y, z, tiling)` 下发；Tiling 参数按值传入，避免额外 GM tiling 缓冲。
- **CPU 调测**：`RUN_MODE=cpu` 时通过 `ASCENDC_CPU_DEBUG` 宏切换到 `ICPU_RUN_KF` 路径，使用 `tikicpulib` 在 CPU 上仿真核函数。

---

## 2. 目录结构

工程根目录 **仅包含以下六项**：

```
add_custom/
├── CMakeLists.txt          # 构建配置（Host 可执行程序 + Ascend C Kernel 动态库）
├── README.md               # 本说明文档
├── build.sh                # 构建入口
├── op_host/                # Host 侧实现与 Tiling 文件
│   ├── add_custom.cpp      # Host 主程序：ACL 调度、Tiling 计算、核函数下发、结果回读
│   ├── add_custom_tiling.h # Tiling 数据结构与 Host 侧 Tiling 计算（Host/Kernel 共用）
│   └── data_utils.h        # ACL 返回值检查、二进制文件读写辅助
├── op_kernel/              # Kernel 侧实现
│   └── add_custom.cpp      # Ascend C 核函数、KernelAdd 双缓冲流水、add_custom_do 启动封装
└── scripts/                # 辅助脚本及测试/验证脚本（不另建 test/ 或 tests/）
    ├── gen_data.py         # 生成 float16 输入 x/y 与真值 golden
    ├── verify_result.py    # 比对算子输出与 golden
    └── run_test.sh         # 端到端验证：生成数据 -> 运行 -> 比对
```

---

## 3. 适用环境

| 类别 | 要求 |
| --- | --- |
| 硬件 | 华为昇腾 AI 处理器：Atlas A2 训练/推理系列（Ascend 910B1/910B2/910B3/910B4）、Atlas 训练/推理系列（Ascend 910A/910B、310P1/310P3）、Atlas 200I/500 A2 推理产品（310B 系列）等 |
| AI 软件 | CANN 开发套件包与驱动/固件已按《CANN 软件安装指南》部署，建议 CANN 7.0 / 8.0 及以上；需包含 `compiler/tikcpp/ascendc_kernel_cmake`（或 `tools/tikcpp/ascendc_kernel_cmake`）与 `bisheng` 编译器 |
| 构建工具 | CMake >= 3.16、GCC/G++ >= 7.3（建议 9.3+，需支持 C++17）、GNU Make |
| 验证工具 | Python 3.8+、NumPy（用于生成与比对 float16 数据） |
| 环境变量 | 运行前需加载 CANN 环境：`source ${ASCEND_HOME_PATH}/bin/setenv.bash`（部分版本为 `set_env.sh`）；`build.sh` 会自动尝试加载 |

> 上板运行（`RUN_MODE=npu`）需要真实 NPU；`sim` 使用 CANN 仿真库，`cpu` 使用 `tikicpulib` CPU 调测库，后两者无需上板。

---

## 4. 编译命令

### 4.1 一键构建（推荐）

```bash
cd add_custom
bash build.sh                                # 默认 npu / Ascend910B1 / Release
bash build.sh --run-mode npu --soc-version Ascend910B1 \
              --install-path /usr/local/Ascend/ascend-toolkit/latest
bash build.sh -r cpu -v Ascend910B1          # CPU 调测模式
bash build.sh -r sim -v Ascend910B1          # NPU 仿真模式
bash build.sh --help                         # 查看全部选项
```

`build.sh` 完成：定位 CANN 路径并加载环境 → `cmake -B build` → `cmake --build build -j` → `cmake --install build`。

主要选项：

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `-r, --run-mode` | `cpu` / `sim` / `npu` | `npu` |
| `-v, --soc-version` | 芯片型号，如 `Ascend910B1` | `Ascend910B1` |
| `-i, --install-path` | CANN 安装路径；缺省时依次取 `ASCEND_HOME_PATH`、`ASCEND_TOOLKIT_HOME`、`~/Ascend/ascend-toolkit/latest`、`/usr/local/Ascend/ascend-toolkit/latest` | 自动探测 |
| `-b, --build-type` | `Release` / `Debug` | `Release` |
| `-p, --install-prefix` | 产物安装目录 | `./out` |
| `-j, --jobs` | 并行编译线程数 | `nproc` |

构建产物：

```
out/bin/add_custom_test                       # Host 侧可执行程序
out/lib/libascendc_kernels_<mode>.so          # Ascend C Kernel 动态库
```

> 部分 CANN 版本由 `ascendc_library` 自行安装 Kernel 库到 `out/lib`；若该库仍位于 `build/` 目录，可将 `build/` 一并加入 `LD_LIBRARY_PATH`。

### 4.2 直接使用 CMake（等价方式）

```bash
source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash
cmake -B build \
  -DRUN_MODE=npu \
  -DSOC_VERSION=Ascend910B1 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
  -DCMAKE_INSTALL_PREFIX=$(pwd)/out
cmake --build build -j
cmake --install build
```

> 若 CANN 的 `ascendc_kernel_cmake` 位于 `tools/tikcpp/` 下，`CMakeLists.txt` 会自动切换查找路径；也可将 `${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake` 加入 `CMAKE_PREFIX_PATH`。

---

## 5. 验证方法

全部测试脚本位于 `scripts/`，推荐一键端到端验证：

```bash
cd add_custom
bash scripts/run_test.sh

# 自定义 Shape / 核数 / 运行模式
N2=4 N1=4096 CORES=8 RUN_MODE=npu bash scripts/run_test.sh
```

脚本执行流程：

1. 若 `./out/bin/add_custom_test` 不存在，自动调用 `build.sh` 构建；
2. `python3 scripts/gen_data.py ${N2} ${N1}` 生成 `input/input_x.bin`、`input/input_y.bin`、`output/golden.bin`（均为 float16 原始二进制，真值 `golden = x + y`）；
3. 执行 `out/bin/add_custom_test ${N2} ${N1} ${CORES}`，由 Host 侧下发 `add_custom` 核函数，输出 `output/output_z.bin`；
4. `python3 scripts/verify_result.py output/output_z.bin output/golden.bin` 逐元素比对，不一致元素比例 `<= 1e-3` 时打印 `test pass`。

也可分步手动验证：

```bash
mkdir -p input output
python3 scripts/gen_data.py 8 2048                 # 默认 Shape
export LD_LIBRARY_PATH=$(pwd)/out/lib:$(pwd)/out/lib64:$LD_LIBRARY_PATH
./out/bin/add_custom_test 8 2048 8                # [N2, N1, coreNum]
python3 scripts/verify_result.py output/output_z.bin output/golden.bin
```

判定标准：`rtol = 1e-3`、`atol = 1e-3`，错误率阈值 `1e-3`。由于 float16 精度有限，验证脚本使用容差比较而非严格位相等。

`add_custom_test` 命令行：`./out/bin/add_custom_test [N2] [N1] [coreNum]`，缺省为 `8 2048 8`；`--help` 可查看用法。运行日志会打印 Tiling 参数（`blockDim`、`blockLength`、`tileLength`、`tileNum` 等），可用于核对切分是否符合预期。

---

## 6. 交付约定

- 工程根目录严格只有 `op_host/`、`op_kernel/`、`scripts/`、`build.sh`、`CMakeLists.txt`、`README.md` 六项。
- 测试/验证脚本统一放在 `scripts/`，未建立 `test/` 或 `tests/` 目录。
- 交付目录及其子目录不含 `.git/`、`.gitignore`、`.gitattributes`、`.gitmodules`、`.gitkeep` 等 Git 文件/元数据，未执行 `git init`，也不含缓存、编译产物、日志、压缩包或无关文件。
- `build.sh` 运行时生成的 `build/`、`out/`、`input/`、`output/` 属于临时构建与测试数据，不属于交付内容；如需重新交付，删除这些目录即可。
