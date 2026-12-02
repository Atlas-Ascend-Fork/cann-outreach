# atanh 算子（AscendC）

## 1. 算子功能

`atanh` 反双曲正切算子，对输入逐元素计算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 算子名称：`Atanh`
- 输入：1 个，`x`，float16
- 输出：1 个，`y`，float16，与输入同形状
- Shape：4 维 `[N4, N3, N2, N1]`
- 数据格式：ND
- 输入有效定义域：`x ∈ (-1, 1)`

## 2. 目录结构

```
atanh/
├── op_host/
│   ├── atanh.cpp          # Host 侧：算子注册、shape 推导、tiling
│   └── atanh_tiling.h     # Tiling 数据结构
├── op_kernel/
│   └── atanh.cpp          # Kernel 侧：AscendC 设备实现
├── scripts/
│   ├── env_check.sh       # 环境自检脚本
│   ├── gen_test_data.py   # 生成输入数据与参考输出
│   └── verify_result.py   # 结果比对验证
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置
└── README.md
```

## 3. 适用环境

- 硬件：昇腾 AI 处理器（CPU 模拟环境或 Atlas 系列硬件）
- 软件：CANN Toolkit 7.0 及以上（需包含 `tools/ascendc` 构建工具链、ccec 编译器）
- 依赖：CMake ≥ 3.12，Python 3 + numpy（验证脚本使用）
- 环境变量：`ASCEND_CANN_PACKAGE_PATH` 指向 CANN 安装目录（如 `/usr/local/Ascend/ascend-toolkit/latest`）

## 4. 编译命令

```bash
# 检查环境
bash scripts/env_check.sh

# 编译（默认 CPU 模拟环境）
bash build.sh

# 指定目标平台与构建类型
bash build.sh CPU Release
```

构建产物输出在 `build_out/<平台>/<构建类型>/` 目录下，包含 host 侧算子库 `libatanh.so` 与 kernel 侧 `libatanh_kernels.so`。

## 5. 验证方法

1. 生成测试数据（shape 默认 `4,3,2,2`，可自定义，如 `8,3,2,2`）：

   ```bash
   python3 scripts/gen_test_data.py 4,3,2,2 data
   ```

   生成 `data/input_x.bin`（float16 输入）与 `data/golden.bin`（numpy 计算的参考输出）。

2. 在目标环境（CPU 模拟器或真机）上加载算子库并运行 `atanh` 算子，将输出保存为 `data/result.bin`。

3. 比对算子输出与参考结果（相对误差阈值 1e-2，适配 float16 精度）：

   ```bash
   python3 scripts/verify_result.py data/result.bin data/golden.bin 4,3,2,2
   ```

   输出 `PASS` 表示验证通过。
