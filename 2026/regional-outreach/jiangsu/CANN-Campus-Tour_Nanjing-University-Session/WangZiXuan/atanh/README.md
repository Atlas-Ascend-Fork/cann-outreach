# atanh 算子（AscendC 自定义算子工程）

## 1. 算子功能

`atanh` 为反双曲正切算子，对输入张量逐元素计算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 输入：`x`，float16，4 维 Shape `[N4, N3, N2, N1]`，数据格式 ND
- 输出：`y`，float16，与输入同 Shape、同格式
- 定义域：要求 `|x| < 1`
- 实现说明：Kernel 侧将 float16 输入转为 float32 参与计算（保证半精度下的数值精度），计算完成后再转回 float16 输出；多核并行 + 核内双缓冲流水，尾块使用 `DataCopyPad` 处理非对齐长度。

## 2. 目录结构

```
atanh/
├── op_host/
│   ├── atanh_tiling.h      # Tiling 数据结构定义
│   └── atanh.cpp           # Host 侧：算子注册 + Tiling 计算
├── op_kernel/
│   └── atanh.cpp           # Kernel 侧：atanh 计算实现
├── scripts/
│   ├── gen_data.py         # 测试数据生成脚本（输入 + numpy golden）
│   └── verify_result.py    # 结果比对验证脚本
├── build.sh                # 构建入口
├── CMakeLists.txt          # 构建配置
└── README.md
```

## 3. 适用环境

- 硬件：昇腾 AI 处理器（默认 `Ascend910B1`，可通过参数指定 `Ascend310P3` 等）
- 软件：CANN Toolkit（7.0 及以上，含 AscendC 开发框架），已配置 `ASCEND_CANN_PACKAGE_PATH` 或使用默认安装路径 `/usr/local/Ascend/ascend-toolkit/latest`
- 系统：Linux，已安装 CMake（>= 3.5.1）、GCC（支持 C++14）、Python 3（含 numpy，仅验证脚本使用）

## 4. 编译方法

```bash
# 使用默认 SoC 型号 Ascend910B1
bash build.sh

# 或指定 SoC 型号
bash build.sh Ascend310P3

# 或指定 CANN 安装路径
ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest bash build.sh
```

构建完成后产物位于 `build/` 目录（Host 侧动态库与 Kernel 侧目标文件）。

## 5. 验证方法

测试脚本统一位于 `scripts/` 目录：

1. **生成测试数据**（float16 输入 `input_x.bin` 与 numpy 计算的期望输出 `golden_y.bin`）：

   ```bash
   python3 scripts/gen_data.py 4 8 8 8 ./data
   ```

   可自定义 4 维 Shape，如 `python3 scripts/gen_data.py 2 16 16 16 ./data`。

2. **运行算子**：在昇腾环境下将 `input_x.bin` 作为算子输入执行 atanh 算子，得到实际输出 `output_y.bin`（可通过算子开发平台的样例工程 / ACL 单算子调用方式加载运行）。

3. **结果比对**：

   ```bash
   python3 scripts/verify_result.py ./data/golden_y.bin ./data/output_y.bin
   ```

   默认相对容差 `rtol=1e-2`、绝对容差 `atol=1e-2`（适配 float16 精度），全部元素通过则输出 `PASS`，退出码为 0。

## 6. 实现要点

| 项目 | 说明 |
| ---- | ---- |
| Tiling 策略 | 总元素数按最多 32 核切分，每核 chunk 按 16 元素（32B）对齐 |
| 核内流水 | `VECIN`/`VECOUT` 双队列双缓冲（BUFFER_NUM=2） |
| 尾块处理 | `DataCopyPad` 按 bytes 搬运，支持任意长度 |
| 精度方案 | half -> float32 计算 -> half，满足 float16 输出精度要求 |
