# Relu 算子（AscendC 自定义算子）

基于 AscendC 框架开发的 Relu 激活函数算子，对输入张量逐元素执行 `y = max(x, 0)`。

## 算子功能

- 算子名称：`Relu`
- 计算逻辑：`y = max(x, 0)`，负数截断为 0，正数保持不变
- 输入：1 个，`x`，float16，4 维 Shape `[N4, N3, N2, N1]`，ND 格式
- 输出：1 个，`y`，float16，与输入同 Shape、同数据类型，ND 格式

## 目录结构

```
Relu/
├── op_host/              # Host 侧：算子注册、Shape/DataType 推导、Tiling
│   ├── relu.cpp          #   算子注册（IMPL_OP）与 TilingFunc
│   └── relu_tiling.h     #   Tiling 数据结构（Host/Kernel 共用）
├── op_kernel/            # Kernel 侧：AI Core 上的执行代码
│   └── relu.cpp          #   双缓冲流水实现（CopyIn -> Compute -> CopyOut）
├── scripts/              # 辅助与验证脚本
│   ├── gen_data.py       #   生成随机输入 x 与期望输出 golden
│   └── verify_result.py  #   对比实际输出与 golden
├── build.sh              # 构建入口
├── CMakeLists.txt        # 构建配置
└── README.md
```

## 适用环境

- 硬件：昇腾 AI 处理器（如 Atlas 300 / 910 系列，AI Core 支持 float16 向量运算）
- 软件：CANN Toolkit（含 AscendC 算子开发框架，建议 7.0 及以上）
- 依赖：CMake >= 3.5.1，GCC（支持 C++14），Python 3 + numpy（仅验证脚本需要）

## 编译方法

在工程根目录执行：

```bash
bash build.sh
```

如 CANN Toolkit 不在默认路径，可显式指定：

```bash
bash build.sh -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
```

构建产物输出到 `build_out/`（Host 侧共享库 `relu_host` 与 Kernel 侧目标 `relu_kernel`）。

## 验证方法

1. 生成测试数据（默认形状 [4, 32, 64, 128]，可用 `--shape N4 N3 N2 N1` 自定义）：

   ```bash
   python3 scripts/gen_data.py --shape 4 32 64 128 --out-dir scripts/data
   ```

2. 部署算子后运行实际推理，得到输出（例如 `output_y.bin`）。部署方式可选用
   CANN 的自定义算子加载（`ascendctool` / acl 推理工程）或 `msopst` 单测框架。

3. 对比实际输出与期望结果：

   ```bash
   python3 scripts/verify_result.py --actual output_y.bin --golden scripts/data/golden_y.bin
   ```

   输出 `PASS` 表示结果一致；`FAIL` 会给出首个不一致的下标与最大绝对误差。

## 实现说明

- Tiling：按数据总量将元素均分到多个 AI Core（每核至少 4096 个元素，最多 8 核），
  Kernel 内再按 `tileLength = 4096` 分片循环处理，尾部数据自动处理，无需 Shape 整除假设。
- 流水：`CopyIn -> Compute -> CopyOut` 使用深度为 2 的双缓冲队列，隐藏 GM 搬运时延。
- 对齐：尾部拷贝按 32B（16 个 half）向上取整搬运，`Maxs` 向量指令仅计算实际元素数。
