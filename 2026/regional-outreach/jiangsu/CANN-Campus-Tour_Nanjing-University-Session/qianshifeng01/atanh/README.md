# atanh 算子（AscendC）

## 1. 算子功能

`atanh` 算子对输入张量逐元素计算反双曲正切：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | atanh |
| 输入 | 1 个：`x`，float16 |
| 输出 | 1 个：`y`，float16，形状与输入相同 |
| Shape | 4 维 `[N4, N3, N2, N1]` |
| 数据格式 | ND |
| 数据类型 | float16（half） |
| 计算方式 | 逐元素，多 AI Core 并行 + tile 循环 + double buffer |

定义域说明：`|x| < 1`，测试数据生成脚本已保证取值在 `(-0.99, 0.99)` 内。

## 2. 工程结构

```
atanh/
├── op_host/
│   ├── atanh.cpp          # Host 侧：Shape/类型推导、Tiling 切分与算子注册
│   └── atanh_tiling.h     # Host/Kernel 共用的 TilingData 结构定义
├── op_kernel/
│   └── atanh.cpp          # Kernel 侧：AI Core 计算（CopyIn -> Atanh -> CopyOut）
├── scripts/
│   ├── gen_input_data.py  # 生成 float16 测试输入（默认 [4,8,8,8]）
│   └── verify_result.py   # 用 numpy arctanh 参考值做精度比对
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置（Host 动态库 + Kernel 编译）
└── README.md
```

## 3. 适用环境

- 硬件：Ascend 系列 AI 处理器（Ascend 910 / 310 系列及后续演进型号）
- 软件栈：CANN Toolkit（推荐 7.0 及以上，含 AscendC 编译工具链）
- 操作系统：Linux（aarch64 / x86_64）
- 依赖：CMake ≥ 3.16、Python 3.7+（验证脚本需 numpy）
- 环境变量：`ASCEND_CANN_PACKAGE_PATH` 指向 CANN Toolkit 安装目录，
  默认取 `/usr/local/Ascend/ascend-toolkit/latest`

## 4. 编译命令

```bash
cd atanh
bash build.sh
```

编译产物输出到 `dist/`（Host 动态库及 Kernel 目标文件）。
如需指定 Toolkit 路径：

```bash
export ASCEND_CANN_PACKAGE_PATH=/path/to/ascend-toolkit/latest
bash build.sh
```

## 5. 验证方法

1. 生成测试输入（4 维，float16，ND）：

   ```bash
   python3 scripts/gen_input_data.py --shape 4 8 8 8 --output input_x.npy
   ```

2. 运行算子：将编译得到的 atanh 算子以自定义算子方式加载
   （ACL 端到端推理，或 Kernel 直调工程），以 `input_x.npy` 为输入运行，
   将算子输出保存为 `output_y.npy`（float16，同 shape）。

3. 精度比对（以 numpy `arctanh` 为参考，默认容差 1e-2）：

   ```bash
   python3 scripts/verify_result.py --input input_x.npy --output output_y.npy --rtol 1e-2
   ```

   输出 `PASS` 表示算子结果通过验证；脚本同时打印最大绝对误差。

## 6. 实现要点

- **Host 侧**：`InferShape` 输出形状与输入一致；校验输入必须为 4 维；
  `TilingFunc` 按 AI Core 数均分数据，每 Core 处理长度与单次 tile 长度
  均向上对齐到 16 元素（32 字节），并下发 `AtanhTilingData`。
- **Kernel 侧**：`DataCopy` 搬入 → AscendC 高阶 API `Atanh` 计算 →
  `DataCopy` 搬出，配合 double buffer 隐藏搬运时延；数据量不足时自动
  收缩 tile 与循环次数，尾部 tile 按实际长度处理。
