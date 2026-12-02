# InplaceRsqrt 算子（AscendC）

## 一、算子功能

`InplaceRsqrt` 是一个**原位（in-place）计算倒数平方根**的 AscendC 自定义算子：

- 对输入张量 `self` 的每个元素计算 `out = 1 / sqrt(x)`，并**直接覆盖输入张量 `self` 的原内存**（输入即输出，无需额外输出存储）。
- Kernel 侧使用 AscendC 高阶向量接口 `Rsqrt()` 批量向量化计算（等价于 `vrsqrt` 半精度向量指令），全程无标量循环；采用双缓冲（double buffer）流水。

| 项目 | 说明 |
|---|---|
| 算子名称 | InplaceRsqrt |
| 输入 | `self`：`LocalTensor<half>` / GM float16 |
| 输出 | `self`（原位覆盖输入内存） |
| Shape | 4 维，如 `[N4, N3, N2, N1]` |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 计算公式 | `out = 1 / sqrt(x)` |

## 二、适用环境

- 硬件：Atlas 训练/推理系列昇腾 NPU（如 Ascend 910 / 910B、310P 等 AI Core 支持 `vrsqrt` 指令的型号）
- 软件：CANN Toolkit 8.0 及以上版本（含 `kernel_operator.h`、`kernel_tiling/kernel_tiling.h`、`register/op_registry.h`）
- 操作系统：Linux（aarch64 / x86_64 均可）
- Python（仅验证脚本需要）：3.x + numpy

## 三、工程目录

```
InplaceRsqrt/
├── op_host/
│   ├── inplace_rsqrt.cpp          # Host 侧：InferShape / InferDataType / Tiling
│   └── inplace_rsqrt_tiling.h     # TilingData 结构体定义
├── op_kernel/
│   └── inplace_rsqrt.cpp          # Kernel 侧：向量化 Rsqrt 原位计算
├── scripts/
│   ├── gen_data.py                # 输入数据生成脚本
│   └── verify_result.py           # 输出校验脚本
├── build.sh                       # 构建入口
├── CMakeLists.txt                 # 构建配置（host 用 g++，kernel 用 bisheng）
└── README.md
```

## 四、编译命令

```bash
# 方式一：使用构建入口（自动探测 CANN 路径）
bash build.sh

# 方式二：显式指定 CANN 安装路径
bash build.sh /usr/local/Ascend/ascend-toolkit/latest

# 或使用 CMake 直接构建
mkdir -p build && cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
make -j
```

构建产物位于 `build/`：Host 侧动态库 `libinplace_rsqrt_host.so`、Kernel 侧目标文件、`op/` 打包目录。

## 五、验证方法

> 本题交付仅需生成工程文件，无需实际运行；以下步骤供上板后验证使用。

1. **生成输入数据**（float16 二进制）：

   ```bash
   python scripts/gen_data.py --shape 4 3 2 2 --output input_self.bin
   ```

2. **执行算子**：将本工程编译产物按标准自定义算子流程部署到 CANN（工程模式编译/单算子调用），将 `input_self.bin` 作为输入调用 `InplaceRsqrt`，把算子执行后（原位覆盖）的 `self` 内存另存为 `output_self.bin`。

3. **校验结果**：

   ```bash
   python scripts/verify_result.py --shape 4 3 2 2 \
       --input input_self.bin --output output_self.bin
   ```

   脚本会逐元素与金标 `1 / sqrt(x)` 比较（float16 精度下 rtol=1e-2、atol=1e-3），全部通过则打印 `PASS`，并确认原位覆盖后数据与金标一致。
