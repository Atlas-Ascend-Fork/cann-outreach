# atanh 算子（AscendC 框架）

## 1. 算子功能

`atanh` 反双曲正切算子，基于 AscendC 框架开发，对输入张量逐元素计算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 输入：1 个，`x`，float16，ND 格式，4 维 shape `[N4, N3, N2, N1]`
- 输出：1 个，`y`，float16，ND 格式，shape 与输入一致
- 计算说明：Kernel 侧将 half 转为 float 参与运算以保证精度，计算完成后再转回 half
- 取值要求：`x` 应位于 `(-1, 1)` 开区间内，否则结果发散（输出 inf/nan）

## 2. 目录结构

```
atanh/
├── op_host/               # Host 侧实现
│   ├── atanh.cpp          # 算子注册、shape/数据类型推导、tiling
│   └── atanh_tiling.h     # Tiling 数据结构定义
├── op_kernel/             # Kernel 侧实现
│   └── atanh.cpp          # AI Core 计算逻辑（双缓冲流水）
├── scripts/               # 辅助与验证脚本
│   ├── gen_data.py        # 生成测试输入数据
│   └── verify_result.py   # 与 numpy 参考结果比对
├── build.sh               # 构建入口
├── CMakeLists.txt         # 构建配置
└── README.md              # 本文件
```

## 3. 适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | 昇腾 AI 处理器（如 Atlas 300 / Ascend 910 系列） |
| CANN | 8.0 及以上（含 AscendC 算子开发能力与 ascendc_library CMake 支持） |
| 操作系统 | Linux（x86_64 / aarch64） |
| 依赖 | CMake >= 3.16，Python 3 + numpy（仅验证脚本需要） |

## 4. 编译命令

```bash
# 1) 设置 CANN 包路径（按实际安装路径修改）
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest

# 2) 构建
bash build.sh
```

构建产物位于 `build/` 目录（host 侧动态库及 kernel 侧 AI Core 代码）。

## 5. 验证方法

测试/验证脚本统一位于 `scripts/` 目录：

```bash
# 1) 进入 CANN 环境后，生成输入数据 input_x.bin（shape [4,3,2,1]，float16）
python3 scripts/gen_data.py ./data

# 2) 在推理/运行侧代码中加载编译产物，调用算子执行 atanh，
#    输入 input_x.bin，得到输出 output_y.bin（可参考 CANN 单算子调用接口）

# 3) 用参考实现校验结果
python3 scripts/verify_result.py data/input_x.bin output_y.bin
```

`verify_result.py` 以 `0.5 * ln((1+x)/(1-x))` 为参考，float16 精度下逐元素
比对，误差阈值 2e-2，全部通过则打印 `PASS`。

## 6. 注意事项

- 当前 tiling 使用单核（BlockDim=1）执行，支持任意元素总数（含非 8 倍数的尾块处理）
- 输入数据必须位于 `(-1, 1)` 区间内
- 交付目录不含任何 Git 元数据、缓存或编译产物
