# atanh 自定义算子（AscendC）

## 1. 算子功能

`atanh` 反双曲正切算子，对输入张量逐元素计算：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- **输入**：1 个，`x`，float16，4 维 Shape `[N4, N3, N2, N1]`，数据格式 ND
- **输出**：1 个，`y`，float16，与输入同 Shape、同格式
- **约束**：输入元素需满足 `|x| < 1`；Kernel 内部将数据提升到 float32 计算以保证精度，`|x| >= 1` 时结果无定义

## 2. 工程结构

```
atanh/
├── op_host/            # Host 侧实现
│   ├── atanh.cpp       # 算子注册、shape/dtype 推导、tiling 计算
│   └── atanh_tiling.h  # Tiling 数据结构定义
├── op_kernel/          # Kernel 侧实现
│   └── atanh.cpp       # AI Core kernel（double buffer，float32 提升计算）
├── scripts/            # 辅助与验证脚本
│   ├── gen_data.py     # 生成输入测试数据
│   └── verify_result.py# 结果与 numpy 参考值比对
├── build.sh            # 构建入口
├── CMakeLists.txt      # 构建配置
└── README.md
```

## 3. 适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | 昇腾 Atlas 系列 AI 处理器（Ascend 910/310 系列） |
| CANN | 7.0 及以上版本（含 AscendC 编译驱动） |
| OS | Linux（Ubuntu 18.04/20.04/22.04、EulerOS 等） |
| 依赖 | Python 3.7+（验证脚本需 numpy）、CMake 3.16+ |

## 4. 编译命令

先配置 CANN 环境变量（路径按实际安装位置调整）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

执行构建：

```bash
cd atanh
bash build.sh            # 默认输出到 ./build
# 或指定输出目录
bash build.sh /path/to/output
```

构建产物：Host 侧算子库 `libatanh.so` 与 Kernel 侧编译对象（位于 build 目录）。

## 5. 验证方法

### 5.1 生成测试数据

```bash
cd atanh
python3 scripts/gen_data.py 4096 ./data
# 生成 data/input_x.bin（4096 个 float16 随机数，范围 (-0.99, 0.99)）
```

### 5.2 运行算子（可选）

将算子集成到 ACL 执行流程或算子测试框架中执行，命令形如：

```bash
# 以算子单测框架运行为例（需按所在环境配置）
# 输入: data/input_x.bin  输出: data/output_y.bin
```

### 5.3 结果比对

```bash
python3 scripts/verify_result.py ./data/output_y.bin ./data/input_x.bin 1e-3
```

输出 `[PASS]` 表示算子结果与 numpy 参考值（`0.5 * ln((1+x)/(1-x))`）逐元素误差满足阈值。

## 6. 注意事项

- 输入数据必须满足 `|x| < 1`，否则计算结果无定义。
- tiling 中每个 tile 最多处理 32768 个元素，Host 与 Kernel 两侧保持一致。
- 本工程目录不应包含任何 Git 元数据、缓存或编译产物；构建产物统一放在 build 输出目录。
