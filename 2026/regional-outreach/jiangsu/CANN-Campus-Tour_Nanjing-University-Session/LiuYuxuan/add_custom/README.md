# add_custom 算子工程

## 一、算子功能

`add_custom` 使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，输出结果张量 `z`：

```
z = x + y
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom（注册名 AddCustom） |
| 数学公式 | z = x + y（逐元素加法） |
| Shape | 2 维，如 [N2, N1]，x/y/z 同形 |
| 数据类型 | float16（half） |
| 数据格式 | ND |

## 二、适用环境

- 硬件：昇腾 AI 处理器（Ascend 310 / 310P / 910 系列）
- 软件包：CANN Toolkit 或 AoE/Ascend-cANN 开发套件（需包含 Ascend C 编译工具链 `bisheng`/`ccec`）
- 操作系统：Linux（aarch64 或 x86_64）
- Python 3.7+（仅测试/验证脚本需要，依赖 `numpy`；运行脚本需安装 `acl`，即 CANN 自带的 Python 接口）

## 三、工程结构

```
add_custom/
├── op_host/              # Host 侧实现
│   ├── add_custom.cpp    #   shape 推导、tiling 计算、算子注册
│   └── add_custom_tiling.h # tiling 数据结构（Host/Kernel 共用）
├── op_kernel/            # Kernel 侧实现
│   └── add_custom.cpp    #   Ascend C 核函数：双缓冲流水 z = x + y
├── scripts/              # 辅助与测试脚本
│   ├── gen_data.py       #   生成输入 x/y 与期望结果 golden
│   ├── run_add_custom.py #   通过 AscendCL 加载并执行算子
│   └── verify_result.py  #   对比 z 与 golden，输出校验结论
├── build.sh              # 构建入口
├── CMakeLists.txt        # 构建配置
└── README.md             # 本文件
```

## 四、编译命令

在 Linux 环境下，进入工程根目录执行：

```bash
bash build.sh /usr/local/Ascend   # 参数为 CANN 软件包安装路径，默认 /usr/local/Ascend
```

构建产物输出至 `build_out/` 目录。

> 说明：本工程在交付时只包含源码与脚本，不含任何编译产物；Windows 环境下仅查看/编辑代码，实际编译与运行需在装有 CANN 的 Linux 环境进行。

## 五、验证方法

按顺序在 Linux 环境执行（脚本均在 `scripts/` 下，无需另建 test 目录）：

1. **生成测试数据**
   ```bash
   python3 scripts/gen_data.py
   ```
   随机生成 float16 输入 `x.bin`、`y.bin` 及期望结果 `golden.bin`，存于 `data/` 目录。

2. **编译并运 行算子**（先执行 `bash build.sh`，再运行）
   ```bash
   python3 scripts/run_add_custom.py build_out/add_custom.om
   ```
   通过 AscendCL 加载离线模型，执行算子并将输出写入 `data/z.bin`。

3. **校验结果**
   ```bash
   python3 scripts/verify_result.py
   ```
   比较 `z.bin` 与 `golden.bin`（容差 rtol=1e-3, atol=1e-3），输出"验证通过"即算子功能正确。

## 六、注意事项

- 输入 Shape 默认为 `(2, 8)`，可在 `scripts/gen_data.py` 与 `scripts/run_add_custom.py` 中同步修改 `SHAPE` 常量。
- Kernel 侧按 block 维度切分数据并使用双缓冲（BUFFER_NUM=2），提升流水并行效率。
- 工程不含任何 Git 元数据、缓存或编译产物，可整目录复制交付。
