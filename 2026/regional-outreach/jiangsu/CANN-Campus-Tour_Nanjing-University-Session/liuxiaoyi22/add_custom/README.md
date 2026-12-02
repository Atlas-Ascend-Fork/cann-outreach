# add_custom 算子

基于 Ascend C 编程语言实现的逐元素加法自定义算子。

## 算子功能

对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式：

```
z = x + y
```

| 属性 | 说明 |
| --- | --- |
| 算子名称 | add_custom |
| 输入 | x、y |
| 输出 | z |
| Shape | 2 维，如 [N2, N1]，x、y、z 同形 |
| 数据类型 | float16 |
| 数据格式 | ND |

## 目录结构

```
add_custom/
├── op_host/                      # Host 侧实现
│   ├── add_custom.cpp            # 算子原型注册、shape 推导
│   ├── add_custom_tiling.cpp     # tiling 实现
│   └── add_custom_tiling.h       # tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp            # Kernel 侧实现
├── scripts/
│   ├── gen_data.py               # 生成测试数据
│   └── verify_result.py          # 对比算子输出与期望结果
├── build.sh                      # 构建入口
├── CMakeLists.txt                # Host 侧构建配置
└── README.md
```

## 适用环境

- 硬件：Atlas 系列昇腾 AI 处理器（如 Atlas 300T A2、Atlas 800I A2 等 Ascend910B 系列）
- 软件：CANN Toolkit 8.0 及以上版本
- 操作系统：Linux（编译与运行环境），依赖 Python 3.x + numpy（脚本）
- 已配置环境变量 `ASCEND_HOME_PATH`，或 CANN 安装于默认路径 `/usr/local/Ascend/ascend-toolkit/latest`

## 编译命令

在工程根目录执行：

```bash
bash build.sh Ascend910B   # 具体芯片型号按实际环境替换，如 Ascend310B / Ascend910A 等
```

构建产物输出到 `build_out/` 目录：
- `build_out/kernels/add_custom.o`：Kernel 侧目标文件
- `build_out/host/libadd_custom.so`：Host 侧算子库

## 验证方法

1. 生成测试数据（在任意数据目录下执行，生成的 x.bin / y.bin / golden.bin 在当前目录）：

   ```bash
   python3 scripts/gen_data.py
   ```

2. 使用 AscendCL 单算子调用接口（aclmdl / aoe 或 `acl.op.execute`）加载算子，输入 x.bin、y.bin，执行后得到输出 z.bin。

3. 对比算子输出与期望结果：

   ```bash
   python3 scripts/verify_result.py z.bin golden.bin
   ```

   输出 `测试通过` 即验证成功；脚本默认校验 [16, 32] 的 float16 数据，与 `gen_data.py` 生成的规模一致。
