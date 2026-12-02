# add_custom 算子

## 一、算子功能

`add_custom` 使用 Ascend C 编程语言实现，对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`，数学公式为：

```
z = x + y
```

| 项目 | 说明 |
| --- | --- |
| 算子名称 | add_custom |
| 输入 | x, y |
| 输出 | z |
| Shape | 2 维，如 `[N2, N1]`，x/y/z 形状一致 |
| 数据类型 | float16 (half) |
| 数据格式 | ND |

实现要点：
- Host 侧 tiling 将全部元素均分到多个 AI Core，Kernel 侧按 tile（每 tile 2048 个元素）流水处理，采用双缓冲（double buffering）提升访存效率。

## 二、适用环境

- 硬件：Atlas 系列 AI 服务器（如 Ascend910B、Ascend310B 等）
- 软件：CANN Toolkit（Ascend C 开发套件），建议 7.0 及以上版本
- 操作系统：Linux（aarch64 / x86_64 均可）

环境变量（按实际安装路径调整）：

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export PATH=$ASCEND_HOME_PATH/bin:$PATH
export PYTHONPATH=$ASCEND_HOME_PATH/python/site-packages:$PYTHONPATH
```

## 三、目录结构

```
add_custom/
├── op_host/                 # Host 侧实现
│   ├── add_custom.cpp       # 算子注册（输入/输出/属性定义）
│   ├── add_custom_tiling.cpp# tiling 实现（分核、写 tiling 数据）
│   └── add_custom_tiling.h  # tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp       # Kernel 侧实现（Ascend C）
├── scripts/
│   ├── verify.sh            # 验证入口脚本
│   └── test_add_custom.py   # numpy 基线对比测试
├── build.sh                 # 构建入口
├── CMakeLists.txt           # 构建配置
└── README.md
```

## 四、编译命令

在工程根目录执行：

```bash
./build.sh Ascend910B1     # 参数为 SoC 版本，可选 Ascend310B1 等
```

或使用环境变量指定 SoC：

```bash
export ASCEND_SOC_VERSION=Ascend910B1
./build.sh
```

编译产物输出到 `build/` 目录，包含 Host 侧算子库 `libcust_opframework.so`、`libcust_optiling.so` 与 Kernel 侧设备二进制。

## 五、验证方法

1. 构建完成后，在 Ascend 设备环境上部署算子库：

```bash
export ASCEND_CUSTOM_OPS_PATH=$(pwd)/build/custom_opp
```

2. 运行验证脚本（脚本位于 `scripts/`）：

```bash
chmod +x scripts/verify.sh
./scripts/verify.sh Ascend910B1
```

或单独运行 Python 测试（无设备环境时仅输出 numpy 基线结果）：

```bash
python3 scripts/test_add_custom.py --soc Ascend910B1 --n2 4 --n1 1024
```

3. 判定标准：设备上算子输出 `z` 与 numpy 基线 `x + y` 逐元素一致（float16 精度容差内）即为通过。
