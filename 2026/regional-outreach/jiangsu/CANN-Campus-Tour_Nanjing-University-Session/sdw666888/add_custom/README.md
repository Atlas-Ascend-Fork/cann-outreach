# add_custom 算子工程

## 一、算子功能

`add_custom` 是使用 **Ascend C** 编程语言实现的逐元素加法算子，对两个输入张量执行按元素相加：

```
z = x + y
```

| 项目 | 说明 |
| ---- | ---- |
| 算子名称 | add_custom |
| 数学公式 | z = x + y（逐元素加法） |
| 输入 | x：张量；y：张量 |
| 输出 | z：张量 |
| Shape | 2 维 `[N2, N1]` |
| 数据类型 | float16（half） |
| 数据格式 | ND |

实现说明：

- **Host 侧**（`op_host/`）：完成算子注册、InferShape 推导与 Tiling 切分（计算 `totalLength = N2 × N1` 与分片数 `tileNum`），并通过 tiling 结构下发给 Kernel。
- **Kernel 侧**（`op_kernel/`）：采用 `CopyIn → Compute → CopyOut` 三段流水线，配合双缓冲（`BUFFER_NUM = 2`）隐藏数据搬运时延；向量化 `Add` 指令完成逐元素加法。

## 二、适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas A2 / Atlas 300I Duo 等 Ascend 系列 AI 处理器（默认 SoC：Ascend910B1，可更换） |
| 操作系统 | Linux（Ubuntu 18.04/20.04/22.04、EulerOS 2.x 等） |
| CANN 软件包 | 8.0 及以上版本（含 `compiler/ccec`、`include`、`lib64`） |
| 依赖工具 | CMake ≥ 3.16、GCC（支持 C++17）、Python 3.x（仅验证脚本需要，另需 NumPy） |

> 本工程按标准 Linux + CANN 环境组织；若在 Windows 环境查看代码，无需编译。

## 三、工程目录

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # Host 侧：算子注册、InferShape、Tiling 实现
│   └── add_custom_tiling.h     # TilingData 结构定义
├── op_kernel/
│   └── add_custom.cpp          # Kernel 侧：Ascend C 核函数实现
├── scripts/
│   ├── gen_data.py             # 生成测试数据（x.npy、y.npy、z_ref.npy）
│   └── verify_result.py        # 对比算子输出与参考结果
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文件
```

## 四、编译命令

```bash
# 1. 进入工程目录
cd add_custom

# 2. 赋予构建脚本执行权限
chmod +x build.sh

# 3. 编译（可选指定 SoC 型号）
./build.sh                      # 默认 Ascend910B1
# 或
SOC_VERSION=Ascend910 ./build.sh

# 4. 产物位于 build/output/：
#    libadd_custom.so   —— Host 侧 tiling 动态库
#    add_custom.o       —— Kernel 侧核函数目标文件
```

如 CANN 工具包不在默认路径 `/usr/local/Ascend/ascend-toolkit/latest`，请先设置：

```bash
export ASCEND_HOME_PATH=/path/to/ascend-toolkit/latest
```

## 五、验证方法

### 1. 生成测试数据

```bash
cd scripts
python3 gen_data.py --shape 8 16 --outdir ./data
```

生成 `data/x.npy`、`data/y.npy` 与参考结果 `data/z_ref.npy`（float16，shape `[8, 16]`）。

### 2. 运行算子

在已集成算子的运行环境中（如基于 acl 的推理/单算子调用程序），加载 `build/output/libadd_custom.so` 与 `add_custom.o`，输入上一步的 `x.npy`、`y.npy`，执行算子并将输出保存为 `z_out.npy`。

### 3. 校验结果

```bash
cd scripts
python3 verify_result.py --output ./data/z_out.npy --reference ./data/z_ref.npy
```

输出 `[PASS]` 表示算子输出与参考结果 `z = x + y` 在 float16 精度范围内一致（默认相对误差阈值 1e-3）；`[FAIL]` 表示存在超差元素，需检查 tiling 参数与 Kernel 数据搬运逻辑。
