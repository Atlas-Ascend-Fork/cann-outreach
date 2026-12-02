# add_custom 算子工程

## 一、算子功能

`add_custom` 是一个基于 Ascend C 编程语言实现的逐元素加法算子，对两个输入张量 `x`、`y` 执行逐元素相加，返回结果张量 `z`：

```
z = x + y
```

- **Shape**：2 维 `[N2, N1]`，且 `x`、`y` 同形，输出与输入同形
- **数据类型**：float16（half）
- **数据格式**：ND
- **实现方式**：Host 侧完成 shape 推导与 tiling 切分（总元素数 `totalLength` 与单次搬运/计算长度 `tileLength`）；Kernel 侧以 CopyIn → Compute → CopyOut 流水方式分块完成加法

## 二、适用环境

| 项目 | 要求 |
|------|------|
| 硬件 | Atlas 200/300/500 推理产品、Atlas 训练产品等支持 Ascend C 算子的昇腾 AI 处理器 |
| CANN | CANN Toolkit 7.0 及以上版本（含 `ascend-toolkit` 环境） |
| 操作系统 | Linux（aarch64 / x86_64） |
| 依赖 | CMake >= 3.16、Python 3.7+（脚本）、GCC 支持 C++14 |

## 三、目录结构

```
add_custom/
├── op_host/                  # Host 侧实现
│   ├── add_custom.cpp        # 算子注册、shape 推导、tiling 实现
│   └── add_custom_tiling.h   # Tiling 数据结构定义
├── op_kernel/                # Kernel 侧实现
│   └── add_custom.cpp        # AI Core 核函数（CopyIn/Compute/CopyOut）
├── scripts/                  # 辅助与验证脚本
│   ├── gen_data.py           # 生成 float16 测试数据 x.bin / y.bin
│   └── verify_result.py      # 比对算子输出与参考结果 z = x + y
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 四、编译命令

```bash
# 1. 进入工程目录
cd add_custom

# 2. 执行构建（默认输出到 ./build_out，也可指定输出目录）
bash build.sh
# 或
bash build.sh /path/to/build_out
```

构建前请确认已安装 CANN Toolkit；`build.sh` 会自动 source `~/Ascend/ascend-toolkit/set_env.sh`。如安装路径版本目录非 `latest`，请设置环境变量：

```bash
export ASCEND_CANN_VERSION=8.0.RC1   # 按实际版本修改
```

## 五、验证方法

以 Python 验证流程为例（需要可用的昇腾运行环境）：

```bash
# 1. 生成测试数据（shape 默认 [8, 8192]，float16）
python3 scripts/gen_data.py --n2 8 --n1 8192 --out ./output/result

# 2. 编译执行工程（aocl / aicpu 执行工程或自行编写 main 调用 add_custom 核函数，
#    读取 x.bin / y.bin 运行算子，将输出写入 z.bin）

# 3. 校验结果（z 与参考值 x + y 的相对误差）
python3 scripts/verify_result.py --data_dir ./output/result
```

输出 `[PASS] add_custom result matches reference (z = x + y)` 即表示验证通过；否则输出 `[FAIL]` 与最大相对误差，便于定位问题。

## 六、核心接口说明

- **Host 侧**：`AddCustomTilingFunc` 完成 tiling 计算（`totalLength`、`tileLength`），`AddCustomInferShapeFunc` 校验 `x`/`y` 同形并推导输出 shape
- **Kernel 侧**：核函数 `add_custom` 按 `tileLength` 分块，从 Global Memory 搬入 `x`、`y` 到 UB，使用 `AscendC::Add` 完成向量加法后写回 Global Memory
