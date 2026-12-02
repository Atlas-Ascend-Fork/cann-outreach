# add_custom 算子（Ascend C）

## 一、算子功能

`add_custom` 对两个输入张量 `x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- **算子名称**：add_custom
- **输入**：`x`（float16，ND）、`y`（float16，ND）
- **输出**：`z`（float16，ND）
- **Shape**：2 维 `[N2, N1]`，x、y 形状必须相同
- **数据格式**：ND
- **计算精度**：float16（half）

实现说明：
- **Kernel 侧**（`op_kernel/add_custom.cpp`）：采用双缓冲（double buffering）流水，`CopyIn -> Compute -> CopyOut` 三级流水，使用 `AscendC::Add` 高阶接口完成向量加法。
- **Host 侧**（`op_host/add_custom.cpp`）：完成算子原型注册、shape 推导与 tiling 计算（按核数切分数据、按 32B 对齐），tiling 结构定义在 `op_host/add_tiling.h`，由 Host/Kernel 共享。

## 二、适用环境

- **硬件**：Atlas A2 训练系列产品 / Atlas 800I A2 等搭载昇腾 AI Core 的设备
- **软件**：
  - CANN Toolkit 8.0 及以上版本
  - Python 3.7+（用于运行 `scripts/` 下的数据生成与验证脚本）
  - CMake 3.13+、GCC（支持 C++17）
- **操作系统**：Linux（aarch64 / x86_64 均可，需能访问 NPU 设备）

## 三、工程目录

```
add_custom/
├── op_host/
│   ├── add_custom.cpp        # Host 侧：算子注册、shape 推导、tiling
│   └── add_tiling.h          # Host/Kernel 共享的 tiling 结构
├── op_kernel/
│   └── add_custom.cpp        # Kernel 侧：Ascend C 核函数实现
├── scripts/
│   ├── gen_data.py           # 生成测试输入数据 x.bin / y.bin 与 golden.npy
│   ├── verify_result.py      # 对比算子输出与参考结果
│   └── run_add_custom.py     # 一键验证脚本
├── build.sh                  # 构建入口
├── CMakeLists.txt            # 构建配置
└── README.md
```

## 四、编译命令

```bash
# 方式一：使用 build.sh（自动探测 CANN 路径，或手动传入）
./build.sh
./build.sh /usr/local/Ascend/ascend-toolkit/latest

# 方式二：手动 cmake
cmake -B build -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest -S .
cmake --build build -j8
```

编译产物输出在 `build/` 目录。

## 五、验证方法

```bash
# 1. 进入脚本目录
cd scripts

# 2. 一键验证（生成数据 -> 运行算子 -> 对比结果）
python3 run_add_custom.py            # 默认 shape [8, 2048]
python3 run_add_custom.py 4 4096     # 自定义 shape [N2, N1]

# 3. 分步执行
python3 gen_data.py 8 2048 .         # 生成 x.bin / y.bin / golden.npy
../build/add_custom x.bin y.bin z.bin 8 2048   # 运行算子
python3 verify_result.py z.bin golden.npy 8 2048
# 输出 "verify PASS: z == x + y" 表示验证通过
```

> 注意：运行验证需要已部署 CANN 的昇腾 NPU 环境，并先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` 加载环境变量。
