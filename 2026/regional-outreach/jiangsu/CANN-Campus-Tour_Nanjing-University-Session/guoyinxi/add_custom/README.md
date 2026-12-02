# add_custom 算子工程

## 1. 算子功能

`add_custom` 是使用 Ascend C 编程语言实现的逐元素加法算子，对两个输入张量
`x`、`y` 执行逐元素加法，返回结果张量 `z`：

```
z = x + y
```

- Shape：2 维 `[N2, N1]`（实际实现按总元素数一维切分，任意 2 维 shape 均可）
- 数据类型：float16（half）
- 数据格式：ND

当前 tiling 实现固定使用 8 个 AI Core、每核分 8 片循环处理，
建议输入张量总元素数（N2 × N1）为 64 的整数倍。

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | 昇腾 AI 处理器（AICore 配置：ascend910b，可按需扩展其他型号） |
| 软件包 | CANN Toolkit（版本 ≥ 6.3，含 Ascend C 算子开发框架） |
| 操作系统 | Linux（Ubuntu 18.04/20.04 等）或 Windows（需已安装 CANN Toolkit） |
| 依赖工具 | CMake ≥ 3.16、GCC（支持 C++17）、Python 3 + NumPy（数据生成与校验） |

## 3. 工程结构

```
add_custom/
├── op_host/
│   ├── add_custom.cpp          # 算子原型注册、形状推导、tiling 实现
│   └── add_custom_tiling.h     # tiling 数据结构定义
├── op_kernel/
│   └── add_custom.cpp          # Ascend C Kernel 侧实现（双缓冲流水）
├── scripts/
│   ├── gen_data.py             # 测试数据与 golden 数据生成
│   ├── verify_result.py        # 输出与 golden 的精度校验
│   └── run_test.sh             # 测试流程串联脚本
├── build.sh                    # 构建入口
├── CMakeLists.txt              # 构建配置
└── README.md                   # 本文件
```

## 4. 编译命令

在工程根目录执行：

```bash
bash build.sh
```

或使用 CMake 直接构建（显式指定 CANN 软件包路径）：

```bash
mkdir -p build && cd build
cmake -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest ..
make -j
```

编译产物为 Host 侧动态库 `build/libadd_custom.so`；Kernel 侧
`op_kernel/add_custom.cpp` 在算子部署/编译阶段由 CANN（ccec）完成设备侧编译。

## 5. 验证方法

1. 生成测试数据（输入 x、y 及 numpy 计算的期望输出 golden_z.bin）：

   ```bash
   python3 scripts/gen_data.py 8,2048 scripts/data
   ```

2. 在 CANN 环境中执行算子（msopst 单算子用例、acl 单算子调用或框架下发均可），
   将实际输出保存为 `output_z.bin`，并拷贝至 `scripts/data/` 目录。

3. 精度校验：

   ```bash
   python3 scripts/verify_result.py scripts/data/output_z.bin scripts/data/golden_z.bin
   ```

   输出 `PASS: output matches golden ...` 表示结果正确；
   也可直接运行 `bash scripts/run_test.sh` 串联以上流程。

## 6. 说明

- 本工程为标准算子工程（Host 侧 + Kernel 侧），Kernel 采用双缓冲
  （BUFFER_NUM = 2）搬入/计算/搬出流水，提升访存效率。
- 如需扩展到其他算子型号，在 `op_host/add_custom.cpp` 中为对应
  SoC 名称追加 `AddConfig(...)` 即可。
