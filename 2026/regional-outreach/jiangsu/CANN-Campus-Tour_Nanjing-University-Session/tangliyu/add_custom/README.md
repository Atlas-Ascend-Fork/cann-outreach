# InplaceRsqrt 算子（AscendC）

## 一、算子功能

对输入张量进行**原位**计算：

```
y = 1 / sqrt(x)
```

计算结果直接覆盖写回输入张量 `self` 所在的全局内存，不分配新的输出缓冲。

| 属性 | 取值 |
| ---- | ---- |
| 算子名称 | InplaceRsqrt |
| 输入 | `LocalTensor<T> self`，Host 侧为 `GM_ADDR self`（T = half / float16） |
| 形状 | 4 维 `[N4, N3, N2, N1]`（tiling 阶段展平为总元素数） |
| 数据类型 | float16（half） |
| 数据格式 | ND |
| 输出 | 原位覆盖 `self`，无独立输出张量 |
| 向量指令 | `AscendC::Rsqrt` 高阶向量接口（底层映射为 `vrsqrt` 向量指令），全流程批量向量化，无标量循环 |

实现要点：

- **多核并行**：张量按 AI Core 数均匀切分（向上取整），每个 Core 处理连续的 `blockLength` 个元素，越界部分自动裁剪；
- **双缓冲流水**：`VECIN` / `VECOUT` 各 2 级缓冲，CopyIn → Compute（vrsqrt）→ CopyOut 重叠执行；
- **余数处理**：整 tile 主循环 + 尾部单独一次向量化处理，支持任意元素总数（无 32B 对齐约束）；
- **原位语义**：Kernel 侧输入输出使用同一 `GlobalTensor<half>`，拷回结果即覆盖原输入。

## 二、目录结构

```
InplaceRsqrt/
├── op_host/
│   ├── inplace_rsqrt_tiling.h   # Host/Kernel 共用的 tiling 数据结构
│   ├── inplace_rsqrt.cpp        # tiling 计算逻辑（GenerateTiling）
│   └── main.cpp                 # Host 侧执行入口（AscendCL Kernel Launch）
├── op_kernel/
│   └── inplace_rsqrt.cpp        # Kernel 侧实现（AscendC，多核+双缓冲+vrsqrt）
├── scripts/
│   ├── gen_data.py              # 生成测试输入与期望输出
│   └── verify_result.py         # 精度校验脚本
├── build.sh                     # 构建入口
├── CMakeLists.txt               # 构建配置（可选，与 build.sh 等价）
└── README.md
```

## 三、适用环境

- **硬件**：Atlas A2 训练系列产品（Ascend 910B 系列，默认 `ascend910b1`；910B2 等通过参数指定）；
- **软件**：CANN Toolkit 8.0 及以上（需包含 `ccec` 编译器、`ascendcl` 运行库、`kernel_tiling` 头文件）；
- **系统**：Linux（Ubuntu 18.04/20.04/22.04），已正确安装 NPU 驱动与固件；
- **Python**（仅验证脚本需要）：Python 3.8+ 与 numpy。

## 四、编译命令

1. 进入 CANN 环境并加载环境变量（按实际安装路径调整）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

2. 方式一（推荐）：直接使用构建脚本

```bash
./build.sh                # 默认 ascend910b1
./build.sh ascend910b2    # 指定其他芯片架构
```

3. 方式二：使用 CMake

```bash
mkdir -p build && cd build
cmake .. -DARCH=ascend910b1
make
```

产物：可执行文件 `build/bin/inplace_rsqrt`（已链接 Kernel 设备目标文件）。

## 五、验证方法

```bash
# 1. 生成测试数据（默认形状 [8,4,2,128]，可自定义：gen_data.py N4 N3 N2 N1）
python3 scripts/gen_data.py 8 4 2 128 .

# 2. 运行算子（Host 侧读入 input/input_x.bin，原位计算后写出 output/output_z.bin）
./build/bin/inplace_rsqrt input/input_x.bin output/output_z.bin

# 3. 精度校验（与 numpy 计算的 1/sqrt(x) 比较，rtol=1e-2）
python3 scripts/verify_result.py .
```

校验通过输出 `[verify] PASS`。

## 六、接口说明（Kernel 侧）

```cpp
// op_kernel/inplace_rsqrt.cpp
extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR tiling, GM_ADDR workspace);
```

- `self`：float16 输入/输出（原位覆盖），形状 `[N4, N3, N2, N1]`，ND 格式；
- `tiling`：指向 `InplaceRsqrtTilingData`（`totalLength` / `blockLength` / `tileLength`）；
- `workspace`：预留，当前实现未使用。

Tiling 计算入口：

```cpp
// op_host/inplace_rsqrt.cpp
extern "C" InplaceRsqrtTilingData GenerateTiling(int64_t totalLength, uint32_t coreNum);
```
