# atanh 算子（Ascend C 自定义算子）

## 1. 算子功能

`atanh` 算子对输入张量执行**逐元素反双曲正切**运算，数学公式为：

```
y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
```

- 输入：1 个张量 `x`，数据类型 `float16`，Shape 为 4 维 `[N4, N3, N2, N1]`，数据格式 `ND`，取值范围 `(-1, 1)`
- 输出：1 个张量 `y`，数据类型 `float16`，Shape 与格式与输入相同

## 2. 工程结构

```
atanh/
├── build.sh                 # 构建入口脚本
├── CMakeLists.txt           # 根构建配置（调度 op_host / op_kernel）
├── README.md
├── op_host/                 # Host 侧实现
│   ├── CMakeLists.txt
│   ├── atanh.proto          # 算子 proto 定义
│   ├── atanh.h              # 算子定义（InferShape/InferDataType 声明）
│   ├── atanh.cpp            # 算子实现与注册
│   ├── atanh_tiling.h       # Host/Kernel 共享 tiling 数据结构
│   └── atanh_tiling.cpp     # tiling 计算（按 AICore 数切分）
├── op_kernel/               # Kernel 侧实现
│   ├── CMakeLists.txt       # 使用 ccec 编译 Ascend C Kernel
│   └── atanh.cc             # Ascend C Kernel（逐向量块 Atanh 计算）
└── scripts/
    ├── test_atanh.py        # NPU 功能验证脚本（torch/torch_npu）
    └── verify.sh            # 端到端验证（构建 + 测试）
```

## 3. 适用环境

| 项目 | 要求 |
| --- | --- |
| 硬件 | Atlas A2 / Atlas 300I Duo 等 Ascend 系列（默认 `ascend910b`，可在 op_kernel/CMakeLists.txt 修改 `KERNEL_ARCH`） |
| CANN 版本 | 8.0 及以上（含 Ascend C / ccec 工具链） |
| 操作系统 | Linux（aarch64 / x86_64） |
| 依赖 | CMake >= 3.13、GCC（C++17）；验证脚本依赖 torch 与配套 torch_npu |

## 4. 编译命令

```bash
# 1) 进入工程根目录
cd atanh

# 2) 设置 CANN 环境变量（路径按实际安装位置调整）
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_HOME_PATH}/set_env.sh

# 3) 构建并生成算子包
./build.sh

# 清理构建产物
./build.sh clean
```

构建成功后，算子包输出至 `build/packages/atanh/`：

```
build/packages/atanh/
├── op_host/libatanh_host.so
├── op_kernel/atanh.kernel
└── atanh.proto
```

## 5. 验证方法

### 方式一：一键端到端验证（推荐）

```bash
bash scripts/verify.sh
```

脚本自动执行 `build.sh` 构建，随后运行 `scripts/test_atanh.py` 进行功能验证。

### 方式二：单独运行功能验证

```bash
python3 scripts/test_atanh.py                      # 默认 shape 4,3,8,32
python3 scripts/test_atanh.py --shape 2,3,8,64     # 自定义 4D shape
```

脚本会在 NPU 上调用自定义算子 `atanh`，与 numpy 的 `np.arctanh` 参考结果逐元素比对（`rtol=1e-2, atol=1e-2`），并覆盖非 32 倍数的边界 shape。全部用例通过时输出 `[OK] atanh 全部用例验证通过`。

> 前提：算子包已构建并安装到 CANN 自定义算子目录，且已 `export ASCEND_HOME_PATH` 后重新启动 Python 进程。

## 6. 实现说明

- **Host 侧**：`atanh.cpp` 校验 4 维输入并推断输出 shape/dtype；`atanh_tiling.cpp` 依据元素总数 `N4*N3*N2*N1` 与设备 AICore 数量计算每核处理元素数（向上取整），通过 tiling 结构传递给 Kernel。
- **Kernel 侧**：`atanh.cc` 按 `GetBlockIdx()` 划分各核数据区间，以 32 个 half 为一个向量块循环执行 `GM -> UB -> Atanh 向量计算 -> GM`，并处理末尾不足一块的余数元素。
