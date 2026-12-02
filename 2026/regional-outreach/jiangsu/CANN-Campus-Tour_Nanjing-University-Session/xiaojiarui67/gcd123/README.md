# Gcd123 算子（AscendC）

## 1. 算子功能

`gcd123` 是基于 AscendC 框架开发的最大公约数（Greatest Common Divisor, GCD）逐元素计算算子：

- 对输入 `self` 与 `other` 逐元素求最大公约数，结果写入输出 `out`；
- 输入 `self`、`other` 的 Shape 需满足 **Broadcast（广播）关系**，输出 `out` 的 Shape 与二者 **Broadcast 后的 Shape** 一致；
- Shape 形状固定为 **4 维** `[N4, N3, N2, N1]`；
- float16 输入值向 0 截断取绝对值后，按欧几里得法计算整数 GCD，结果以 float16 写回（例如 `gcd(12.0, 18.0) = 6.0`）。

### 接口定义

| 参数 | 类型 | Shape | 数据类型 | 数据格式 |
| ---- | ---- | ---- | ---- | ---- |
| self（输入） | Tensor | `[N4, N3, N2, N1]`，与 other 满足 Broadcast 关系 | float16 | ND |
| other（输入） | Tensor | `[N4, N3, N2, N1]`，与 self 满足 Broadcast 关系 | float16 | ND |
| out（输出） | Tensor | Broadcast 后的 Shape | float16 | ND |

## 2. 适用环境

| 项目 | 要求 |
| ---- | ---- |
| 硬件 | Atlas A2 系列产品（Ascend 910B 等 AI 处理器） |
| CANN 软件包 | CANN 8.0 及以上版本（含 ASC CMake modules：`npu_op_*` 系列接口） |
| 操作系统 | Linux（aarch64 / x86_64 均可） |
| 依赖工具 | CMake >= 3.19、GCC、Python 3（验证脚本需 numpy） |

> 若使用其他处理器型号（如 `ascend910_93`），需同步修改 `op_host/gcd123.cpp` 中 `AICore().AddConfig(...)` 与 `CMakeLists.txt` 中的 `ASCEND_SOC_SERIES`。

## 3. 工程结构

```
gcd123
├── op_host                      # Host 侧实现
│   ├── gcd123.cpp               # 算子原型注册、InferShape、Tiling 实现
│   └── CMakeLists.txt
├── op_kernel                    # Kernel 侧实现
│   ├── gcd123.cpp               # 核函数实现（Broadcast 索引还原 + 欧几里得 GCD）
│   ├── gcd123_tiling.h          # Host/Kernel 共用 Tiling 数据结构
│   └── CMakeLists.txt
├── scripts
│   └── verify_gcd123.py         # 测试数据生成与结果比对脚本
├── build.sh                     # 构建入口脚本
├── CMakeLists.txt               # 工程构建配置
└── README.md
```

## 4. 编译命令

在 Linux + CANN 环境中，进入工程根目录执行：

```bash
# 方式一：使用构建入口脚本（默认 ascend910b）
./build.sh

# 方式二：指定 SoC 型号
./build.sh ascend910_93
```

构建成功后，编译产物（`.run` 格式算子安装包）输出在 `build/` 目录下。

也可直接使用 CMake：

```bash
cmake -S . -B build -DASCEND_SOC_SERIES=ascend910b
cmake --build build --target binary package --parallel 8
```

## 5. 验证方法

1. **安装算子包**：执行 `build/` 目录下生成的 `.run` 安装包（或按 CANN 标准方式部署自定义算子包），安装后即可通过 aclnn 接口 `aclnnGcd123` 调用。
2. **生成测试数据**（在任意装有 Python 3 + numpy 的环境执行）：

   ```bash
   python3 scripts/verify_gcd123.py --case basic --outdir ./testdata
   ```

   支持的用例：`basic`（同 shape）、`broadcast_n1`（N1 维广播）、`broadcast_n4`（N4 维广播）。
   脚本会生成 `*_self.npy`、`*_other.npy` 与期望输出 `*_expected_out.npy`。

3. **设备侧执行**：将 `self`/`other` 喂入设备运行算子，把实际输出保存为 `.npy` 文件（如 `out_dump.npy`）。

4. **结果比对**：

   ```bash
   python3 scripts/verify_gcd123.py --check out_dump.npy ./testdata/basic_expected_out.npy
   ```

   输出 `[PASS]` 表示所有元素与参考实现一致；输出 `[FAIL]` 时会给出不一致元素数量。
